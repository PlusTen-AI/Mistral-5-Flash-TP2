// moe_load.cc — moe.h moe_upload (host code): one MoE layer's 512 routed experts of the pack (a FITQ 2.0 pack's layer:
// moe_upload_fitq below; our EXL3 pack's:), this rank's slices
// through the tensor table (tools/tensor_table.py TP2: w1 trellis d1 + svh d0, suh / mul1 rep; w2 trellis d0 + suh d0,
// svh / mul1 rep). After DSV4.1 kernels/moe/load.cu (TP form): the widths from the trellis slices' shapes (16·K int16 a
// tile, each matrix its own), each expert's hidden n_e from the same shapes (w1 [96, n/16, ·], w2 [n/16, 96, ·] — the
// pack's params.json quantization_config.expert_hidden, which tools/tensor_table.py checked the shapes against), reads in
// batches (Weights::read_many), the trellis uploaded as stored and packed on the device (moe_pack_expert), the mul1
// constant checked; the suh / svh planes uploaded at the end (svh1 / suh2 each expert's n_e back to back).
#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/moe/moe.h"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/moe/moe_mx.h"

namespace PLUS_NS {

namespace {
constexpr int32_t kMul1 = int32_t(0x83DCD12Du);  // the mul1 codebook's multiplier (the pack's `mul1` scalar)
constexpr int kBatch = 16;                         // experts a read / upload batch

void need(const Weights& w, const std::string& n, const char* dtype, size_t bytes) {
  if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table (is this our EXL3 pack?)", n.c_str());
  if (w.info(n).dtype != dtype)
    qlog::fail("moe", "%s: dtype %s, want %s", n.c_str(), w.info(n).dtype.c_str(), dtype);
  const size_t b = w.local_bytes(n);
  if (b != bytes) qlog::fail("moe", "%s: %zu bytes on rank %d, expected %zu", n.c_str(), b, w.rank(), bytes);
}
}  // namespace

namespace {
// FITQ 2.0 experts (the Mia FITQ2 pack: every routed expert fq3p5; tools/tensor_table.py rows <key>.streams / .s_row /
// .out_signs / .sign_in — w1 out: streams [96][n/16][28] d1 (or rng1), s_row / out_signs this rank's n, sign_in the
// layer's gate_up record whole; w2 in: streams [n/16][96][28] d0 (or rng), sign_in this rank's n, s_row / out_signs
// whole). n from the slices' shapes (whole 128-blocks: moe_hidden_rank_ok — an uneven 128-block split included); the
// streams packed on the device as stored (moe_pack_expert, the U32 bytes as int16); the vectors to moe_set_fitq.
constexpr float kFq3p5Unit = 0.14546477794647217f;  // fq3p5's unit (the table checks every record's)

void signs_into(const std::vector<uint32_t>& bits, int count, half* out) { fitq_signs(bits.data(), 0, count, out); }

MoeExperts* moe_upload_fitq(const Weights& w, const std::string& prefix) {
  constexpr int E = kMoeExperts, L = kMoeLatent, Wd = 28;  // fq3p5: 28 words a tile
  auto ex = [&](int e, const char* m, const char* part) {
    return prefix + "experts." + std::to_string(e) + "." + m + "." + part;
  };
  std::vector<int> k1(E, kMoeFq3p5), k2(E, kMoeFq3p5), nh(E);
  size_t nsum = 0, qb = 0;
  for (int e = 0; e < E; ++e) {
    int64_t nt[2];
    for (int d = 0; d < 2; ++d) {
      const std::string n = ex(e, d ? "w2" : "w1", "streams");
      if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table (a FITQ layer: every expert FITQ)", n.c_str());
      if (w.info(n).dtype != "U32") qlog::fail("moe", "%s: dtype %s, want U32", n.c_str(), w.info(n).dtype.c_str());
      const auto s = w.local_shape(n);
      if (s.size() != 3 || s[d ? 1 : 0] != L / 16 || s[2] != Wd)
        qlog::fail("moe", "%s: local shape is not %s (fq3p5, TP2 rank %d)", n.c_str(),
                   d ? "[n/16, 96, 28]" : "[96, n/16, 28]", w.rank());
      nt[d] = s[d ? 0 : 1];
    }
    if (nt[0] != nt[1] || !moe_hidden_rank_ok(int(16 * nt[0])))
      qlog::fail("moe", "%s: hidden %lld (w1) / %lld (w2) on rank %d — want one width, whole 128-blocks in %d … %d",
                 ex(e, "w1", "streams").c_str(), (long long)(16 * nt[0]), (long long)(16 * nt[1]), w.rank(),
                 kMoeHiddenMin / 2, kMoeHiddenR);
    nh[e] = int(16 * nt[0]);
    qb = std::max(qb, moe_q_words(kMoeFq3p5, nh[e]) * 4);
    nsum += size_t(nh[e]);
  }
  MoeExperts* M = moe_alloc(k1.data(), k2.data(), nh.data());
  std::vector<size_t> vo(E + 1, 0);
  for (int e = 0; e < E; ++e) vo[e + 1] = vo[e] + size_t(nh[e]);
  std::vector<half> sin1(size_t(E) * L), sout1(nsum), sin2(nsum), sout2(size_t(E) * L);
  std::vector<float> srow1(nsum), srow2(size_t(E) * L), unit1(E, kFq3p5Unit), unit2(E, kFq3p5Unit);
  std::vector<uint8_t> h1(kBatch * qb), h2(kBatch * qb);
  std::vector<std::vector<uint32_t>> bi1(kBatch, std::vector<uint32_t>(L / 32)), bo1(kBatch), bi2(kBatch),
      bo2(kBatch, std::vector<uint32_t>(L / 32));
  int16_t *d1 = nullptr, *d2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d1, kBatch * qb));
  CUDA_CHECK(cudaMalloc(&d2, kBatch * qb));
  const cudaStream_t s = nullptr;
  for (int b0 = 0; b0 < E; b0 += kBatch) {
    const int nb = std::min(kBatch, E - b0);
    std::vector<Weights::Job> jobs;
    for (int i = 0; i < nb; ++i) {
      const int e = b0 + i;
      const size_t ni = size_t(nh[e]), qw = moe_q_words(kMoeFq3p5, nh[e]) * 4;
      need(w, ex(e, "w1", "streams"), "U32", qw), need(w, ex(e, "w2", "streams"), "U32", qw);
      need(w, ex(e, "w1", "s_row"), "F32", ni * 4), need(w, ex(e, "w2", "s_row"), "F32", size_t(L) * 4);
      need(w, ex(e, "w1", "out_signs"), "U32", ni / 8), need(w, ex(e, "w2", "out_signs"), "U32", size_t(L) / 8);
      need(w, ex(e, "w1", "sign_in"), "U32", size_t(L) / 8), need(w, ex(e, "w2", "sign_in"), "U32", ni / 8);
      bo1[i].resize(ni / 32), bi2[i].resize(ni / 32);
      jobs.push_back({ex(e, "w1", "streams"), h1.data() + i * qb});
      jobs.push_back({ex(e, "w2", "streams"), h2.data() + i * qb});
      jobs.push_back({ex(e, "w1", "s_row"), srow1.data() + vo[e]});
      jobs.push_back({ex(e, "w2", "s_row"), srow2.data() + size_t(e) * L});
      jobs.push_back({ex(e, "w1", "sign_in"), bi1[i].data()});
      jobs.push_back({ex(e, "w1", "out_signs"), bo1[i].data()});
      jobs.push_back({ex(e, "w2", "sign_in"), bi2[i].data()});
      jobs.push_back({ex(e, "w2", "out_signs"), bo2[i].data()});
    }
    w.read_many(jobs);
    for (int i = 0; i < nb; ++i) {
      const int e = b0 + i, ni = nh[e];
      signs_into(bi1[i], L, sin1.data() + size_t(e) * L), signs_into(bo1[i], ni, sout1.data() + vo[e]);
      signs_into(bi2[i], ni, sin2.data() + vo[e]), signs_into(bo2[i], L, sout2.data() + size_t(e) * L);
    }
    CUDA_CHECK(cudaMemcpyAsync(d1, h1.data(), nb * qb, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d2, h2.data(), nb * qb, cudaMemcpyHostToDevice, s));
    for (int i = 0; i < nb; ++i) moe_pack_expert(M, b0 + i, d1 + i * qb / 2, d2 + i * qb / 2, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  cudaFree(d1), cudaFree(d2);
  moe_set_fitq(M, sin1.data(), srow1.data(), unit1.data(), sout1.data(), sin2.data(), srow2.data(), unit2.data(),
               sout2.data());
  return M;
}
}  // namespace

MoeExperts* moe_upload(const Weights& w, const std::string& prefix) {
  constexpr int E = kMoeExperts, L = kMoeLatent;
  if (w.world() != 2)
    qlog::fail("moe", "%s: the expert kernels hold half of every expert (TP2); this table is world %d", prefix.c_str(),
               w.world());
  auto ex = [&](int e, const char* m, const char* part) {
    return prefix + "experts." + std::to_string(e) + "." + m + "." + part;
  };
  if (w.has(ex(0, "w1", "streams"))) return moe_upload_fitq(w, prefix);  // (a FITQ 2.0 pack's layer)
  // every matrix's width and hidden from its slice's shape: w1 [96, n/16, 16 K], w2 [n/16, 96, 16 K] int16 (K 2.5 / 3.5
  // / 5: 40 / 56 / 80 words a tile; n = n_e, 3584 at N_e 7168)
  std::vector<int> k1(E), k2(E), nh(E);
  size_t ub = 0, db = 0, nsum = 0;  // a matrix's staging slot (the widest), Σ n_e
  for (int e = 0; e < E; ++e) {
    int64_t nt[2];
    for (int d = 0; d < 2; ++d) {
      const std::string n = ex(e, d ? "w2" : "w1", "trellis");
      if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table (is this our EXL3 pack?)", n.c_str());
      const auto s = w.local_shape(n);
      if (s.size() != 3 || s[d ? 1 : 0] != L / 16 || s[2] % 8)
        qlog::fail("moe", "%s: local shape is not %s (TP2 rank %d)", n.c_str(), d ? "[n/16, 96, 16·K]" : "[96, n/16, 16·K]",
                   w.rank());
      nt[d] = s[d ? 0 : 1];
      const int k = int(s[2] / 8);
      if (!moe_k2_any(k))
        qlog::fail("moe", "%s: width %.1f bits (%lld words a tile) — the expert kernels take K 2.5 / 3 / 3.5 / 4 / 5",
                   n.c_str(), k / 2.0, (long long)s[2]);
      (d ? k2 : k1)[e] = k;
    }
    if (nt[0] != nt[1] || !moe_hidden_ok(int(2 * 16 * nt[0])))
      qlog::fail("moe", "%s: hidden %lld (w1) / %lld (w2) a rank — want one width, N_e a multiple of 256 in %d … %d",
                 ex(e, "w1", "trellis").c_str(), (long long)(16 * nt[0]), (long long)(16 * nt[1]), kMoeHiddenMin,
                 kMoeHidden);
    nh[e] = int(16 * nt[0]);
    ub = std::max(ub, moe_q_words(k1[e], nh[e]) * 4), db = std::max(db, moe_q_words(k2[e], nh[e]) * 4);
    nsum += size_t(nh[e]);
  }
  MoeExperts* M = moe_alloc(k1.data(), k2.data(), nh.data());
  std::vector<size_t> vo(E + 1, 0);  // expert e's first value in svh1 / suh2
  for (int e = 0; e < E; ++e) vo[e + 1] = vo[e] + size_t(nh[e]);
  std::vector<uint16_t> suh1(size_t(E) * L), svh1(nsum), suh2(nsum), svh2(size_t(E) * L);
  std::vector<uint8_t> h1(kBatch * ub), h2(kBatch * db);
  std::vector<int32_t> mul(2 * kBatch);
  int16_t *d1 = nullptr, *d2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d1, kBatch * ub));
  CUDA_CHECK(cudaMalloc(&d2, kBatch * db));
  const cudaStream_t s = nullptr;  // the legacy stream: the copies and the packs in one order, synced below
  for (int b0 = 0; b0 < E; b0 += kBatch) {
    const int nb = std::min(kBatch, E - b0);
    std::vector<Weights::Job> jobs;
    for (int i = 0; i < nb; ++i) {
      const int e = b0 + i;
      const size_t ni = size_t(nh[e]);
      need(w, ex(e, "w1", "trellis"), "I16", moe_q_words(k1[e], nh[e]) * 4);
      need(w, ex(e, "w2", "trellis"), "I16", moe_q_words(k2[e], nh[e]) * 4);
      need(w, ex(e, "w1", "suh"), "F16", size_t(L) * 2), need(w, ex(e, "w1", "svh"), "F16", ni * 2);
      need(w, ex(e, "w2", "suh"), "F16", ni * 2), need(w, ex(e, "w2", "svh"), "F16", size_t(L) * 2);
      need(w, ex(e, "w1", "mul1"), "I32", 4), need(w, ex(e, "w2", "mul1"), "I32", 4);
      jobs.push_back({ex(e, "w1", "trellis"), h1.data() + i * ub});
      jobs.push_back({ex(e, "w2", "trellis"), h2.data() + i * db});
      jobs.push_back({ex(e, "w1", "suh"), suh1.data() + size_t(e) * L});
      jobs.push_back({ex(e, "w1", "svh"), svh1.data() + vo[e]});
      jobs.push_back({ex(e, "w2", "suh"), suh2.data() + vo[e]});
      jobs.push_back({ex(e, "w2", "svh"), svh2.data() + size_t(e) * L});
      jobs.push_back({ex(e, "w1", "mul1"), &mul[2 * i]});
      jobs.push_back({ex(e, "w2", "mul1"), &mul[2 * i + 1]});
    }
    w.read_many(jobs);
    for (int i = 0; i < 2 * nb; ++i)
      if (mul[i] != kMul1)
        qlog::fail("moe", "%s: mul1 %d is not the mul1 codebook's (%d)", ex(b0 + i / 2, i & 1 ? "w2" : "w1", "mul1").c_str(),
                   mul[i], kMul1);
    CUDA_CHECK(cudaMemcpyAsync(d1, h1.data(), nb * ub, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d2, h2.data(), nb * db, cudaMemcpyHostToDevice, s));
    for (int i = 0; i < nb; ++i) moe_pack_expert(M, b0 + i, d1 + i * ub / 2, d2 + i * db / 2, s);
    CUDA_CHECK(cudaStreamSynchronize(s));  // the staging is reused
  }
  cudaFree(d1), cudaFree(d2);
  moe_set_vectors(M, reinterpret_cast<const half*>(suh1.data()), reinterpret_cast<const half*>(svh1.data()),
                  reinterpret_cast<const half*>(suh2.data()), reinterpret_cast<const half*>(svh2.data()));
  return M;
}

// moe_mx.h moe_mx_upload: the MTP layer's experts as the checkpoint stores them (a pack with --mtp keep) — Mistral 5 Nano's
// model/moe_load.cc at Flash's shape: w1 / w1 scale split d0 (this rank's 3584 hidden rows), w2 / w2 scale split d1 (its
// 3584 hidden columns: 1792 code bytes, 112 scales)
MoeMx* moe_mx_upload(const Weights& W, const std::string& prefix) {
  if (W.world() != 2) qlog::fail("moe_mx", "%s: world %d (TP2)", prefix.c_str(), W.world());
  constexpr int hid = kMoeHiddenR, L = kMoeLatent;
  MoeMx* E = moe_mx_alloc();
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  const int nt = std::max(1, std::min(load_threads(), 8));
  for (int i = 0; i < nt; i++)
    th.emplace_back([&] {
      for (int e; (e = next.fetch_add(1)) < kMoeExperts;) {
        const std::string p = prefix + "experts." + std::to_string(e) + ".";
        auto get = [&](const char* n, int64_t r, int64_t c) {
          std::vector<int64_t> sh;
          if (W.info(p + n).dtype != "U8")
            qlog::fail("moe_mx", "%s%s: dtype %s (U8)", p.c_str(), n, W.info(p + n).dtype.c_str());
          auto v = W.slice(p + n, &sh);
          if (sh.size() != 2 || sh[0] != r || sh[1] != c)
            qlog::fail("moe_mx", "%s%s: shape [%lld, %lld] on this rank, want [%lld, %lld]", p.c_str(), n,
                       sh.size() > 0 ? (long long)sh[0] : -1LL, sh.size() > 1 ? (long long)sh[1] : -1LL, (long long)r,
                       (long long)c);
          return v;
        };
        const auto w1 = get("w1.weight", hid, L / 2);
        const auto s1 = get("w1.weight_scale", hid, L / 32);
        const auto w2 = get("w2.weight", L, hid / 2);
        const auto s2 = get("w2.weight_scale", L, hid / 32);
        moe_mx_put(E, e, w1.data(), s1.data(), w2.data(), s2.data());
      }
    });
  for (auto& x : th) x.join();
  return E;
}

}  // namespace PLUS_NS

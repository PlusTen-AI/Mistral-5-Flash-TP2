// load.cc — Mistral 5 Flash's weights on this rank (model/load.h: the forms; tools/tensor_table.py: the placement). The
// encoded linears in the pack's form (qlin_upload: FITQ 2.0 rows → fitq_upload, else exl3_upload).
// Starting point: Mistral 5 Nano's model/load.cc (the blocks, the connections, the natives) with every MXFP8 / bf16
// trunk linear replaced by the pack's EXL3 linear (DeepSeek-V4.1's Engine::load_exl3, model/model.cc: the parts, the
// local shape, the width — here also the mul1 constant as its kernels/moe/load.cu checks it).
#include "model/load.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <cmath>
#include <cstring>

#include "core/log.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

constexpr int kH = kHidden, kExperts = kMoeExperts;
constexpr int32_t kMul1 = int32_t(0x83DCD12Du);  // the mul1 codebook's multiplier (the pack's `mul1` scalar)
// P4680 lin12_load: the bf16 linears every decode step reads keep a lossless 12-bit copy beside the bf16 one (Nano's
// measurement: none of the prefill calls was faster over the copy, so M > 64 reads the bf16 copy — Lin::dec12).
constexpr bool PF12_DB = false, PF12_ROUTER = false, PF12_IKW = false;

float bf16_value(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf_rn(float f) {  // round to nearest even (finite f)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

struct Loader {
  const Weights& W;
  std::vector<void*>& devs;
  size_t bytes = 0;

  template <class T>
  T* dev(const void* h, size_t nb) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(nb, 16)));
    CUDA_CHECK(cudaMemcpy(d, h, nb, cudaMemcpyHostToDevice));
    bytes += nb;
    return static_cast<T*>(d);
  }
  void want_dt(const std::string& n, const char* dt) {
    if (W.info(n).dtype != dt) qlog::fail("load", "%s: dtype %s, want %s", n.c_str(), W.info(n).dtype.c_str(), dt);
  }
  // a BF16 vector / matrix slice as stored
  bf16* bf(const std::string& n, size_t want) {
    want_dt(n, "BF16");
    auto b = W.slice(n);
    if (want && b.size() != 2 * want) qlog::fail("load", "%s: %zu elements on this rank, want %zu", n.c_str(), b.size() / 2, want);
    return dev<bf16>(b.data(), b.size());
  }
  // fp32 on the host: F32 as stored, BF16 widened (exact)
  std::vector<float> f32h(const std::string& n, size_t want) {
    const auto& dt = W.info(n).dtype;
    auto b = W.slice(n);
    std::vector<float> v;
    if (dt == "F32") {
      v.resize(b.size() / 4);
      std::memcpy(v.data(), b.data(), b.size());
    } else if (dt == "BF16") {
      v.resize(b.size() / 2);
      for (size_t i = 0; i < v.size(); i++) {
        uint16_t x;
        std::memcpy(&x, b.data() + 2 * i, 2);
        v[i] = bf16_value(x);
      }
    } else {
      qlog::fail("load", "%s: dtype %s", n.c_str(), dt.c_str());
    }
    if (want && v.size() != want) qlog::fail("load", "%s: %zu elements on this rank, want %zu", n.c_str(), v.size(), want);
    return v;
  }
  float* f32(const std::string& n, size_t want) {
    auto v = f32h(n, want);
    return dev<float>(v.data(), v.size() * 4);
  }
  size_t b12 = 0, bbf = 0, n12 = 0, nx = 0;  // P4680: 12-bit copies' bytes, bf16 copies kept beside them, values, exceptions
  // a bf16 linear as stored (this rank's slices along n); dec / pf12 as Nano's (P4680 / P098)
  Lin lin(const std::vector<std::string>& names, bool dec = false, bool pf12 = false) {
    for (auto& n : names) want_dt(n, "BF16");
    const int mode = !(dec && patch::on(patch::lin12_load)) ? kPack12None
                     : pf12 && patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
    Lin L = lin_upload(W, names, mode);
    L.dec12 = mode == kPack12Both && !pf12;
    if (L.w) bytes += size_t(L.npad) * L.k * 2;
    if (L.pk) {
      const size_t b = size_t(L.npad / 16) * (L.k / 32) * 768 + L.npad + (size_t(L.npad / 16) + 1) * 4 + size_t(L.pk_nx) * 4;
      bytes += b, b12 += b, n12 += size_t(L.n) * L.k, nx += L.pk_nx;
      if (L.w) bbf += size_t(L.npad) * L.k * 2;
    }
    return L;
  }
  size_t ebytes = 0;  // the EXL3 / FITQ parts' device bytes (in `bytes` too)
  int nfitq = 0, nexl3 = 0;
  QLin x3(const std::string& key, int in, int out) {
    size_t b = 0;
    QLin L = qlin_upload(W, key, in, out, devs, &b);
    bytes += b, ebytes += b;
    (L.fitq() ? nfitq : nexl3)++;
    return L;
  }
  // (ablit sidecar) the rank-1 correction of `key` when the table has its rows (load.h R1): q [n], z [k] on this
  // rank (the table's split: z d0 for a row-parallel linear), c — one device block [q ‖ z], freed with the parts
  int nr1 = 0;
  R1 r1(const std::string& key, int k, int n) {
    R1 r;
    if (!W.has(key + ".r1_q")) {
      if (W.has(key + ".r1_z") || W.has(key + ".r1_c")) qlog::fail("load", "%s: a partial ablit record", key.c_str());
      return r;
    }
    for (const char* p : {".r1_q", ".r1_z", ".r1_c"}) want_dt(key + p, "F32");
    auto q = f32h(key + ".r1_q", n), z = f32h(key + ".r1_z", k), c = f32h(key + ".r1_c", 1);
    std::vector<float> blk(q);
    blk.insert(blk.end(), z.begin(), z.end());
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, blk.size() * 4));
    CUDA_CHECK(cudaMemcpy(d, blk.data(), blk.size() * 4, cudaMemcpyHostToDevice));
    devs.push_back(d);
    bytes += blk.size() * 4;
    r.q = d, r.z = d + n, r.c = c[0], r.k = k, r.n = n;
    nr1++;
    return r;
  }
  // a wide-residual connection (load.h Conn): rd = a reader's prefix ("…reader."), wr = its writer's ("…writer.", or
  // "" for a reader alone)
  Conn conn(const std::string& rd, const std::string& wr) {
    Conn c;
    auto r = f32h(rd + "read_logit", 3);
    for (int s = 0; s < 3; s++) {
      c.logit[s] = r[s];
      const float f = 1.f / (1.f + std::exp(-r[s]));
      c.f[s] = bf16_value(f2bf_rn(f));  // the read factor in bf16 (the fork's .to(x.dtype))
    }
    if (!wr.empty()) {
      auto w = f32h(wr + "write_logit", 3), k = f32h(wr + "discount.retention_logit", 3);
      for (int s = 0; s < 3; s++) {
        c.logit[3 + s] = w[s], c.logit[6 + s] = k[s];
        c.f[3 + s] = (1.f / (1.f + std::exp(-w[s]))) * 2.f;
        c.f[6 + s] = std::fma(1.f / (1.f + std::exp(k[s])), -0.1f, 1.f);
      }
    }
    float blk[18];
    std::memcpy(blk, c.logit, sizeof c.logit);
    std::memcpy(blk + 9, c.f, sizeof c.f);
    c.d = dev<float>(blk, sizeof blk);
    return c;
  }

  DsaW dsa(const std::string& a) {
    DsaW d;
    d.wq = x3(a + "wq", kH, kDsaQ);
    d.wk = x3(a + "wk", kH, 256);
    d.wv = x3(a + "wv", kH, 256);
    d.wo = x3(a + "wo", kDsaQ, kH);
    d.wo_r1 = r1(a + "wo", kDsaQ, kH);
    if (d.wq.fitq() && d.wo.fitq()) {  // P4860 (load.h DsaW::split): the layout always; the patch picks the calls
      fitq_split_cols(d.wq, kDsaQ / 2, d.qh);
      fitq_split_cols(d.wo, kH / 2, d.oh);
      d.split = true;
    }
    const std::string i = a + "indexer.";
    d.iq = x3(i + "wq_b", kH, kIqN);
    d.ikw = lin({i + "wk.weight", i + "weights_proj.weight"}, true, PF12_IKW);
    if (d.ikw.n != kIkwN || d.ikw.k != kH) qlog::fail("load", "%s: [wk ‖ weights_proj] %d × %d", a.c_str(), d.ikw.n, d.ikw.k);
    d.iqn_w = bf(i + "q_input_norm.weight", kH), d.iqn_b = bf(i + "q_input_norm.bias", kH);
    d.ikn_w = bf(i + "k_norm.weight", 128), d.ikn_b = bf(i + "k_norm.bias", 128);
    return d;
  }

  GdpLin gdp(int sub) {
    const std::string a = "layers." + std::to_string(sub) + ".attention.";
    GdpLin g;
    g.wq = x3(a + "wq", kH, kGdpQ);
    g.wk = x3(a + "wk", kH, kGdpK);
    g.wv = x3(a + "wv", kH, kGdpV);
    g.wz = x3(a + "wo_gate", kH, kGdpCore);
    // the decay / β projections stay as stored (40 / 120 rows: no EXL3 tiles — conv.md), one bf16 GEMM (the fork's
    // w_decay_beta: bf16 out, fp32 sums)
    // (the table holds both ranks' rows of w_decay [40] / w_beta [120] — tools/tensor_table.py, for P4827): db = this
    // rank's [w_decay 20 ‖ w_beta 60] (the bytes and lin_make call lin_upload made from the d0 halves), dbf = rank 0's
    // then rank 1's [decay ‖ β] (P4827 prompt steps: every head on this rank's rows) in db's K splits
    {
      want_dt(a + "w_decay.weight", "BF16"), want_dt(a + "w_beta.weight", "BF16");
      std::vector<int64_t> sd, sb;
      const auto vd = W.slice(a + "w_decay.weight", &sd), vb = W.slice(a + "w_beta.weight", &sb);
      const int nd = kGdpB0, nb = kGdpDB - kGdpB0, w = W.world(), r = W.rank();
      if (sd.size() != 2 || sb.size() != 2 || sd[0] != nd * w || sb[0] != nb * w || sd[1] != kH || sb[1] != kH)
        qlog::fail("load", "%s: w_decay / w_beta not [%d / %d, %d] (the table's tp:rep rows)", a.c_str(), nd * w, nb * w, kH);
      const size_t row = size_t(kH) * 2;
      auto part = [&](std::vector<uint8_t>& o, int rk) {
        o.insert(o.end(), vd.begin() + rk * nd * row, vd.begin() + (rk + 1) * nd * row);
        o.insert(o.end(), vb.begin() + rk * nb * row, vb.begin() + (rk + 1) * nb * row);
      };
      std::vector<uint8_t> own, all;
      part(own, r);
      for (int rk = 0; rk < w; rk++) part(all, rk);
      const int mode = !patch::on(patch::lin12_load) ? kPack12None
                       : PF12_DB && patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
      g.db = lin_make(WMat::BF16, kGdpDB, kH, own.data(), nullptr, 0, mode);
      g.db.dec12 = mode == kPack12Both && !PF12_DB;
      if (g.db.w) bytes += size_t(g.db.npad) * g.db.k * 2;
      if (g.db.pk) {
        const size_t pb = size_t(g.db.npad / 16) * (g.db.k / 32) * 768 + g.db.npad + (size_t(g.db.npad / 16) + 1) * 4 +
                          size_t(g.db.pk_nx) * 4;
        bytes += pb, b12 += pb, n12 += size_t(g.db.n) * g.db.k, nx += g.db.pk_nx;
        if (g.db.w) bbf += size_t(g.db.npad) * g.db.k * 2;
      }
      g.dbf = lin_make(WMat::BF16, w * kGdpDB, kH, all.data(), nullptr, g.db.split, kPack12None);
      bytes += size_t(g.dbf.npad) * g.dbf.k * 2;
    }
    if (g.db.n != kGdpDB || g.db.k != kH) qlog::fail("load", "%s: [w_decay ‖ w_beta] %d × %d", a.c_str(), g.db.n, g.db.k);
    if (patch::on(patch::gdp_owo) && W.has(a + "wo.streams") && W.world() == 2) {  // P4861: the whole wo, wo its view
      size_t b = 0;
      g.wof.f = fitq_upload_whole(W, a + "wo", 2 * kGdpCore, kH, devs, &b, &g.wo.f);
      g.wof.f.a8d = true;
      bytes += b, ebytes += b, nfitq++;
    } else {
      g.wo = x3(a + "wo", kGdpCore, kH);
    }
    g.wo.f.a8d = true;  // (P1440 fitq_a8d's linears: gdp.wo, the latent up, the shared w1 / w2 — read only with it)
    g.wo_r1 = r1(a + "wo", kGdpCore, kH);
    g.core = gdp_upload(W, sub);
    bytes += size_t(kGdpQKV) * 4 * 2 + kGdpCore * 2 + 128;
    return g;
  }

  MoeW moe(const std::string& p, bool experts, bool shortcut) {
    MoeW m;
    m.router = lin({p + "gate.weight"}, true, PF12_ROUTER);
    want_dt(p + "router_biases", "F32");
    m.bias = f32(p + "router_biases", kExperts);
    m.down = x3(p + "routed_expert_down_proj", kH, kMoeLatent);
    if (m.down.fitq() && m.router.n == kExperts && m.router.k == kH) {  // P4862 (load.h MoeW::rsplit)
      const int split = m.router.split;
      const bool d12 = m.router.dec12;
      const int mode = m.router.pk ? (m.router.w ? kPack12Both : kPack12Only) : kPack12None;
      lin_free(m.router);
      auto v = W.slice(p + "gate.weight");
      if (v.size() != size_t(kExperts) * kH * 2) qlog::fail("load", "%s gate: %zu bytes", p.c_str(), v.size());
      for (int h = 0; h < 2; h++) {
        m.rh[h] = lin_make(WMat::BF16, kExperts / 2, kH, v.data() + size_t(h) * (kExperts / 2) * kH * 2, nullptr, split, mode);
        m.rh[h].dec12 = d12;
      }
      // P4825 (load.h MoeW::rall): the whole bf16 copy once, each half's bf16 copy a view into it — lin_make's layout is
      // [16-row tile][k32 block], so half h is tiles 16·h … (256 rows: no padding), byte for byte its own lin_make's
      m.rall = lin_make(WMat::BF16, kExperts, kH, v.data(), nullptr, split, kPack12None);
      if (m.rall.npad != kExperts || m.rall.split != split || m.rh[0].npad != kExperts / 2)
        qlog::fail("load", "%s gate: whole copy npad %d split %d", p.c_str(), m.rall.npad, m.rall.split);
      for (int h = 0; h < 2; h++)
        if (m.rh[h].w) {
          CUDA_CHECK(cudaFree(m.rh[h].w));
          m.rh[h].w = static_cast<uint8_t*>(m.rall.w) + size_t(h) * (kExperts / 2) * kH * 2;
        }
      fitq_split_cols(m.down, kMoeLatent / 2, m.dh);
      m.rsplit = true;
    }
    m.up = x3(p + "routed_expert_up_proj", kMoeLatent, kH);
    m.up.f.a8d = true;  // (P1440; the halves below too)
    if (m.up.fitq()) {  // P4870 (load.h MoeW::usplit): the layout always; the patch picks the calls
      fitq_split_cols(m.up, kH / 2, m.uh);
      m.usplit = true;
    }
    m.up_r1 = r1(p + "routed_expert_up_proj", kMoeLatent, kH);
    m.lnorm = bf(p + "routed_expert_norm.weight", kMoeLatent);
    if (shortcut) m.sc_norm = bf(p + "shortcut_moe_pre_norm.weight", kH);
    m.sh1 = x3(p + "shared_experts.w1", kH, kSharedHidden / 2);
    m.sh2 = x3(p + "shared_experts.w2", kSharedHidden / 2, kH);
    m.sh1.f.a8d = m.sh2.f.a8d = true;  // (P1440)
    m.sh2_r1 = r1(p + "shared_experts.w2", kSharedHidden / 2, kH);
    if (!m.rsplit && (m.router.n != kExperts || m.router.k != kH))
      qlog::fail("load", "%s: router %d × %d", p.c_str(), m.router.n, m.router.k);
    if (experts) {
      m.ex = moe_upload(W, p);
      bytes += moe_expert_bytes(m.ex);
    }
    return m;
  }
};

void free_dsa(DsaW& d) {
  lin_free(d.ikw);
  for (bf16* p : {d.iqn_w, d.iqn_b, d.ikn_w, d.ikn_b})
    if (p) cudaFree(p);
}
void free_moe(MoeW& m) {
  if (m.rall.w) m.rh[0].w = m.rh[1].w = nullptr;  // (P4825: views into rall)
  lin_free(m.router), lin_free(m.rh[0]), lin_free(m.rh[1]), lin_free(m.rall);
  for (void* p : {(void*)m.bias, (void*)m.lnorm, (void*)m.sc_norm})
    if (p) cudaFree(p);
  if (m.ex) moe_free(m.ex), m.ex = nullptr;
}

}  // namespace

Exl3Lin exl3_upload(const Weights& W, const std::string& k, int in, int out, std::vector<void*>& dev, size_t* bytes) {
  for (const char* p : {".trellis", ".suh", ".svh", ".mul1"})
    if (!W.has(k + p)) qlog::fail("load", "%s%s: not in the tensor table (is this our EXL3 pack?)", k.c_str(), p);
  if (W.info(k + ".trellis").dtype != "I16" || W.info(k + ".suh").dtype != "F16" || W.info(k + ".svh").dtype != "F16")
    qlog::fail("load", "%s: EXL3 parts' dtypes %s / %s / %s, want I16 / F16 / F16", k.c_str(),
               W.info(k + ".trellis").dtype.c_str(), W.info(k + ".suh").dtype.c_str(), W.info(k + ".svh").dtype.c_str());
  const auto ts = W.local_shape(k + ".trellis");
  if (ts.size() != 3 || ts[2] % 16)
    qlog::fail("load", "%s.trellis: local shape is not [in/16, out/16, 16·bits]", k.c_str());
  // the dense library runs integer K 4 … 8 (exl3_dense.h); a narrower or half-integer trunk width needs a library form
  // it does not have yet — refuse it here, by name, instead of at the first call
  if (ts[2] / 16 < 4 || ts[2] / 16 > 8)
    qlog::fail("load", "%s: %lld words a tile = K %.1f — the EXL3 dense library runs integer K 4 … 8 only", k.c_str(),
               (long long)ts[2], ts[2] / 16.0);
  Exl3Lin x;
  x.in = int(ts[0] * 16), x.out = int(ts[1] * 16), x.bits = int(ts[2] / 16), x.cb = kExl3Mul1;
  if (x.in != in || x.out != out)
    qlog::fail("load", "%s: %d × %d on rank %d, expected %d × %d", k.c_str(), x.in, x.out, W.rank(), in, out);
  {
    auto m = W.slice(k + ".mul1");
    int32_t v = 0;
    if (m.size() != 4) qlog::fail("load", "%s.mul1: %zu bytes", k.c_str(), m.size());
    std::memcpy(&v, m.data(), 4);
    if (v != kMul1) qlog::fail("load", "%s.mul1 = %d: not the mul1 codebook's constant", k.c_str(), v);
  }
  auto up = [&](const std::string& n, size_t want) {
    auto b = W.slice(n);
    if (b.size() != want) qlog::fail("load", "%s: %zu bytes on this rank, expected %zu", n.c_str(), b.size(), want);
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(want, 16)));
    CUDA_CHECK(cudaMemcpy(d, b.data(), want, cudaMemcpyHostToDevice));
    dev.push_back(d);
    if (bytes) *bytes += want;
    return d;
  };
  x.trellis = static_cast<const uint16_t*>(up(k + ".trellis", size_t(x.in) * x.out * x.bits / 8));
  x.suh = static_cast<const half*>(up(k + ".suh", size_t(x.in) * 2));
  x.svh = static_cast<const half*>(up(k + ".svh", size_t(x.out) * 2));
  return x;
}

namespace {
// a FITQ code's unit (every record of the code carries this fp32 value: tools/tensor_table.py FITQ_CODES checks the
// pack's manifest record by record — the loader has no manifest)
float fitq_unit(int code) {
  switch (code) {
    case kFitqFq3p5: return 0.14546477794647217f;
    case kFitqFq5: return 0.033017490059137344f;
    case kFitqFq6: return 0.0354977548122406f;
  }
  return 0.f;
}
}  // namespace

// P4860 (load.h DsaW::split): w's output columns [0, cut) then [cut, out) each as its own [in/16][n/16][W] rows, in
// w's own device block (the same bytes, reordered on the device); h[0] / h[1] the halves' views (s_row and σ_out at
// their offsets, σ_in shared). cut a multiple of 128 (the output Hadamard blocks)
void fitq_split_cols(const QLin& w, int cut, QLin h[2]) {
  const FitqLin& f = w.f;
  if (!w.fitq() || cut % 128 || cut <= 0 || cut >= f.out || f.rot_out != 128)
    qlog::fail("load", "fitq_split_cols: %d of %d outputs (rot_out %d)", cut, f.out, f.rot_out);
  const size_t wd = size_t(fitq_words(f.code)), kt = size_t(f.in) / 16, nt = size_t(f.out) / 16, ct = size_t(cut) / 16;
  const size_t row = nt * wd * 4, a = ct * wd * 4, b = (nt - ct) * wd * 4;
  char* base = reinterpret_cast<char*>(const_cast<uint32_t*>(f.streams));
  void* tmp = nullptr;
  CUDA_CHECK(cudaMalloc(&tmp, kt * row));
  CUDA_CHECK(cudaMemcpy2D(tmp, a, base, row, a, kt, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy2D(static_cast<char*>(tmp) + kt * a, b, base + a, row, b, kt, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(base, tmp, kt * row, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(tmp));
  h[0] = h[1] = w;
  h[0].f.out = cut, h[1].f.out = f.out - cut;
  h[1].f.streams = f.streams + kt * ct * wd;
  h[1].f.s_row = f.s_row + cut;
  h[1].f.sout = f.sout + cut;
}

FitqLin fitq_upload(const Weights& W, const std::string& k, int in, int out, std::vector<void*>& dev, size_t* bytes) {
  for (const char* p : {".streams", ".s_row", ".sign_in"})
    if (!W.has(k + p)) qlog::fail("load", "%s%s: not in the tensor table (a FITQ 2.0 pack's row)", k.c_str(), p);
  if (W.info(k + ".streams").dtype != "U32" || W.info(k + ".s_row").dtype != "F32" || W.info(k + ".sign_in").dtype != "U32")
    qlog::fail("load", "%s: FITQ rows' dtypes %s / %s / %s, want U32 / F32 / U32", k.c_str(),
               W.info(k + ".streams").dtype.c_str(), W.info(k + ".s_row").dtype.c_str(),
               W.info(k + ".sign_in").dtype.c_str());
  const auto ts = W.local_shape(k + ".streams");
  int code = 0;
  for (int c : {int(kFitqFq3p5), int(kFitqFq5), int(kFitqFq6)})
    if (ts.size() == 3 && ts[2] == fitq_words(c)) code = c;
  if (!code)
    qlog::fail("load", "%s.streams: local shape is not [in/16, out/16, 28 | 40 | 48] (fq3p5 / fq5 / fq6)", k.c_str());
  FitqLin f;
  f.in = int(ts[0] * 16), f.out = int(ts[1] * 16), f.code = code, f.unit = fitq_unit(code);
  f.rot_out = W.has(k + ".out_signs") ? 128 : 1;
  if (f.in != in || f.out != out)
    qlog::fail("load", "%s: %d × %d on rank %d, expected %d × %d", k.c_str(), f.in, f.out, W.rank(), in, out);
  auto put = [&](const void* h, size_t n) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(n, 16)));
    CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    dev.push_back(d);
    if (bytes) *bytes += n;
    return d;
  };
  auto get = [&](const std::string& n, size_t want) {
    auto b = W.slice(n);
    if (b.size() != want) qlog::fail("load", "%s: %zu bytes on this rank, expected %zu", n.c_str(), b.size(), want);
    return b;
  };
  auto signs = [&](const std::string& n, int count) {  // a rank's sign words (its slice starts at a 128-block) → ±1
    auto b = get(n, size_t(count / 32) * 4);
    std::vector<half> v(count);
    fitq_signs(reinterpret_cast<const uint32_t*>(b.data()), 0, count, v.data());
    return static_cast<const half*>(put(v.data(), size_t(count) * 2));
  };
  {
    auto b = get(k + ".streams", size_t(f.in / 16) * (f.out / 16) * fitq_words(code) * 4);
    f.streams = static_cast<const uint32_t*>(put(b.data(), b.size()));
  }
  {
    auto b = get(k + ".s_row", size_t(f.out) * 4);
    f.s_row = static_cast<const float*>(put(b.data(), b.size()));
  }
  {
    // σ_in: one device vector for the linears that share the record (the pack's one sign_in of GDP wq / wk / wv /
    // wo_gate, of DSA wq / wk / wv) — fitq_linear_n's prompt chunks then make their operand once (same values)
    static std::map<std::string, const half*> shared;
    const TensorInfo& ti = W.info(k + ".sign_in");
    const std::string key = ti.file + ":" + std::to_string(ti.offset) + ":" + ti.tp + ":" + std::to_string(f.in);
    auto it = shared.find(key);
    if (it != shared.end() && std::find(dev.begin(), dev.end(), (void*)it->second) != dev.end()) f.sin = it->second;
    else f.sin = shared[key] = signs(k + ".sign_in", f.in);
  }
  if (f.rot_out > 1) f.sout = signs(k + ".out_signs", f.out);
  return f;
}

FitqLin fitq_upload_whole(const Weights& W, const std::string& k, int in, int out, std::vector<void*>& dev,
                          size_t* bytes, FitqLin* hv) {
  const int r = W.rank(), w = W.world();
  const FitqLin own = [&] {  // (this rank's slice as fitq_upload reads it: the shapes, the code, the bytes to compare)
    std::vector<void*> tmp;
    FitqLin f = fitq_upload(W, k, in / w, out, tmp, nullptr);
    for (void* p : tmp) CUDA_CHECK(cudaFree(p));
    return f;
  }();
  FitqLin f = own;
  f.in = in;
  const size_t wd = size_t(fitq_words(f.code)), hb = size_t(in / w / 16) * (out / 16) * wd * 4;
  auto put = [&](const void* h, size_t n) {
    void* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(n, 16)));
    CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    dev.push_back(d);
    if (bytes) *bytes += n;
    return d;
  };
  auto whole = [&](const std::string& n, size_t want, size_t part, size_t part_at) {
    auto all = W.raw(n);
    auto sl = W.slice(n);
    if (all.size() != want || sl.size() != part || std::memcmp(all.data() + part_at, sl.data(), part))
      qlog::fail("load", "%s: the whole record (%zu B) is not the rank slices in order (want %zu, slice %zu at %zu)",
                 n.c_str(), all.size(), want, sl.size(), part_at);
    return all;
  };
  {
    auto b = whole(k + ".streams", hb * w, hb, hb * r);
    f.streams = static_cast<const uint32_t*>(put(b.data(), b.size()));
  }
  {
    auto b = whole(k + ".s_row", size_t(out) * 4, size_t(out) * 4, 0);
    f.s_row = static_cast<const float*>(put(b.data(), b.size()));
  }
  {
    const size_t sb = size_t(in / w / 32) * 4;
    auto b = whole(k + ".sign_in", sb * w, sb, sb * r);
    std::vector<half> v(in);
    fitq_signs(reinterpret_cast<const uint32_t*>(b.data()), 0, in, v.data());
    f.sin = static_cast<const half*>(put(v.data(), size_t(in) * 2));
  }
  if (f.rot_out > 1) {
    auto b = whole(k + ".out_signs", size_t(out / 32) * 4, size_t(out / 32) * 4, 0);
    std::vector<half> v(out);
    fitq_signs(reinterpret_cast<const uint32_t*>(b.data()), 0, out, v.data());
    f.sout = static_cast<const half*>(put(v.data(), size_t(out) * 2));
  }
  *hv = f;
  hv->in = in / w;
  hv->streams = f.streams + hb / 4 * r;
  hv->sin = f.sin + size_t(in / w) * r;
  return f;
}

QLin qlin_upload(const Weights& W, const std::string& k, int in, int out, std::vector<void*>& dev, size_t* bytes) {
  QLin q;
  if (W.has(k + ".streams")) q.f = fitq_upload(W, k, in, out, dev, bytes);
  else q.x = exl3_upload(W, k, in, out, dev, bytes);
  return q;
}

void qlinear(const QLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws, int ldy) {
  if (w.fitq()) fitq_linear(w.f, kind, x, M, ldx, y, s, ws, ldy);
  else exl3_linear(w.x, kind, x, M, ldx, y, s, ws, ldy);
}
void qlinear(const QLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws, int ldy) {
  if (w.fitq()) fitq_linear(w.f, kind, x, M, ldx, y, s, ws, ldy);
  else exl3_linear(w.x, kind, x, M, ldx, y, s, ws, ldy);
}
size_t qws_bytes(const QLin& w, int M) { return w.fitq() ? fitq_ws_bytes(w.f, M) : exl3_ws_bytes(w.x, M); }
bool qlinear_relu2c(const QLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, float c, cudaStream_t s, void* ws,
                    int ldy) {
  return w.fitq() && fitq_linear_relu2c(w.f, kind, x, M, ldx, y, c, s, ws, ldy);
}

bool qlinear_n(const QCall* c, int n, int kind, int M, cudaStream_t s, void* ws) {
  if (n < 1 || n > 4) return false;
  const bool f = c[0].w->fitq();
  for (int i = 1; i < n; i++)
    if (c[i].w->fitq() != f) return false;
  if (f) {
    FitqCall fc[4];
    for (int i = 0; i < n; i++) fc[i] = FitqCall{&c[i].w->f, c[i].x, c[i].ldx, c[i].y, c[i].ldy};
    return fitq_linear_n(fc, n, kind, M, s, ws);
  }
  Exl3Call xc[4];
  for (int i = 0; i < n; i++) xc[i] = Exl3Call{&c[i].w->x, c[i].x, c[i].ldx, c[i].y, c[i].ldy};
  return exl3_linear_n(xc, n, kind, M, s, ws);
}
size_t qws_bytes_n(const QLin* const* w, int n, int M) {
  if (n < 1 || n > 4) return 0;
  for (int i = 1; i < n; i++)
    if (w[i]->fitq() != w[0]->fitq()) return 0;
  if (w[0]->fitq()) {
    const FitqLin* f[4];
    for (int i = 0; i < n; i++) f[i] = &w[i]->f;
    return fitq_ws_bytes_n(f, n, M);
  }
  const Exl3Lin* x[4];
  for (int i = 0; i < n; i++) x[i] = &w[i]->x;
  return exl3_ws_bytes_n(x, n, M);
}
size_t qlin_stream_bytes(const QLin& w) {
  if (w.fitq()) return size_t(w.f.in / 16) * (w.f.out / 16) * fitq_words(w.f.code) * 4;
  return w.x.trellis ? size_t(w.x.in) * w.x.out * w.x.bits / 8 : 0;
}
const void* qlin_stream(const QLin& w) { return w.fitq() ? (const void*)w.f.streams : (const void*)w.x.trellis; }

ModelW load_model(const Weights& W, const LoadOpts& o) {
  if (W.world() != 2) qlog::fail("load", "world %d: the tensor table's placement is TP2", W.world());
  const auto t0 = std::chrono::steady_clock::now();
  ModelW M;
  Loader ld{W, M.dev};
  // hybrid_layer_pattern (params.json; tools/tensor_table.py checks the pack against it): M GDP, * DSA, E MoE,
  // - dense FFN — a block is a mixer and at most one FFN
  const std::string pat = kPattern;
  int ng = 0, nd = 0;
  for (int i = 0; i < int(pat.size()); i++) {
    const char ch = pat[i];
    if (ch == 'M' || ch == '*') {
      BlockW B;
      B.mix = i, B.dsa = ch == '*';
      (B.dsa ? B.di : B.gi) = B.dsa ? nd++ : ng++;
      M.blocks.push_back(B);
      continue;
    }
    if (M.blocks.empty() || M.blocks.back().fsub >= 0) qlog::fail("load", "pattern: sublayer %d has no mixer", i);
    BlockW& B = M.blocks.back();
    B.fsub = i, B.ffn = ch == '-' ? 'd' : 'm';
  }
  if (int(pat.size()) != kSubLayers || int(M.blocks.size()) != kBlocks || ng != kGdpLayers || nd != kDsaLayers)
    qlog::fail("load", "pattern: %zu sublayers, %zu blocks, %d GDP, %d DSA", pat.size(), M.blocks.size(), ng, nd);
  for (auto& B : M.blocks) {
    qlog::where_layer() = B.mix;
    const std::string p = "layers." + std::to_string(B.mix) + ".";
    B.attn = ld.conn(p + "attention_connection.reader.", p + "attention_connection.writer.");
    B.attn_norm = ld.bf(p + "attention_norm.weight", kH);
    if (B.dsa) B.d = ld.dsa(p + "attention.");
    else B.g = ld.gdp(B.mix);
    if (B.ffn) {
      // an MoE's tensors sit under its mixer's index, a dense FFN's under its own (docs/model.md)
      const std::string own = "layers." + std::to_string(B.fsub) + ".";
      const std::string f = W.has(own + "ffn_norm.weight") ? own : p;
      B.ffnc = ld.conn(f + "ffn_connection.reader.", f + "ffn_connection.writer.");
      B.ffn_norm = ld.bf(f + "ffn_norm.weight", kH);
      if (B.ffn == 'd') {
        B.f.w1 = ld.x3(f + "ffn.ffn.w1", kH, kDenseHidden / 2);
        B.f.w2 = ld.x3(f + "ffn.ffn.w2", kDenseHidden / 2, kH);
      } else {
        B.sc = ld.conn(f + "shortcut_moe_reader.", "");
        B.m = ld.moe(f, o.experts, true);
      }
    }
  }
  qlog::where_layer() = -1;
  {
    ld.want_dt("tok_embeddings.weight", "BF16");
    auto e = W.slice("tok_embeddings.weight");  // this rank's vocabulary half (d0)
    if (e.size() != size_t(kVocabHalf) * kH * 2) qlog::fail("load", "tok_embeddings: %zu bytes on this rank", e.size());
    M.embed = ld.dev<bf16>(e.data(), e.size());
  }
  M.head = ld.x3("output", kH, kVocabHalf);
  M.norm = ld.bf("norm.weight", kH);
  M.readout = ld.conn("wide_residual_readout.", "");
  M.bytes = ld.bytes;
  if (ld.nr1) qlog::info("load", "rank%d · ablit sidecar: %d rank-1 corrections (y −= c·q·(z·x) after the linear)",
                         W.rank(), ld.nr1);
  qlog::info("load", "rank%d · weights %.2f GiB on the device (%s trunk + head %.2f GiB, experts %s; P4680 12-bit copies "
             "%.3f GiB) · %.0f s", W.rank(), M.bytes / double(1 << 30),
             ld.nfitq && ld.nexl3 ? "EXL3 + FITQ" : ld.nfitq ? "FITQ 2.0" : "EXL3", ld.ebytes / double(1 << 30),
             o.experts ? "in" : "out", ld.b12 / double(1 << 30),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return M;
}

int r1_count(const ModelW& M) {
  int n = 0;
  for (const BlockW& B : M.blocks)
    n += B.g.wo_r1.on() + B.d.wo_r1.on() + B.m.up_r1.on() + B.m.sh2_r1.on();
  return n;
}

void free_model(ModelW& M) {
  for (auto& B : M.blocks) {
    for (Conn* c : {&B.attn, &B.ffnc, &B.sc})
      if (c->d) cudaFree(c->d), c->d = nullptr;
    for (bf16* p : {B.attn_norm, B.ffn_norm})
      if (p) cudaFree(p);
    lin_free(B.g.db), lin_free(B.g.dbf);
    if (B.g.core.conv_w) cudaFree(const_cast<bf16*>(B.g.core.conv_w));  // (gdp_upload's one block)
    free_dsa(B.d);
    free_moe(B.m);
  }
  M.blocks.clear();
  for (void* p : M.dev) cudaFree(p);  // every EXL3 / FITQ part
  M.dev.clear();
  if (M.embed) cudaFree(M.embed), M.embed = nullptr;
  if (M.norm) cudaFree(M.norm), M.norm = nullptr;
  if (M.readout.d) cudaFree(M.readout.d), M.readout.d = nullptr;
}

}  // namespace PLUS_NS

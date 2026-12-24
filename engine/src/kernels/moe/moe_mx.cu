// moe_mx.cu — the MTP layer's MXFP4 routed experts as stored (contract: moe_mx.h): Mistral 5 Nano's kernels/moe wrapper
// of common kernels/expert/lat_a8.cuh (decode tiles, byte scales) at Flash's shape — the same templates, Shape<512, 10,
// 1536, 3584>, CRelu2Fi<16>.
#include "kernels/moe/moe_mx.h"

#include <vector>

#include "core/log.h"
#include "kernels/expert/lat_a8.cuh"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

namespace {
using S = expert::lata8::Shape<kMoeExperts, kMoeTopK, kMoeLatent, kMoeHiddenR>;
using Act = expert::lata8::CRelu2Fi<16>;  // squared_relu_tanh_clamp_scale 16 (FlashInfer's non-gated ClampedRelu2)
constexpr int kMxMaxRows = 64;            // decode tiles only (lat_a8 run: MT 8 / 16 up to 64 rows)
}  // namespace

struct MoeMx {
  expert::lata8::Experts<S> d;
};
struct MoeMxScratch {
  expert::lata8::Scratch<S> sc;
  uint8_t *zq = nullptr, *zs = nullptr;  // [max_rows][1536], [max_rows][kLs]
  void* base = nullptr;
  int max_rows = 0;
};

size_t moe_mx_bytes() { return size_t(kMoeExperts) * (8 * (S::kUpWords + S::kDnWords) + S::kUpScales + S::kDnScales); }

MoeMx* moe_mx_alloc() {
  auto* E = new MoeMx;
  CUDA_CHECK(cudaMalloc(&E->d.up, size_t(kMoeExperts) * S::kUpWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.dn, size_t(kMoeExperts) * S::kDnWords * 8));
  CUDA_CHECK(cudaMalloc(&E->d.ups, size_t(kMoeExperts) * S::kUpScales));
  CUDA_CHECK(cudaMalloc(&E->d.dns, size_t(kMoeExperts) * S::kDnScales));
  return E;
}

void moe_mx_put(MoeMx* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2) {
  if (e < 0 || e >= kMoeExperts) qlog::fail("moe_mx", "expert %d", e);
  std::vector<uint2> up(S::kUpWords), dn(S::kDnWords);
  std::vector<uint8_t> ups(S::kUpScales), dns(S::kDnScales);
  expert::lata8::pack_expert<S>(w1, s1, w2, s2, up.data(), ups.data(), dn.data(), dns.data());
  CUDA_CHECK(cudaMemcpy(E->d.up + size_t(e) * S::kUpWords, up.data(), S::kUpWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dn + size_t(e) * S::kDnWords, dn.data(), S::kDnWords * 8, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.ups + size_t(e) * S::kUpScales, ups.data(), S::kUpScales, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->d.dns + size_t(e) * S::kDnScales, dns.data(), S::kDnScales, cudaMemcpyHostToDevice));
}

void moe_mx_free(MoeMx* E) {
  if (!E) return;
  cudaFree(E->d.up), cudaFree(E->d.dn), cudaFree(E->d.ups), cudaFree(E->d.dns);
  delete E;
}

size_t moe_mx_scratch_bytes(int max_rows) {
  return expert::lata8::Scratch<S>::bytes(max_rows) + size_t(max_rows) * (S::L + S::kLs) + 64;
}
MoeMxScratch* moe_mx_scratch(int max_rows) {
  if (max_rows < 1 || max_rows > kMxMaxRows) qlog::fail("moe_mx", "scratch rows %d (1…%d)", max_rows, kMxMaxRows);
  auto* s = new MoeMxScratch;
  s->max_rows = max_rows;
  CUDA_CHECK(cudaMalloc(&s->base, moe_mx_scratch_bytes(max_rows)));
  s->sc.carve(s->base, max_rows);
  auto* p = static_cast<uint8_t*>(s->base) + expert::lata8::Scratch<S>::bytes(max_rows);
  s->zq = p;
  s->zs = p + size_t(max_rows) * S::L;  // L = 1536: 16-B aligned rows and planes
  return s;
}
void moe_mx_scratch_free(MoeMxScratch* s) {
  if (!s) return;
  cudaFree(s->base);
  delete s;
}

void moe_mx_experts(const MoeMx* E, MoeMxScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                    bf16* part, int ld, cudaStream_t s) {
  if (M <= 0) return;
  if (M > sc->max_rows) qlog::fail("moe_mx", "M %d > scratch %d", M, sc->max_rows);
  expert::lata8::act_rows<S>(z, ldz, M, sc->zq, sc->zs, s);
  expert::lata8::run<S, Act>(E->d, sc->sc, sc->zq, sc->zs, ids, w, M, part, ld, s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

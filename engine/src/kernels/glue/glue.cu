// glue.cu — contract: glue.h (the lookup as GLM-5.3-Flash's kernels/glue embed_half; relu2c as common
// kernels/gemm/gemm_fmt.cuh relu2c).
#include "kernels/glue/glue.h"

#include <cuda_bf16.h>

#include "core/log.h"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace PLUS_NS {
namespace {
// P380 dec_pdl + P4684 dec_pdl_more: this kernel file's step kernels as programmatic dependents (M ≤ 64)
inline bool pdl_more(int M) { return p380::on(M) && patch::on(patch::dec_pdl_more); }
}  // namespace

namespace {

__global__ void __launch_bounds__(256) k_embed(const bf16* __restrict__ table, int lo, int rows, int H,
                                               const int* __restrict__ ids, bf16* __restrict__ e) {
  const int m = blockIdx.x, id = ids[m] - lo;
  uint4* d = reinterpret_cast<uint4*>(e + size_t(m) * H);
  const bool in = id >= 0 && id < rows;
  const uint4* s = in ? reinterpret_cast<const uint4*>(table + size_t(id) * H) : nullptr;
  for (int v = threadIdx.x; v < H / 8; v += blockDim.x) d[v] = in ? s[v] : make_uint4(0, 0, 0, 0);
}

// common kernels/gemm/gemm_fmt.cuh:36-40 relu2c, verbatim: c · tanh(h · ci) (ci = fl(1/c); tanhf = libdevice
// __nv_tanhf, Triton's tldevice.tanh), max(0, ·) with NaN kept (PropagateNan.ALL), squared; the caller rounds to bf16
__device__ __forceinline__ float relu2c_v(float h, float c, float ci) {
  const float cl = __fmul_rn(c, tanhf(__fmul_rn(h, ci)));
  const float r = cl != cl ? cl : fmaxf(cl, 0.f);
  return __fmul_rn(r, r);
}
// a CTA a row, 8 values a thread a step (uint4 in, uint4 out)
template <bool PDL = false>  // (P380 dec_pdl: P380's entry first)
__global__ void __launch_bounds__(256) k_relu2c(const bf16* x, long ldx, bf16* y, long ldy, int n8, float c,
                                                float ci) {
  if constexpr (PDL) p380::enter();
  const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(blockIdx.x) * ldx);
  uint4* yr = reinterpret_cast<uint4*>(y + size_t(blockIdx.x) * ldy);
  for (int v = threadIdx.x; v < n8; v += blockDim.x) {
    uint4 u = xr[v];
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __bfloat1622float2(p[k]);
      p[k] = __floats2bfloat162_rn(relu2c_v(f.x, c, ci), relu2c_v(f.y, c, ci));
    }
    yr[v] = u;
  }
}

}  // namespace

void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s) {
  if (M <= 0) return;
  if (H % 8) qlog::fail("glue", "embed_half: H %d", H);
  k_embed<<<M, 256, 0, s>>>(table, lo, rows, H, ids, e);
  CUDA_CHECK(cudaGetLastError());
}

void relu2c(const bf16* x, long ldx, bf16* y, long ldy, int M, int n, cudaStream_t s) {
  if (M <= 0 || n <= 0) return;
  if (n % 8 || ldx % 8 || ldy % 8) qlog::fail("glue", "relu2c: n %d, ld %ld %ld (multiples of 8)", n, ldx, ldy);
  // ci = fl(1/c) as the GEMM's epilogue argument (gemm_impl.cuh: float(1.0 / double(relu2_c)))
  if (pdl_more(M))
    p380::launch(k_relu2c<true>, dim3(M), dim3(256), 0, s, x, ldx, y, ldy, n / 8, kRelu2C, float(1.0 / double(kRelu2C)));
  else k_relu2c<false><<<M, 256, 0, s>>>(x, ldx, y, ldy, n / 8, kRelu2C, float(1.0 / double(kRelu2C)));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

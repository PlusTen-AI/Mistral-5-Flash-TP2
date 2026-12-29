// glue.cu — contract: glue.h (the lookup as GLM-5.3-Flash's kernels/glue embed_half; relu2c as common
// kernels/gemm/gemm_fmt.cuh relu2c; r1_apply: the ablit sidecar's rank-1 correction, a CTA a row).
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

// r1_apply: a CTA a row — the dot of the row's x with z (8 values a thread a step), the CTA's sum, then y's columns
__global__ void __launch_bounds__(256) k_r1(const bf16* __restrict__ x, long ldx, int k8, const float* __restrict__ z,
                                            const float* __restrict__ q, float c, bf16* __restrict__ y, long ldy,
                                            int n8) {
  const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(blockIdx.x) * ldx);
  const float4* z4 = reinterpret_cast<const float4*>(z);
  float acc = 0.f;
  for (int v = threadIdx.x; v < k8; v += blockDim.x) {
    uint4 u = xr[v];
    const float4 a = z4[2 * v], b = z4[2 * v + 1];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 x0 = __bfloat1622float2(p[0]), x1 = __bfloat1622float2(p[1]), x2 = __bfloat1622float2(p[2]),
                 x3 = __bfloat1622float2(p[3]);
    acc = fmaf(x0.x, a.x, acc), acc = fmaf(x0.y, a.y, acc), acc = fmaf(x1.x, a.z, acc), acc = fmaf(x1.y, a.w, acc);
    acc = fmaf(x2.x, b.x, acc), acc = fmaf(x2.y, b.y, acc), acc = fmaf(x3.x, b.z, acc), acc = fmaf(x3.y, b.w, acc);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  __shared__ float ws[8];
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = acc;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < 8; w++) sum += ws[w];
  const float t = -c * sum;
  uint4* yr = reinterpret_cast<uint4*>(y + size_t(blockIdx.x) * ldy);
  const float4* q4 = reinterpret_cast<const float4*>(q);
  for (int v = threadIdx.x; v < n8; v += blockDim.x) {
    uint4 u = yr[v];
    const float4 a = q4[2 * v], b = q4[2 * v + 1];
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    const float qa[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 f = __bfloat1622float2(p[i]);
      p[i] = __floats2bfloat162_rn(fmaf(t, qa[2 * i], f.x), fmaf(t, qa[2 * i + 1], f.y));
    }
    yr[v] = u;
  }
}

// zstat_rows: one CTA of 128 threads over the call; thread g < n / 128 a 128-column group over every row
__global__ void __launch_bounds__(128) k_zstat(const bf16* __restrict__ x, long ldx, int M, int ng,
                                               unsigned long long* __restrict__ c) {
  const int g = threadIdx.x;
  unsigned long long ze = 0, zg = 0;
  bool all = true;
  if (g < ng)
    for (int m = 0; m < M; m++) {
      const uint4* r = reinterpret_cast<const uint4*>(x + size_t(m) * ldx + size_t(g) * 128);
      int z = 0;
      for (int v = 0; v < 16; v++) {
        const uint4 u = r[v];
        const unsigned w[4] = {u.x, u.y, u.z, u.w};
        for (int i = 0; i < 4; i++) z += ((w[i] & 0x7fffu) == 0) + ((w[i] & 0x7fff0000u) == 0);
      }
      ze += z, zg += z == 128;
      all = all && z == 128;
    }
  if (g < ng) {
    atomicAdd(c + 2, ze), atomicAdd(c + 3, zg);
    if (all) atomicAdd(c + 4, 1ull);
  }
  if (g == 0) atomicAdd(c + 0, (unsigned long long)M), atomicAdd(c + 1, (unsigned long long)M * ng * 128),
              atomicAdd(c + 5, (unsigned long long)ng);
}

}  // namespace

void zstat_rows(const bf16* x, long ldx, int M, int n, unsigned long long* c, cudaStream_t s) {
  if (M <= 0) return;
  if (n % 128 || n / 128 > 128 || ldx % 8) qlog::fail("glue", "zstat_rows: n %d, ldx %ld", n, ldx);
  k_zstat<<<1, 128, 0, s>>>(x, ldx, M, n / 128, c);
  CUDA_CHECK(cudaGetLastError());
}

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

void r1_apply(const bf16* x, long ldx, int k, const float* z, const float* q, float c, bf16* y, long ldy, int n, int M,
              cudaStream_t s) {
  if (M <= 0) return;
  if (k % 8 || n % 8 || ldx % 8 || ldy % 8)
    qlog::fail("glue", "r1_apply: k %d, n %d, ld %ld %ld (multiples of 8)", k, n, ldx, ldy);
  k_r1<<<M, 256, 0, s>>>(x, ldx, k / 8, z, q, c, y, ldy, n / 8);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

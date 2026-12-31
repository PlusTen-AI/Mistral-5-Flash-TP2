// glue.cu — contract: glue.h (the lookup as GLM-5.3-Flash's kernels/glue embed_half; relu2c as common
// kernels/gemm/gemm_fmt.cuh relu2c; r1_apply: the ablit sidecar's rank-1 correction, a CTA a row).
#include "kernels/glue/glue.h"

#include <cuda_bf16.h>

#include "core/log.h"
#include "kernels/expert/fmt_fitq.cuh"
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

namespace {
// P4827: common kernels/fitq quant_k (fitq_impl.cuh) line for line, its three outputs packed in one row
__global__ void __launch_bounds__(128) k_a8_rows(const bf16* __restrict__ x, long ldx, const half* __restrict__ sin, int in,
                                                 bool xr, uint8_t* __restrict__ out, long ldo) {
  __shared__ float ch[32];
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nkb = in / 128;
  uint8_t* o = out + size_t(row) * ldo;
  float* so = reinterpret_cast<float*>(o + in);
  float chain = 0.f;  // chain j = lane (warp w keeps j ≡ w mod 4)
  for (int kb = warp; kb < nkb; kb += 4) {
    float v[4];
    if (xr) {
      fitq::rot128f(x + size_t(row) * ldx, sin, kb * 128, lane, v);
    } else {
      uint32_t h[2];
      exl3::rot128(x + size_t(row) * ldx, sin, kb * 128, lane, h);
      const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
      const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    float sc;
    int sa;
    const uint32_t b = fitq::quant8(v, sc, sa);
    *reinterpret_cast<uint32_t*>(o + kb * 128 + 4 * lane) = b;
    if (lane == 0) so[kb] = sc;
    if (lane == (kb & 31)) chain = __fmaf_rn(sc, float(sa), chain);
  }
  if ((lane & 3) == warp) ch[lane] = chain;
  __syncthreads();
  if (warp == 0) {
    float v = ch[lane];
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, m));
    if (lane == 0) so[nkb] = v;
  }
}

// P4861 gdp_owo: gdp_oq8 — a CTA a row, k_a8_rows' operations on this rank's 10 blocks (no S: the owner's join makes the
// full row's), then the ablit dot (k_r1's 8-value groups over 128 threads, the warps' butterflies, the 4 warps in order)
__global__ void __launch_bounds__(128) k_gdp_oq8(const bf16* __restrict__ x, long ldx, const half* __restrict__ sin,
                                                 bool xr, const float* __restrict__ z, uint8_t* __restrict__ out,
                                                 long ldo) {
  constexpr int in = kGdpOqIn / 2, nkb = in / 128;  // (a slot: this rank's 1280 columns)
  __shared__ float ws[4];
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint8_t* o = out + size_t(row) * ldo;
  float* so = reinterpret_cast<float*>(o + in);
  for (int kb = warp; kb < nkb; kb += 4) {
    float v[4];
    if (xr) {
      fitq::rot128f(x + size_t(row) * ldx, sin, kb * 128, lane, v);
    } else {
      uint32_t h[2];
      exl3::rot128(x + size_t(row) * ldx, sin, kb * 128, lane, h);
      const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h[0]));
      const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h[1]));
      v[0] = p.x, v[1] = p.y, v[2] = q.x, v[3] = q.y;
    }
    float sc;
    int sa;
    const uint32_t b = fitq::quant8(v, sc, sa);
    *reinterpret_cast<uint32_t*>(o + kb * 128 + 4 * lane) = b;
    if (lane == 0) so[kb] = sc;
  }
  float acc = 0.f;
  if (z) {
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(row) * ldx);
    const float4* z4 = reinterpret_cast<const float4*>(z);
    for (int v = threadIdx.x; v < in / 8; v += 128) {
      uint4 u = xv[v];
      const float4 a = z4[2 * v], b = z4[2 * v + 1];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
      const float2 x0 = __bfloat1622float2(p[0]), x1 = __bfloat1622float2(p[1]), x2 = __bfloat1622float2(p[2]),
                   x3 = __bfloat1622float2(p[3]);
      acc = fmaf(x0.x, a.x, acc), acc = fmaf(x0.y, a.y, acc), acc = fmaf(x1.x, a.z, acc), acc = fmaf(x1.y, a.w, acc);
      acc = fmaf(x2.x, b.x, acc), acc = fmaf(x2.y, b.y, acc), acc = fmaf(x3.x, b.z, acc), acc = fmaf(x3.y, b.w, acc);
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) acc += __shfl_xor_sync(~0u, acc, m);
  }
  if (lane == 0) ws[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float d = 0.f;
#pragma unroll
    for (int w = 0; w < 4; w++) d += ws[w];
    so[nkb] = d, so[nkb + 1] = 0.f;  // (d, then the slot's pad)
  }
}
// gdp_oq8_join: a CTA a row, in place — both slots into shared memory, then the full operand [a 2560][s 20][S] and the
// two dots after it; S as quant_k makes it over 20 blocks: chain j < 20 = fl(s_j · Σa_j) from +0, the rest +0, the xor
// butterfly 1 … 16
__global__ void __launch_bounds__(128) k_gdp_oq8_join(uint8_t* __restrict__ q, long ldq) {
  constexpr int in = kGdpOqIn / 2, nkb = in / 128, sw = kGdpOqSlot / 16;  // (in, nkb: a slot's)
  __shared__ uint4 sm[2 * sw];
  uint8_t* r = q + size_t(blockIdx.x) * ldq;
  const uint4* rv = reinterpret_cast<const uint4*>(r);
  for (int i = threadIdx.x; i < 2 * sw; i += 128) sm[i] = rv[i];
  __syncthreads();
  const uint8_t* s0 = reinterpret_cast<const uint8_t*>(sm);
  const float* f0 = reinterpret_cast<const float*>(s0 + in);
  const float* f1 = reinterpret_cast<const float*>(s0 + kGdpOqSlot + in);
  uint4* wv = reinterpret_cast<uint4*>(r);
  for (int i = threadIdx.x; i < 2 * (in / 16); i += 128) {
    const int h = i / (in / 16), j = i % (in / 16);
    wv[i] = sm[h * sw + j];
  }
  float* so = reinterpret_cast<float*>(r + 2 * in);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp == 1 && lane < 2 * nkb) so[lane] = lane < nkb ? f0[lane] : f1[lane - nkb];
  if (warp == 2 && lane < 2) so[2 * nkb + 1 + lane] = lane ? f1[nkb] : f0[nkb];  // (the dots d0, d1)
  if (warp == 0) {
    float v = 0.f;
    if (lane < 2 * nkb) {
      const int h = lane / nkb, kb = lane % nkb;
      const int8_t* a = reinterpret_cast<const int8_t*>(s0 + h * kGdpOqSlot + kb * 128);
      int t = 0;
      for (int k = 0; k < 128; k++) t += a[k];
      v = __fmaf_rn(h ? f1[kb] : f0[kb], float(t), 0.f);
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, m));
    if (lane == 0) so[2 * nkb] = v;
  }
}
// gdp_r1_owo: a CTA a row — y's columns += −(c · (d0 + d1)) · q (k_r1's second half)
__global__ void __launch_bounds__(256) k_gdp_r1_owo(const uint8_t* __restrict__ qr, long ldq, const float* __restrict__ q,
                                                    float c, bf16* __restrict__ y, long ldy, int n8) {
  const float* d = reinterpret_cast<const float*>(qr + size_t(blockIdx.x) * ldq + kGdpOqIn) + kGdpOqIn / 128 + 1;
  const float t = -c * (d[0] + d[1]);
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
}  // namespace

void a8_rows(const bf16* x, long ldx, const half* sin, int in, bool xr, uint8_t* out, long ldo, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (in % 128 || ldo % 16 || ldo < in + 4 * (in / 128) + 4 || ldx % 8)
    qlog::fail("glue", "a8_rows: in %d, ldo %ld, ldx %ld", in, ldo, ldx);
  k_a8_rows<<<M, 128, 0, s>>>(x, ldx, sin, in, xr, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void gdp_oq8(const bf16* x, long ldx, const half* sin, bool xr, const float* z, uint8_t* out, long ldo, int M,
             cudaStream_t s) {
  if (M <= 0) return;
  if (ldo % 16 || ldo < kGdpOqSlot || ldx % 8) qlog::fail("glue", "gdp_oq8: ldo %ld, ldx %ld", ldo, ldx);
  k_gdp_oq8<<<M, 128, 0, s>>>(x, ldx, sin, xr, z, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}
void gdp_oq8_join(uint8_t* q, long ldq, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (ldq % 16 || ldq < kGdpOqRow) qlog::fail("glue", "gdp_oq8_join: ldq %ld", ldq);
  k_gdp_oq8_join<<<M, 128, 0, s>>>(q, ldq);
  CUDA_CHECK(cudaGetLastError());
}
void gdp_r1_owo(const uint8_t* q, long ldq, const float* qv, float c, bf16* y, long ldy, int n, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (n % 8 || ldy % 8 || ldq < kGdpOqRow) qlog::fail("glue", "gdp_r1_owo: n %d, ldy %ld", n, ldy);
  k_gdp_r1_owo<<<M, 256, 0, s>>>(q, ldq, qv, c, y, ldy, n / 8);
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

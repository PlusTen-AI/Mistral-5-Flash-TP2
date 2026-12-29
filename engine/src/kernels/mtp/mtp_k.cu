// mtp_k.cu — the MTP drafter's glue kernels (contract: mtp_k.h).
#include "kernels/mtp/mtp_k.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>

#include "core/log.h"

namespace PLUS_NS {

namespace {

constexpr int kNT = 256;

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// block sum (fixed order: warp xor tree, then the warps in order — kernels/dsk's); every thread gets the sum
__device__ __forceinline__ float block_sum(float v, float* sm /*[32]*/) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sm[w] = v;
  __syncthreads();
  float a = 0.f;
  for (int i = 0; i < nw; i++) a += sm[i];
  return a;
}
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 u;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) p[k] = __floats2bfloat162_rn(f[2 * k], f[2 * k + 1]);
  return u;
}
// y = bf16(bf16(x · r) · w), r = rsqrt(Σ x² / n + eps) (x: bf16 values) — vLLM rms_norm
__device__ __forceinline__ void norm_row(const bf16* x, int n, const bf16* w, float eps, bf16* y, float* sm) {
  float ss = 0.f;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
#pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(v[e], v[e], ss);
  }
  const float r = rsqrtf(block_sum(ss, sm) / float(n) + eps);
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8], wv[8], o[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
    unpack8(*reinterpret_cast<const uint4*>(w + c), wv);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = rbf(v[e] * r) * wv[e];
    *reinterpret_cast<uint4*>(y + c) = pack8(o);
  }
}

__global__ void __launch_bounds__(kNT) k_embed(const bf16* __restrict__ table, int off, int rows,
                                               const int* __restrict__ ids, const bf16* const* over, int n, bf16* out) {
  const int b = blockIdx.x;
  const bf16* src = over ? over[b] : nullptr;
  if (!src) {
    const int i = ids[b] - off;
    if (i >= 0 && i < rows) src = table + size_t(i) * n;
  }
  bf16* o = out + size_t(b) * n;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8)
    *reinterpret_cast<uint4*>(o + c) = src ? *reinterpret_cast<const uint4*>(src + c) : make_uint4(0, 0, 0, 0);
}

__global__ void __launch_bounds__(kNT) k_rms_ptr(const bf16* const* xs, int n, const bf16* __restrict__ w, float eps,
                                                 bf16* y, long ldy) {
  __shared__ float sm[32];
  norm_row(xs[blockIdx.x], n, w, eps, y + blockIdx.x * ldy, sm);
}

// one CTA a row: t = bf16(bf16(a + b) + r) kept in shared memory (n ≤ kMaxN: the hidden 5632, 11 KiB), then its norm
constexpr int kMaxN = 5632;
__global__ void __launch_bounds__(kNT) k_out_norm(const bf16* __restrict__ a, long lda, const bf16* __restrict__ b,
                                                  long ldb, const bf16* __restrict__ r, long ldr, int n,
                                                  const bf16* __restrict__ w, float eps, bf16* g, long ldg) {
  __shared__ float sm[32];
  __shared__ __align__(16) bf16 t[kMaxN];
  const int m = blockIdx.x;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float va[8], vb[8], vr[8], o[8];
    unpack8(*reinterpret_cast<const uint4*>(a + m * lda + c), va);
    unpack8(*reinterpret_cast<const uint4*>(b + m * ldb + c), vb);
    unpack8(*reinterpret_cast<const uint4*>(r + m * ldr + c), vr);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = rbf(va[e] + vb[e]) + vr[e];
    *reinterpret_cast<uint4*>(t + c) = pack8(o);
  }
  __syncthreads();  // (each thread reads back its own elements; the barrier only orders the block sum)
  norm_row(t, n, w, eps, g + m * ldg, sm);
}

// the clamped squared ReLU of a bf16 value h: c · tanh(h · ci), max(0, ·) with NaN kept, squared (common
// kernels/gemm/gemm_fmt.cuh relu2c — the fork's mlp.py:32-35), rounded to bf16
__global__ void k_relu2(bf16* x, long n8, float c, float ci) {
  for (long i = blockIdx.x * long(blockDim.x) + threadIdx.x; i < n8; i += long(gridDim.x) * blockDim.x) {
    float v[8];
    unpack8(reinterpret_cast<const uint4*>(x)[i], v);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float cl = __fmul_rn(c, tanhf(__fmul_rn(v[e], ci)));
      const float r = cl != cl ? cl : fmaxf(cl, 0.f);
      v[e] = __fmul_rn(r, r);
    }
    reinterpret_cast<uint4*>(x)[i] = pack8(v);
  }
}


// ---- P3241: lr_topsel / lr_rerank -------------------------------------------------------------------------------
// an fp32 value → a key whose unsigned order is the value's order (NaN: above +inf — never chosen over finite values
// in practice: the scores are finite)
__device__ __forceinline__ unsigned okey(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
constexpr int kTsT = 1024;
// one CTA a row: three radix passes (bits 31–21, 20–10, 9–0) find the K-th largest key T; then each thread takes a
// contiguous run of ids and the block's exclusive scans place every key > T and the first (K − count above) keys == T
// by ascending id
__global__ void __launch_bounds__(kTsT) k_topsel(const float* __restrict__ sc, int n, int K, int* __restrict__ idx,
                                                 float* __restrict__ lh) {
  const int b = blockIdx.x, t = threadIdx.x;
  const float* x = sc + size_t(b) * n;
  float* o = lh + size_t(b) * n;
  __shared__ unsigned hist[2048];
  __shared__ unsigned s_pre, s_need, s_scan[kTsT];
  const float ninf = __int_as_float(0xff800000);
  for (int i = t; i < n; i += kTsT) o[i] = ninf;
  unsigned pre = 0, need = K;  // the prefix of T's key found so far, the ranks still to place below it
  const int shifts[3] = {21, 10, 0}, widths[3] = {11, 11, 10};
  for (int p = 0; p < 3; p++) {
    const int sh = shifts[p], nb = 1 << widths[p];
    for (int i = t; i < nb; i += kTsT) hist[i] = 0;
    __syncthreads();
    const unsigned hm = p == 0 ? 0u : (0xffffffffu << (shifts[p - 1]));
    for (int i = t; i < n; i += kTsT) {
      const unsigned k = okey(x[i]);
      if ((k & hm) == pre) atomicAdd(&hist[(k >> sh) & (nb - 1)], 1u);
    }
    __syncthreads();
    if (t == 0) {  // from the top bin down: the bin holding the need-th largest
      unsigned c = 0;
      int bin = nb - 1;
      for (; bin > 0; bin--) {
        if (c + hist[bin] >= need) break;
        c += hist[bin];
      }
      s_pre = pre | (unsigned(bin) << sh), s_need = need - c;
    }
    __syncthreads();
    pre = s_pre, need = s_need;
    __syncthreads();
  }
  const unsigned T = pre;  // the K-th largest key; need = how many keys == T are taken
  const int per = (n + kTsT - 1) / kTsT, i0 = t * per, i1 = min(n, i0 + per);
  unsigned gt = 0, eq = 0;
  for (int i = i0; i < i1; i++) {
    const unsigned k = okey(x[i]);
    gt += k > T, eq += k == T;
  }
  // exclusive scans of gt and eq over the threads (ids ascending with t)
  auto scan = [&](unsigned v) {
    s_scan[t] = v;
    __syncthreads();
    for (int off = 1; off < kTsT; off <<= 1) {
      const unsigned a = t >= off ? s_scan[t - off] : 0u;
      __syncthreads();
      s_scan[t] += a;
      __syncthreads();
    }
    const unsigned r = s_scan[t] - v, tot = s_scan[kTsT - 1];
    __syncthreads();
    return make_uint2(r, tot);
  };
  const uint2 g = scan(gt), e = scan(eq);
  unsigned pg = g.x, pe = e.x;
  for (int i = i0; i < i1; i++) {
    const unsigned k = okey(x[i]);
    if (k > T) idx[size_t(b) * K + pg++] = i;
    else if (k == T) {
      if (pe < need) idx[size_t(b) * K + g.y + pe] = i;
      pe++;
    }
  }
}
// a warp a candidate: the row's 176 (k / 32) blocks, lane = (block within a step of 8, word t): codes word of k 32kb + 8t
// … +7 in nibble order [6, 4, 2, 0, 7, 5, 3, 1] at tile block + (gg·4 + t)·8 + 4h, the e4m3 scale of group j at
// + 16j + 2gg + h (kernels/linear nvfp4_upload)
__global__ void __launch_bounds__(256) k_rerank(const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc,
                                                float gm, int k, const bf16* __restrict__ g, long ldg,
                                                const int* __restrict__ idx, int K, float* __restrict__ lh, long ldh) {
  const int b = blockIdx.y, j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (j >= K) return;
  const int r = idx[size_t(b) * K + j];
  const int T = r >> 4, rr = r & 15, gg = rr & 7, h = rr >> 3, KB = k / 32;
  const bf16* gr = g + size_t(b) * ldg;
  constexpr float tab[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  constexpr int ord[8] = {6, 4, 2, 0, 7, 5, 3, 1};
  float acc = 0.f;
  for (int q = lane; q < KB * 4; q += 32) {  // q = kb · 4 + t, ascending per lane
    const int kb = q >> 2, t = q & 3;
    const size_t blk = size_t(T) * KB + kb;
    uint32_t word;
    memcpy(&word, w + blk * 256 + (gg * 4 + t) * 8 + 4 * h, 4);
    const int k0 = kb * 32 + 8 * t, grp = (8 * t) >> 4;
    __nv_fp8_e4m3 e;
    e.__x = sc[blk * 32 + 16 * grp + 2 * gg + h];
    const float s = float(e);
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) part = fmaf(__bfloat162float(gr[k0 + ord[i]]), tab[(word >> (4 * i)) & 15], part);
    acc = fmaf(part, s, acc);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) lh[size_t(b) * ldh + r] = acc * gm;
}
__global__ void k_gdump(const bf16* __restrict__ g, int B, int n, bf16* __restrict__ ring, unsigned* cnt, int cap) {
  __shared__ unsigned base;
  if (threadIdx.x == 0) base = atomicAdd(cnt, unsigned(B));
  __syncthreads();
  for (int b = 0; b < B; b++) {
    if (int(base) + b >= cap) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ring[size_t(base + b) * n + i] = g[size_t(b) * n + i];
  }
}
}  // namespace

void mtp_relu2(bf16* x, long n, float c, cudaStream_t s) {
  if (n <= 0) return;
  if (n % 8 || !(c > 0.f)) qlog::fail("mtp", "mtp_relu2: n %ld (a multiple of 8), c %g", n, c);
  const long n8 = n / 8;
  const int blocks = int(std::min<long>((n8 + kNT - 1) / kNT, 96));
  k_relu2<<<blocks, kNT, 0, s>>>(x, n8, c, 1.f / c);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_embed(const bf16* table, int off, int rows, const int* ids, const bf16* const* over, int B, int n, bf16* out,
               cudaStream_t s) {
  if (B <= 0) return;
  k_embed<<<B, kNT, 0, s>>>(table, off, rows, ids, over, n, out);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_rms_ptr(const bf16* const* xs, int M, int n, const bf16* w, float eps, bf16* y, long ldy, cudaStream_t s) {
  if (M <= 0) return;
  k_rms_ptr<<<M, kNT, 0, s>>>(xs, n, w, eps, y, ldy);
  CUDA_CHECK(cudaGetLastError());
}

void mtp_out_norm(const bf16* routed, long ldr, const bf16* shared, long lds, const bf16* r, long ldres, int M, int n,
                  const bf16* w, float eps, bf16* g, long ldg, cudaStream_t s) {
  if (M <= 0) return;
  if (n > kMaxN || n % 8) qlog::fail("mtp", "mtp_out_norm: n %d (≤ %d, a multiple of 8)", n, kMaxN);
  k_out_norm<<<M, kNT, 0, s>>>(routed, ldr, shared, lds, r, ldres, n, w, eps, g, ldg);
  CUDA_CHECK(cudaGetLastError());
}

void lr_topsel(const float* sc, int B, int n, int K, int* idx, float* lh, cudaStream_t s) {
  if (B <= 0) return;
  if (n <= 0 || n > (1 << 20) || K < 1 || K > 1024 || K > n) qlog::fail("mtp", "lr_topsel: n %d, K %d", n, K);
  k_topsel<<<B, kTsT, 0, s>>>(sc, n, K, idx, lh);
  CUDA_CHECK(cudaGetLastError());
}

void lr_rerank(const void* w, const uint8_t* sc, float gs, int k, const bf16* g, long ldg, const int* idx, int K, int B,
               float* lh, long ldh, cudaStream_t s) {
  if (B <= 0) return;
  if (k % 256) qlog::fail("mtp", "lr_rerank: k %d", k);
  k_rerank<<<dim3((K + 7) / 8, B), 256, 0, s>>>(static_cast<const uint8_t*>(w), sc, gs * (1.f / 256.f), k, g, ldg, idx,
                                                K, lh, ldh);
  CUDA_CHECK(cudaGetLastError());
}

void gdump_rows(const bf16* g, int B, int n, bf16* ring, unsigned* cnt, int cap, cudaStream_t s) {
  if (B <= 0) return;
  k_gdump<<<1, 256, 0, s>>>(g, B, n, ring, cnt, cap);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

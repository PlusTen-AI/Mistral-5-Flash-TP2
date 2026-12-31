// moe.cu — Mistral 5 Flash's routed latent MoE on this rank (contract and numerics: moe.h): the routing, the plan of a
// call's pairs, the operand rotation, the up (w1, the act, the down's operand rotation), the down (w2), the combine in
// slot order, the latent RMSNorm; the pack / W' of the EXL3 matrices.
//
// Sources (the verified paths each piece starts from):
//   DSV4.1 kernels/moe/moe.cu  rot4 / pack_h4 / k_rot, chain_dec (16-row items, operands from L2), chain_pf (64-row items
//                              staged by cp.async, double-buffered), the 256-column CTA of 8 warps each a Grp pair, the
//                              smem epilogue in 128-blocks, the member ranges of the prompt kind, PlanOut, k_pack,
//                              k_wprime, launch (PDL); its gate | up pair dropped (non-gated), the up epilogue's act and
//                              the routing weight moved to the combine, the down written fp32 by pair
//   Mistral 5 Nano kernels/moe k_route (the fork's Triton routing arithmetic) with the key in logit space, k_latent_norm
//                              at 1536, the slot-order fma combine (lat_a8.cuh k_combine), the act (lat_a8.cuh CRelu2Fi<16>)
//   common kernels/expert/fmt_exl3.cuh (Grp, fwht128, mma, load4), moe_common plan.cuh / route.cuh / sync.cuh
// Flow (P = 10·M pairs, pair p = 10·t + k; members = the pairs grouped by expert, m a member index):
//   plan     moe_common plan_count + plan_place over ids (one chunk at dec, 64 for a prompt chunk): items of ≤ 16 / 64
//            members of one expert (a FITQ layer's prompt chunk: ≤ 128, its up and down k_fpf / A8 k_fq8)
//   rot      xh row m − m0 = fp16(H128(z[t] · suh1[e]) · 2^-3.5)      (CTA = a member; dec: every member, m0 = 0)
//   up       CTA = (item, 256 of the expert's n_e columns): warp w the Grp pair of column tiles 16 b + 2 w, + 1; 96 k
//            tiles. Epilogue (per member row, two 128-blocks): g, h = act(g), the down's rotation → xd row m − m0 (fp16).
//            The grid holds the layer's widest expert: a CTA past its expert's n_e returns before it loads; n_e an odd
//            number of 128-blocks: its last CTA is half (warps 4 … 7 load and multiply nothing, one 128-block stored)
//   down     CTA = (item, 256 of the 1536 columns); n_e / 16 k tiles. Epilogue: d (fp32) → y[p] (by pair)
//   combine  CTA = a row: out = fma chain over its 10 slots of w · y[p] from 0 (fp32), stored fp32 or bf16
//   A prompt chunk runs rot → up → down per member range [m0, m1) of ≤ 8192 members (an integer partition; a member's
//   chains are the same in any range): xh / xd hold one range.
//   P2985 moe_pf_win (prompt chunk, more than one range): a range's up / down grids cover only its own items (k_rwin:
//   the item holding each range's first member → a window of items a range; a CTA row an item of it) instead of every
//   item of the chunk (all but ~1/10 of those CTAs returned at once) — the same (item, column block) CTAs: same bits.
//   P2987 moe_pf_swap (prompt chunk): the down in Ergo P2950's form (k_pfs: the decoded tile as the MMA's A, 8-row
//   groups of members as B, 128-k chunks through 3 swizzled stages, weights under an L2 evict_normal policy) — the same
//   chains and dn_finish: same bits.
// Mixed widths: every GEMM kernel is a __global__ preamble (the item, the expert's table entry: packed-word offsets, the
// two widths, n_e, the offset of its svh1 / suh2) + a body templated on K2 (with_k2: CTA-uniform). The hidden n_e sets
// only extents and offsets (the up's columns and its k stride, the down's k tiles): every chain is the one of the
// fixed-width kernels, so all-7168 layers keep their bits. Launches are programmatic dependents (PDL) after the plan:
// each waits (griddepcontrol.wait) before it reads its predecessor's output; up / down read their item and request
// their first weight groups before the wait (the plan finished at least two launches back). Launch order and loads only:
// no value depends on them.
#include "kernels/moe/moe.h"

#include <cuda.h>  // (P4831: CUtensorMap)

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"
#include "kernels/expert/fmt_fitq.cuh"
#include "kernels/latent/dev.cuh"
#include "kernels/moe_common/plan.cuh"
#include "kernels/moe_common/route.cuh"
#include "kernels/moe_common/sync.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"
#include "model/patches.h"

namespace PLUS_NS {
namespace {
// P380 dec_pdl + P4684 dec_pdl_more: this kernel file's step kernels as programmatic dependents (M ≤ 64)
inline bool pdl_more(int M) { return p380::on(M) && patch::on(patch::dec_pdl_more); }
}  // namespace


namespace {

using exl3::fwht128;
using exl3::kHad;
using exl3::load4;
using moe_common::pdl_trigger;
using moe_common::pdl_wait;
// the expert group policy of a width: EXL3 mul1 (Grp<5 … 8, 10>) or FITQ 2.0 (FGrp<0x87>: Grp<7>'s packing and
// interface, the values q − c — moe.h moe_set_fitq; the chains are the same code)
template <int K2>
using G = std::conditional_t<moe_k2_fitq(K2), fitq::FGrp<K2>, exl3::Grp<K2, exl3::kMul1>>;

constexpr int kLat = kMoeLatent, kNi = kMoeHiddenR, kNE = kMoeExperts, kTK = kMoeTopK;
constexpr int kRowsDec = 16, kRowsPf = 64;  // members an item (dec / prompt chunk)
constexpr int kPlanPC = 64;                 // chunks of a prompt chunk's plan (dec: 1)
constexpr int kAS = 72;                     // prefill operand stage row stride (64 fp16 + 8: conflict-free ldmatrix)
constexpr int kEyS = 260;                   // epilogue row stride (floats)
constexpr int kXRange = 8192;               // prompt chunk: members a rot + up + down range (xh / xd rows)
// (kNi: the widest n_e — xd's row stride; an expert's n_e is a multiple of 128 ≤ kNi: moe_alloc)
static_assert(kLat % 256 == 0 && kNi % 128 == 0, "256-column CTAs on the down, 128-blocks on the up");
static_assert(kLat % 64 == 0 && (kLat / 16) % 4 == 0 && kMoeHiddenMin / 2 % 128 == 0, "64-k chunks, KT 4 groups");
static_assert(kTK * kMoeDecMax <= kXRange, "a dec call's members fit one range");
static_assert(kLat == 6 * 256 && kNE == 32 * 16, "route / norm lane layouts");

template <int K2>
using GW = typename exl3::GrpWords<K2>::T;  // a lane's words of one group (uint4; K 5: GrpW10)
// what G<K2>::dec takes for the lane: its number (EXL3), or the FITQ lane's decode constants made once a chain (FGrp::Lane)
template <int K2, bool FQ = moe_k2_fitq(K2)>
struct LaneOf {
  using T = int;
  __device__ static __forceinline__ int make(int lane) { return lane; }
};
template <int K2>
struct LaneOf<K2, true> {
  using T = typename fitq::FGrp<K2>::Lane;
  __device__ static __forceinline__ T make(int lane) { return T(lane); }
};

// the width switch (moe_alloc checked moe_k2_any: 5 … 8, 10; CTA-uniform, no divergence)
template <class F>
__device__ __forceinline__ void with_k2(int k2, F&& f) {
  if (k2 == 5) f(std::integral_constant<int, 5>{});
  else if (k2 == 6) f(std::integral_constant<int, 6>{});
  else if (k2 == 7) f(std::integral_constant<int, 7>{});
  else if (k2 == 8) f(std::integral_constant<int, 8>{});
  else if (k2 == kMoeFq3p5) f(std::integral_constant<int, kMoeFq3p5>{});
  else f(std::integral_constant<int, 10>{});
}

__device__ __forceinline__ uint32_t ld32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 pack_h4(const float (&v)[4]) {  // fp16(v · 2^-3.5), 4 values
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { exl3::mma(d, a, b); }
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const half* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void st4(float* p, const float (&v)[4]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void st4(bf16* p, const float (&v)[4]) {  // one rounding each
  const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ uint32_t bf2u(float x, float y) {  // bf16(x), bf16(y) — one rounding each
  const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ---- y, the expert outputs by pair [P][1536] (P4845 moe_y_bf16): bf16 — the official form, FlashInfer 0.7.6.post1's
// GEMM2 out_dtype bf16 (fused_moe.py _intermediate_c_dtype: y = bf16(acc), unweighted) that its deterministic finalize
// moe_unpermute reads — or fp32 (off: the base). The scratch's buffer with its call-uniform dtype (bf); YAt an element
// offset into it (a.y + o, as a float pointer's arithmetic: every site's offsets the same in either dtype).
struct YBuf {
  void* p;
  int bf;
};
struct YAt {
  void* p;
  size_t o;
  int bf;
};
__host__ __device__ __forceinline__ YAt operator+(const YBuf b, size_t o) { return YAt{b.p, o, b.bf}; }
__host__ __device__ __forceinline__ YAt operator+(const YAt a, size_t o) { return YAt{a.p, a.o + o, a.bf}; }
__device__ __forceinline__ void st4(const YAt y, const float (&v)[4]) {
  if (y.bf) st4(static_cast<bf16*>(y.p) + y.o, v);
  else st4(static_cast<float*>(y.p) + y.o, v);
}
__device__ __forceinline__ void st2(const YAt y, float a, float b) {
  if (y.bf) *reinterpret_cast<uint32_t*>(static_cast<bf16*>(y.p) + y.o) = bf2u(a, b);
  else *reinterpret_cast<float2*>(static_cast<float*>(y.p) + y.o) = make_float2(a, b);
}
__device__ __forceinline__ void st16(const YAt y, const float (&v)[16]) {  // 16 consecutive values
  if (y.bf) {
    uint4* q = reinterpret_cast<uint4*>(static_cast<bf16*>(y.p) + y.o);
    q[0] = make_uint4(bf2u(v[0], v[1]), bf2u(v[2], v[3]), bf2u(v[4], v[5]), bf2u(v[6], v[7]));
    q[1] = make_uint4(bf2u(v[8], v[9]), bf2u(v[10], v[11]), bf2u(v[12], v[13]), bf2u(v[14], v[15]));
  } else {
    float4* q = reinterpret_cast<float4*>(static_cast<float*>(y.p) + y.o);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
  }
}
// 4 values past L1 (bf16 widened exactly)
__device__ __forceinline__ float4 ld4cg(const YAt y) {
  if (!y.bf) return __ldcg(reinterpret_cast<const float4*>(static_cast<const float*>(y.p) + y.o));
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(static_cast<const bf16*>(y.p) + y.o));
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                     __uint_as_float(u.y & 0xffff0000u));
}
// the combine's step of slot k (P4845: the official deterministic finalize, moe_unpermute — slot 0 an fp32 multiply,
// later slots an fp32 fma, in slot order; off: the base's fma from +0 at every slot)
__device__ __forceinline__ float comb_step(bool mul0, int k, float wk, float d, float acc) {
  return mul0 && k == 0 ? __fmul_rn(wk, d) : __fmaf_rn(wk, d, acc);
}

// ---- the act: FlashInfer's non-gated ClampedRelu2, limit 16 (moe.h) — kernels/expert/lat_a8.cuh CRelu2Fi<16>, the same
// instructions (copied: this file keeps kernels/gemm out). 1/16, · 16 and 2·x exact; the rest one rounding each.
__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float act_crelu2(float u) {
  const float a = __fmul_rn(u, 1.0f / 16.0f);
  const float e = ex2_approx_ftz(__fmul_rn(-(2.0f * a), 1.4426950408889634f));
  const float t = __fsub_rn(2.0f * rcp_approx_ftz(__fadd_rn(1.0f, e)), 1.0f);
  const float r = fmaxf(t * 16.0f, 0.f);
  return __fmul_rn(r, r);
}

// rotated input block of one row: fp16(H128(x · suh) · 2^-3.5), the lane's 4 values (DSV4.1 rot4)
__device__ __forceinline__ uint2 rot4(const bf16* x, const half* suh, int lane) {
  float v[4], s[4];
  load4(x + 4 * lane, v);
  load4(suh + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  return pack_h4(v);
}
// up epilogue of one member row's 128-block (lane: columns 4·lane + j): g = H128(acc) · 2^-3.5 · svh1 (fp32), h = act(g),
// xd = fp16(H128(h · suh2) · 2^-3.5). sv1 / su2: the expert's vectors at the block's first column (its n_e back to back).
__device__ __forceinline__ void up_finish(float (&v)[4], int lane, const half* sv1, const half* su2, half* xd) {
  fwht128(v, lane);
  float s1[4], s2[4], o[4];
  load4(sv1 + 4 * lane, s1);
  load4(su2 + 4 * lane, s2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = __fmul_rn(__fmul_rn(v[j], kHad), s1[j]);
    o[j] = __fmul_rn(act_crelu2(g), s2[j]);
  }
  fwht128(o, lane);
  *reinterpret_cast<uint2*>(xd + 4 * lane) = pack_h4(o);
}
// down epilogue of one row's 128-block: d = H128(acc) · 2^-3.5 · svh2 → y (fp32, or P4845 bf16: one rounding)
__device__ __forceinline__ void dn_finish(float (&v)[4], int lane, const half* svd, const YAt y) {
  fwht128(v, lane);
  float sv[4];
  load4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(__fmul_rn(v[j], kHad), sv[j]);
  st4(y + 4 * lane, v);
}
// FITQ (moe.h moe_set_fitq): the row scale f = fl(s_row · unit) before the output Hadamard, the out signs after it —
// up: g = H128(acc · f1) · 2^-3.5 · σ_out1, h = act(g), xd = fp16(H128(h · σ_in2) · 2^-3.5); down: d = H128(acc · f2) ·
// 2^-3.5 · σ_out2. (f1 / so1 / si2: the expert's planes at the block's first column; f2 / so2 likewise.)
__device__ __forceinline__ void scale4(float (&v)[4], const float* f) {
  const float4 q = *reinterpret_cast<const float4*>(f);
  v[0] = __fmul_rn(v[0], q.x), v[1] = __fmul_rn(v[1], q.y), v[2] = __fmul_rn(v[2], q.z), v[3] = __fmul_rn(v[3], q.w);
}
__device__ __forceinline__ void up_finish_fq(float (&v)[4], int lane, const float* f1, const half* so1, const half* si2,
                                             half* xd) {
  scale4(v, f1 + 4 * lane);
  up_finish(v, lane, so1, si2, xd);
}
__device__ __forceinline__ void dn_finish_fq(float (&v)[4], int lane, const float* f2, const half* so2, const YAt y) {
  scale4(v, f2 + 4 * lane);
  dn_finish(v, lane, so2, y);
}

// ---- routing (Mistral 5 Nano kernels/moe k_route; the key in logit space) ------------------------------------------
// Triton's fp32 lowering: `/` = div.full.f32, tl.exp = ex2.approx.f32 of x · log2 e (one fp32 multiply first)
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float tl_exp(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(__fmul_rn(x, 1.4426950408889634f)));
  return r;
}
__device__ __forceinline__ float tl_sigmoid(float x) { return div_full(1.0f, __fadd_rn(1.0f, tl_exp(-x))); }

// one row by a warp: lane holds experts 16·lane + j (j < 16, four 16-B loads from lpf: its 16 logits) → slot `lane`'s
// expert id and weight (lanes < kTK; every lane takes part in the shuffles)
__device__ __forceinline__ void route_row(const float* __restrict__ lpf, const float* __restrict__ bias, int lane,
                                          int& id_out, float& w_out) {
  float s[16];
  uint32_t key[16];
  const float4* lp = reinterpret_cast<const float4*>(lpf);
  const float4* bp = reinterpret_cast<const float4*>(bias + 16 * lane);
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float4 l = __ldg(lp + q), b = __ldg(bp + q);
    const float lv[4] = {l.x, l.y, l.z, l.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = 4 * q + i;
      s[j] = tl_sigmoid(lv[i]);
      float k = __fadd_rn(lv[i], bv[i]);             // BIAS_ON_LOGITS: logits + bias
      if (k != k) k = __int_as_float(0x7f800000);  // NaN → +inf
      key[j] = moe_common::okey(k);
    }
  }
  int id;
  uint32_t kv;
  float sv;
  moe_common::topk_blocked<16, kTK>(key, s, lane, id, kv, sv);
  // tl.sum over the 16 slots (lanes ≥ 10 hold 0): xor 8, 4, 2, 1 — the tree (a_i + a_i+8), + 4, + 2, + 1 on every lane
  float t = lane < kTK ? sv : 0.f;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, o));
  id_out = id;
  w_out = lane < kTK ? __fmul_rn(div_full(sv, t), kMoeRoutedScale) : 0.f;
}
// a warp a row (route_row). PDL (P380 dec_pdl): P380's entry first
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_route(const float* __restrict__ lg, int ldl, const float* __restrict__ bias,
                                               int M, int* __restrict__ ids, float* __restrict__ w) {
  if constexpr (PDL) p380::enter();
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  int id;
  float wv;
  route_row(lg + size_t(row) * ldl + 16 * lane, bias, lane, id, wv);
  if (lane < kTK) ids[size_t(row) * kTK + lane] = id, w[size_t(row) * kTK + lane] = wv;
}
// P4901 moe_router_pair: the same rows from the router's two halves (lanes 0 … 15 lo, 16 … 31 hi; ldh each)
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_route_h(const float* __restrict__ lo, const float* __restrict__ hi, int ldh,
                                                 const float* __restrict__ bias, int M, int* __restrict__ ids,
                                                 float* __restrict__ w) {
  if constexpr (PDL) p380::enter();
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  int id;
  float wv;
  route_row((lane < 16 ? lo : hi) + size_t(row) * ldh + 16 * (lane & 15), bias, lane, id, wv);
  if (lane < kTK) ids[size_t(row) * kTK + lane] = id, w[size_t(row) * kTK + lane] = wv;
}

// ---- latent RMSNorm1536 (Mistral 5 Nano k_latent_norm at 768 → 1536): a warp a row, lane l holds columns 256i + 8l … +7
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// P4870 moe_lat_mix (LatX, all null / 0: the plain norm): r2 — the peer's partial (DSA blocks: the wo gather's second
// piece): the input is bf16(float(r) + float(r2)) per element — the transport's all-reduce sum (rdma_ar add2), written
// back over r (the latent as the all-reduce would leave it: taps) · z — nz columns of each row set to −0.0 (0x8000: the
// up's peer half in the FFN all-reduce's row, x + (−0) = x)
struct LatX {
  bf16* r2 = nullptr;
  int ldr2 = 0;
  bf16* z = nullptr;
  int ldz = 0, nz = 0;
};
template <bool PDL = false>
__global__ void __launch_bounds__(128) k_latent_norm(const bf16* __restrict__ r, int ldr, const bf16* __restrict__ wt,
                                                     int M, bf16* __restrict__ out, int ldo, LatX X) {
  if constexpr (PDL) p380::enter();
  constexpr int NB = kLat / 256;  // 6
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= M) return;
  if (X.z)  // (before the wait would do too: nothing reads it until the FFN all-reduce)
    for (int c = 8 * lane; c < X.nz; c += 256)
      *reinterpret_cast<uint4*>(X.z + size_t(row) * X.ldz + c) = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
  float x[8 * NB];
#pragma unroll
  for (int i = 0; i < NB; i++) {
    const uint4 v = *reinterpret_cast<const uint4*>(r + size_t(row) * ldr + 256 * i + 8 * lane);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    if (X.r2) {
      const uint4 v2 = *reinterpret_cast<const uint4*>(X.r2 + size_t(row) * X.ldr2 + 256 * i + 8 * lane);
      const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
      uint32_t o[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        x[8 * i + 2 * j] = bf16r(__fadd_rn(bf_lo(u[j]), bf_lo(u2[j])));
        x[8 * i + 2 * j + 1] = bf16r(__fadd_rn(bf_hi(u[j]), bf_hi(u2[j])));
        o[j] = pack_bf2(x[8 * i + 2 * j], x[8 * i + 2 * j + 1]);
      }
      *reinterpret_cast<uint4*>(const_cast<bf16*>(r) + size_t(row) * ldr + 256 * i + 8 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
      continue;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) x[8 * i + 2 * j] = bf_lo(u[j]), x[8 * i + 2 * j + 1] = bf_hi(u[j]);
  }
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 8 * NB; i++) a = __fmaf_rn(x[i], x[i], a);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
  const float sc = rsqrtf(__fadd_rn(__fdiv_rn(a, float(kLat)), kMoeNormEps));
#pragma unroll
  for (int i = 0; i < NB; i++) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wt + 256 * i + 8 * lane);
    const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float y0 = __fmul_rn(bf16r(__fmul_rn(x[8 * i + 2 * j], sc)), bf_lo(u[j]));
      const float y1 = __fmul_rn(bf16r(__fmul_rn(x[8 * i + 2 * j + 1], sc)), bf_hi(u[j]));
      o[j] = pack_bf2(y0, y1);
    }
    *reinterpret_cast<uint4*>(out + size_t(row) * ldo + 256 * i + 8 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// ---- plan (moe_common plan_place's output: items of ≤ R members; DSV4.1 PlanOut) ----------------------------------
template <int R>
struct PlanOut {
  int4* items;
  int* info;
  int* members;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int) const {
    for (int j = 0; j < nt; ++j) items[on + j] = make_int4(e, oc + j * R, min(R, c - j * R), 0);
  }
  __device__ __forceinline__ void total(int placed, int nt, int na) const {
    info[0] = nt, info[1] = na, info[2] = placed, info[3] = 0;
  }
  __device__ __forceinline__ void pair(int m, int p) const { members[m] = p; }
};

// ---- P4900 moe_route_plan: the routing and the dec kind's plan in one CTA of kNE threads ---------------------------------
// Warp w routes rows w, w + 16, … (route_row: k_route's / k_route_h's arithmetic); after the barrier the CTA's own ids
// (kept in shared memory too) are counted per expert (shared atomics: order-free — plan_count's counts) and placed by
// moe_common plan_place's code at PC = 1, chunk 0 (hist[0] = those counts): the same items / info / members as
// plan_count<kNE, 1, true> + plan_place<kNE, kRowsDec, 1, true> over these ids. TWO: logits as the router's halves.
template <bool PDL, bool TWO>
__global__ void __launch_bounds__(kNE) k_route_plan(const float* __restrict__ lo, const float* __restrict__ hi, int ld,
                                                    const float* __restrict__ bias, int M, int* __restrict__ ids,
                                                    float* __restrict__ w, PlanOut<kRowsDec> out) {
  constexpr int E = kNE, NP = kRowsDec, NW = E / 32;
  __shared__ int s_ids[kMoeDecMax * kTK];
  __shared__ int cnt[E];
  __shared__ uint16_t h[NW][E];  // (plan_place's) a sub-chunk's counts, then its bases inside the chunk's
  __shared__ int s_off[E], s_wc[NW], s_wn[NW], s_wa[NW];
  if constexpr (PDL) p380::enter();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int P = M * kTK;
  cnt[tid] = 0;
  for (int row = warp; row < M; row += NW) {
    const float* lp = TWO ? (lane < 16 ? lo : hi) + size_t(row) * ld + 16 * (lane & 15) : lo + size_t(row) * ld + 16 * lane;
    int id;
    float wv;
    route_row(lp, bias, lane, id, wv);
    if (lane < kTK) {
      ids[size_t(row) * kTK + lane] = id, w[size_t(row) * kTK + lane] = wv;
      s_ids[row * kTK + lane] = id;
    }
  }
  __syncthreads();
  for (int i = tid; i < P; i += E) {  // (plan_count, Check)
    const int e = s_ids[i];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  // plan_place at cb = 0 of PC = 1: base 0, the expert's total c = its count
  const int base = 0, c = cnt[tid];
  const int nt = (c + NP - 1) / NP, ia0 = c > 0;
  int ic = c, in = nt, ia = ia0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, ic, o), y = __shfl_up_sync(0xffffffffu, in, o),
              z = __shfl_up_sync(0xffffffffu, ia, o);
    if (lane >= o) ic += x, in += y, ia += z;
  }
  if (lane == 31) s_wc[warp] = ic, s_wn[warp] = in, s_wa[warp] = ia;
  for (int i = tid; i < NW * E / 2; i += E) reinterpret_cast<uint32_t*>(&h[0][0])[i] = 0;
  __syncthreads();
  {
    int bc = 0, bn = 0, ba = 0;
    for (int v = 0; v < warp; v++) bc += s_wc[v], bn += s_wn[v], ba += s_wa[v];
    const int oc = bc + ic - c, on = bn + in - nt, oa = ba + ia - ia0;
    s_off[tid] = oc + base;
    out.expert(tid, c, oc, nt, on, oa);
    if (tid == E - 1) out.total(oc + c, on + nt, oa + ia0);
  }
  const int b0 = 0, b1 = P;
  const int sub = (b1 - b0 + NW - 1) / NW, s0 = min(b1, b0 + warp * sub), s1 = min(b1, s0 + sub);
  constexpr int U = 4;
  auto fetch = [&](int i0, int (&v)[U]) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + 32 * u + lane;
      v[u] = i < s1 ? s_ids[i] : -1 - lane;  // idle lanes: distinct negatives, alone in their match group
      if (v[u] < 0 || v[u] >= E) v[u] = -1 - lane;  // (Check: [0, E) only)
    }
  };
  for (int i0 = s0; i0 < s1; i0 += 32 * U) {
    int v[U];
    fetch(i0, v);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const unsigned mask = __match_any_sync(0xffffffffu, v[u]);
      if (v[u] >= 0 && lane == __ffs(mask) - 1) h[warp][v[u]] += __popc(mask);
      __syncwarp();
    }
  }
  __syncthreads();
  {
    int run = s_off[tid];
    for (int v = 0; v < NW; v++) {
      const int x = h[v][tid];
      h[v][tid] = uint16_t(run - s_off[tid]);
      run += x;
    }
  }
  __syncthreads();
  for (int i0 = s0; i0 < s1; i0 += 32 * U) {
    int v[U];
    fetch(i0, v);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + 32 * u + lane;
      const unsigned mask = __match_any_sync(0xffffffffu, v[u]);
      if (v[u] >= 0) out.pair(s_off[v[u]] + h[warp][v[u]] + __popc(mask & ((1u << lane) - 1u)), i);
      __syncwarp();
      if (v[u] >= 0 && lane == __ffs(mask) - 1) h[warp][v[u]] += __popc(mask);
      __syncwarp();
    }
  }
}

// ---- experts ----------------------------------------------------------------------------------------------------------
// expert e's table entry: x / y = its packed w1 / w2 word offsets, z = k2 of w1 | k2 of w2 << 8 | n_e << 16, w = the
// offset of its n_e values in svh1 / suh2
__device__ __forceinline__ int ent_k2(const uint4 x, bool up) { return int(up ? x.z & 0xffu : (x.z >> 8) & 0xffu); }
__device__ __forceinline__ int ent_n(const uint4 x) { return int(x.z >> 16); }
struct ExpArgs {
  const uint32_t* w1;  // packed w1 of every expert (at et[e].x words)
  const uint32_t* w2;  // (at et[e].y words)
  const uint4* et;     // [512] the experts' entries (above)
  const half* suh1;    // [512][1536]
  const half* svh1;    // [Σ n_e] (expert e at et[e].w)
  const half* suh2;    // [Σ n_e]
  const half* svh2;    // [512][1536]
  const float* f1;     // FITQ: [Σ n_e] w1's fl(s_row · unit) (expert e at et[e].w); svh1 / suh2 / suh1 / svh2 = its signs
  const float* f2;     // FITQ: [512][1536] w2's
  const int4* items;
  const int* info;
  const int* members;
  const int* ids;      // [P] the caller's expert ids (slot order)
  half* xh;            // [xr][1536] the up operand of a member range (xtok: [M][1536], a token's row)
  half* xd;            // [xr][3584] the down operand of a member range (a row's first n_e)
  YBuf y;              // [P][1536] the expert outputs by pair (fp32, or P4845 bf16)
  int pf = 0;          // P4685 moe_dec_l2pf: the FITQ decode GEMMs' L2 prefetch (gemm_dec)
  int xtok;            // a FITQ layer's A16 prompt chunk: xh by token (k_rot_t — the layer's one σ_in1: a token's
                       // members have the same operand row), read by k_fpf's up at the member's token
  // P4902 moe_comb_down (the dec kind's down: gemm_dec comb_tail): the combine's inputs and output, the (row, column
  // block) counters (null: the combine is k_comb's)
  const float* cw = nullptr;  // [M][10] the routing weights
  void* cout = nullptr;       // [M][cld] the partial (bf16, or fp32 when cf32)
  int cld = 0, cf32 = 0;
  int* cctr = nullptr;        // [kMoeDecMax][kLat / 256], 0 between calls
};

// xh row m − m0 = the rotation of member m's row with its expert's suh1 (CTA = a member, warp = 3 of the 12 128-blocks)
__global__ void __launch_bounds__(128) k_rot(const bf16* __restrict__ z, int ldz, const ExpArgs a, int m0, int m1) {
  pdl_wait();
  pdl_trigger();
  const int m = m0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (m >= m1 || m >= a.info[2]) return;
  const int p = a.members[m], t = p / kTK, e = a.ids[p];
  const bf16* zr = z + size_t(t) * ldz;
  const half* su = a.suh1 + size_t(e) * kLat;
  half* o = a.xh + size_t(m - m0) * kLat;
  for (int b = warp; b < kLat / 128; b += 4)
    *reinterpret_cast<uint2*>(o + b * 128 + 4 * lane) = rot4(zr + b * 128, su + b * 128, lane);
}

// xh row t = the rotation of token t's row with suh1's row 0 (a FITQ layer: every expert's row is the layer's one
// σ_in1 — the same values as k_rot's rows of t's members; CTA = a token, warp = 3 of the 12 128-blocks)
__global__ void __launch_bounds__(128) k_rot_t(const bf16* __restrict__ z, int ldz, const ExpArgs a, int M) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (t >= M) return;
  const bf16* zr = z + size_t(t) * ldz;
  half* o = a.xh + size_t(t) * kLat;
  for (int b = warp; b < kLat / 128; b += 4)
    *reinterpret_cast<uint2*>(o + b * 128 + 4 * lane) = rot4(zr + b * 128, a.suh1 + b * 128, lane);
}

// ---- decode kernels (16-row items, A fragments straight from L2) ---------------------------------------------------
struct DecSm {
  int rm[16], rp[16];
  size_t ra[16];
  float ey[16][kEyS];
  int crow[16], cn;  // (P4902: the rows this CTA combines)
};
// the chain of one warp over NG groups (DSV4.1 chain_dec; D a batch: weights and operands of the next batch in flight
// under this one): acc[tile n][n8 half h] += A (rows g, g + 8 at x0 / x1, k = (group · KT + kk) · 16) × the group's tile.
// NGc > 0: NG is that constant (the up: k = 1536; the down of a widest expert: k = 3584); NGc = 0: NG = ng (the down:
// k = n_e — a multiple of 128, so of D)
// groups a dec chain batch holds (in flight): EXL3 8 k tiles (8 / KT); FITQ 2 groups (4 k tiles) — its decode's registers
// leave room for two CTAs an SM only so (k_gemm_dec_fq); the chain's order is the same (same bits)
template <int K2>
constexpr int dec_batch() {
  return moe_k2_fitq(K2) ? 2 : 8 / G<K2>::KT;
}
// P4685 moe_dec_l2pf: thread 0 (warp 0: its wg is the CTA's k row) requests group row kg0 + D + kMoePfa of the CTA's
// pairs (pfb bytes; 0: none) into L2 each step — the FITQ chain holds 2 groups a warp in registers, too few requests in
// flight for the DRAM's latency; the same loads and values
constexpr int kMoePfa = 8;
__device__ __forceinline__ void moe_l2pf(const uint32_t* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
template <int K2, int NGc>
__device__ __forceinline__ void chain_dec(int ng, const uint32_t* wg, size_t kStride, const half* x0, const half* x1,
                                          bool v0, bool v1, int lane, float (&acc)[2][2][4], GW<K2> (&wn)[dec_batch<K2>()],
                                          uint32_t pfb = 0) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, D = dec_batch<K2>();
  static_assert(NGc % D == 0, "groups");
  const typename LaneOf<K2>::T ln = LaneOf<K2>::make(lane);
  const int NG = NGc ? NGc : ng;
  uint32_t an[D][KT][4];
  auto loadx = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = ((kg0 + d) * KT + kk) * 16;
        an[d][kk][0] = v0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = v1 ? ld32(x1 + k) : 0u;
        an[d][kk][2] = v0 ? ld32(x0 + k + 8) : 0u;
        an[d][kk][3] = v1 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    GW<K2> wc[D];
    uint32_t ac[D][KT][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[d][kk][q] = an[d][kk][q];
    }
    if (kg0 + D < NG) {
#pragma unroll
      for (int d = 0; d < D; ++d) wn[d] = GG::load(wg + size_t(kg0 + D + d) * kStride, lane);
      loadx(kg0 + D);
    }
    if (pfb && threadIdx.x == 0)
#pragma unroll
      for (int d = 0; d < D; ++d)
        if (kg0 + D + kMoePfa + d < NG) moe_l2pf(wg + size_t(kg0 + D + kMoePfa + d) * kStride, pfb);
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          GG::dec(wc[d], kk, n, ln, b0, b1);
          mma(acc[n][0], ac[d][kk], b0);
          mma(acc[n][1], ac[d][kk], b1);
        }
  }
}
// UP: CTA = (item, 256-column block nb of the expert's ne columns), k = 1536 over xh; else the down: (item, 256 of
// 1536), k = ne over xd. Warp w = the Grp pair np = 8 nb + w (column tiles 16 nb + 2 w, + 1); a pair past ne (the half
// CTA of an odd number of 128-blocks: warps 4 … 7) loads and multiplies nothing. mr: the member range the operand rows
// hold. ne / vo: the expert's hidden on this rank and its svh1 / suh2 offset. NF = kNi: the expert is the widest (ne =
// kNi, the fixed-width kernel's constants — its code); NF = 0: ne at run time.
// P4902 moe_comb_down: the combine in the down's CTAs (no k_comb launch). After a CTA's rows of column block nb are in
// y (each thread's stores fenced, then the CTA's barrier), a counter a (row, block) counts the row's slots done; the CTA
// whose count completes a row (its valid slots: k_comb's) fences again and combines that row's 256 columns of the block
// — k_comb's chain (the fma over the slots in slot order from 0, ids outside [0, 512) skipped, one store), y read past
// L1 — and sets the counter back to 0 for the next call. A row with no valid slot is never written (the route gives
// every row 10). The same values in the same order: k_comb's bits.
__device__ __forceinline__ void comb_tail(const ExpArgs& a, DecSm& sm, int nb) {
  constexpr int NB = kLat / 256;
  __threadfence();
  if (threadIdx.x == 0) sm.cn = 0;
  __syncthreads();
  if (threadIdx.x < 16 && sm.rm[threadIdx.x] >= 0) {
    const int t = sm.rp[threadIdx.x] / kTK;
    int need = 0;
#pragma unroll
    for (int k = 0; k < kTK; ++k) {
      const int e = a.ids[size_t(t) * kTK + k];
      need += e >= 0 && e < kNE;
    }
    if (atomicAdd(a.cctr + t * NB + nb, 1) == need - 1) sm.crow[atomicAdd(&sm.cn, 1)] = t;
  }
  __syncthreads();
  const int n = sm.cn;
  if (n == 0) return;
  __threadfence();
  for (int j = int(threadIdx.x) >> 6; j < n; j += 4) {
    const int t = sm.crow[j], c = nb * 256 + 4 * (threadIdx.x & 63);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTK; ++k) {
      const int e = a.ids[size_t(t) * kTK + k];
      if (e < 0 || e >= kNE) continue;
      const float wk = a.cw[size_t(t) * kTK + k];
      const float4 d = ld4cg(a.y + (size_t(t) * kTK + k) * kLat + c);
      const bool m0 = a.y.bf;  // (P4845: slot 0 multiplied)
      acc[0] = comb_step(m0, k, wk, d.x, acc[0]), acc[1] = comb_step(m0, k, wk, d.y, acc[1]);
      acc[2] = comb_step(m0, k, wk, d.z, acc[2]), acc[3] = comb_step(m0, k, wk, d.w, acc[3]);
    }
    if (a.cf32) st4(static_cast<float*>(a.cout) + size_t(t) * a.cld + c, acc);
    else st4(static_cast<bf16*>(a.cout) + size_t(t) * a.cld + c, acc);
  }
  if ((int)threadIdx.x < n) a.cctr[sm.crow[threadIdx.x] * NB + nb] = 0;
}
template <int K2, bool UP, int NF>
__device__ __forceinline__ void gemm_dec(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wm, int ne_,
                                         uint32_t vo, DecSm& sm) {
  using GG = G<K2>;
  constexpr int XS = UP ? kLat : kNi;  // the operand's row stride (xh / xd)
  const int ne = NF ? NF : ne_;
  const int ND = UP ? ne : kLat, NP = ND / 32;
  const size_t kStride = size_t(NP) * GG::kGW;
  const int nb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool live = !UP || NF || nb * 8 + warp < NP;  // (the down's 6 column blocks and a widest expert: every warp)
  const uint32_t* wg = wm + size_t(nb * 8 + warp) * GG::kGW;
  GW<K2> wn[dec_batch<K2>()];
  if (live) {
#pragma unroll
    for (int d = 0; d < dec_batch<K2>(); ++d) wn[d] = GG::load(wg + size_t(d) * kStride, lane);
  }
  // P4685: the CTA's live pairs' bytes of a group row (warp 0's wg is the row's start); the first rows before the wait
  uint32_t pfb = 0;
  if constexpr (moe_k2_fitq(K2))
    if (a.pf) pfb = uint32_t(min(8, NP - nb * 8)) * GG::kGW * 4;
  if (pfb && threadIdx.x == 0) {
    const int NGt = (UP ? kLat : ne) / 16 / GG::KT;
    for (int i = dec_batch<K2>(); i < min(NGt, dec_batch<K2>() + kMoePfa); ++i) moe_l2pf(wg + size_t(i) * kStride, pfb);
  }
  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t(m - mr.x) * XS : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const half* x = UP ? a.xh : a.xd;
  float acc[2][2][4] = {};
  constexpr int NGc = (UP ? kLat : NF) / 16 / GG::KT;  // (0: the down's count at run time)
  if (live)
    chain_dec<K2, NGc>(ne / 16 / GG::KT, wg, kStride, x + sm.ra[g] + 2 * t, x + sm.ra[g + 8] + 2 * t, sm.rm[g] >= 0,
                       sm.rm[g + 8] >= 0, lane, acc, wn, pfb);
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (2 * warp + n) * 16 + h * 8 + 2 * t;
      sm.ey[g][c] = acc[n][h][0], sm.ey[g][c + 1] = acc[n][h][1];
      sm.ey[g + 8][c] = acc[n][h][2], sm.ey[g + 8][c + 1] = acc[n][h][3];
    }
  __syncthreads();
  for (int r = warp; r < 16; r += 8) {
    const int m = sm.rm[r];
    if (m < 0) continue;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = sm.ey[r][bb * 128 + 4 * lane + q];
      const int col = nb * 256 + bb * 128;
      if constexpr (UP) {
        if (!NF && col >= ne) break;  // (the half CTA's second block)
        if constexpr (moe_k2_fitq(K2))
          up_finish_fq(v, lane, a.f1 + vo + col, a.svh1 + vo + col, a.suh2 + vo + col, a.xd + size_t(m - mr.x) * kNi + col);
        else
          up_finish(v, lane, a.svh1 + vo + col, a.suh2 + vo + col, a.xd + size_t(m - mr.x) * kNi + col);
      } else {
        if constexpr (moe_k2_fitq(K2))
          dn_finish_fq(v, lane, a.f2 + size_t(it.x) * kLat + col, a.svh2 + size_t(it.x) * kLat + col,
                       a.y + size_t(sm.rp[r]) * kLat + col);
        else
          dn_finish(v, lane, a.svh2 + size_t(it.x) * kLat + col, a.y + size_t(sm.rp[r]) * kLat + col);
      }
    }
  }
  if constexpr (!UP)
    if (a.cctr) comb_tail(a, sm, nb);  // (P4902)
}
// the item is the plan's (finished before the previous launch passed its wait): it and the weights before the wait.
// The up's grid holds the layer's widest expert: a CTA past its expert's columns returns at once.
template <bool UP>
__global__ void __launch_bounds__(256) k_gemm_dec(const ExpArgs a, const int2 mr) {
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x);
  if (UP && (int)blockIdx.y * 256 >= ne) return;
  const uint32_t* w = UP ? a.w1 + x.x : a.w2 + x.y;
  with_k2(ent_k2(x, UP), [&](auto k) {
    constexpr int K2 = decltype(k)::value;
    if (ne == kNi)
      gemm_dec<K2, UP, kNi>(a, mr, it, w, ne, x.w, sm);
    else
      gemm_dec<K2, UP, 0>(a, mr, it, w, ne, x.w, sm);
  });
}


// ---- FITQ A8 experts (moe_fitq_a8: server.fitq_act "a8", a FITQ layer; moe.h, kernels/fitq/fitq_dense.h A8) — 16-row items in both kinds -------
// The A16 path's xh / xd (the same rotations, fp16), then per (member row, 128-block) int8 (fmt_fitq.cuh quant8: amax =
// max(max |x|, 1e-8), a = rne(x · fl(127 / amax)), s = fl(amax / 127)) and the row's S (b12x: 32 chains over blocks j,
// j + 32, … then the xor butterfly) into q8 rows; the GEMM: per 128-block 4 mma.m16n8k32 s8 × s8 from 0 (exact), T =
// fma(fl(acc), s, T) from +0 over a K1024 split's blocks, v = ((+0 + T0) + T1) + …, v = fma(−21, S, v), then the A16
// FITQ epilogues (z = v · f, H128, signs, act). A row's bits depend only on the row (any kind, item, range).
constexpr int kQ8Row = 3712, kQ8S = 3584, kQ8SS = 3696;  // q8 row: bytes [k ≤ 3584], s [k/128] fp32, S fp32
template <bool UP>
__global__ void __launch_bounds__(128) k_q8(const ExpArgs a, int m0, int m1, uint8_t* q8) {
  pdl_wait();
  pdl_trigger();
  __shared__ float ch[32];
  const int m = m0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (m >= m1 || m >= a.info[2]) return;
  const int n = UP ? kLat : ent_n(a.et[a.ids[a.members[m]]]);
  const half* x = UP ? a.xh + size_t(m - m0) * kLat : a.xd + size_t(m - m0) * kNi;
  uint8_t* row = q8 + size_t(m - m0) * kQ8Row;
  float chain = 0.f;
  for (int kb = warp; kb < n / 128; kb += 4) {
    float v[4], sc;
    int sa;
    load4(x + kb * 128 + 4 * lane, v);
    *reinterpret_cast<uint32_t*>(row + kb * 128 + 4 * lane) = fitq::quant8(v, sc, sa);
    if (lane == 0) reinterpret_cast<float*>(row + kQ8S)[kb] = sc;
    if (lane == (kb & 31)) chain = __fmaf_rn(sc, float(sa), chain);
  }
  if ((lane & 3) == warp) ch[lane] = chain;
  __syncthreads();
  if (warp == 0) {
    float v = ch[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    if (lane == 0) *reinterpret_cast<float*>(row + kQ8SS) = v;
  }
}
__device__ __forceinline__ uint32_t ld8(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
// CTA = (item, 256 columns) as k_gemm_dec; warp w = the pair 8 nb + w (column tiles 2 w, 2 w + 1 of the block)
template <bool UP>
__global__ void __launch_bounds__(256) k_a8(const ExpArgs a, const int2 mr, const uint8_t* q8) {
  constexpr int K2 = kMoeFq3p5;
  using GG = G<K2>;
  using FT = fitq::FTile<K2>;
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x), nb = blockIdx.y;
  if (UP && nb * 256 >= ne) return;
  const uint32_t* wm = UP ? a.w1 + x.x : a.w2 + x.y;
  const int ND = UP ? ne : kLat, NP = ND / 32, nkb = (UP ? kLat : ne) / 128;
  const size_t kStride = size_t(NP) * GG::kGW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool live = nb * 8 + warp < NP;
  const uint32_t* wg = wm + size_t(nb * 8 + warp) * GG::kGW;
  uint4 wn = live ? GG::load(wg, lane) : make_uint4(0u, 0u, 0u, 0u);
  if (threadIdx.x < 16) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t(m - mr.x) * kQ8Row : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const bool v0 = sm.rm[g] >= 0, v1 = sm.rm[g + 8] >= 0;
  const uint8_t *r0 = q8 + sm.ra[g], *r1 = q8 + sm.ra[g + 8];
  const fitq::FLane<K2> L(lane);
  float tot[2][2][4] = {}, T[2][2][4] = {};
  if (live) {
    for (int kb = 0; kb < nkb; ++kb) {
      int acc[2][2][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kg = kb * 4 + ks;
        const uint4 w = wn;
        if (kg + 1 < nkb * 4) wn = GG::load(wg + size_t(kg + 1) * kStride, lane);
        const int ko = kb * 128 + ks * 32 + 4 * t;
        const uint32_t af[4] = {v0 ? ld8(r0 + ko) : 0u, v1 ? ld8(r1 + ko) : 0u, v0 ? ld8(r0 + ko + 16) : 0u,
                                v1 ? ld8(r1 + ko + 16) : 0u};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {  // tile (kk, mt) = component 2 kk + mt of the group
          const uint32_t w0[1] = {mt == 0 ? w.x : w.y}, w1[1] = {mt == 0 ? w.z : w.w};
          uint32_t c00, c01, c10, c11;
          FT::frag8(w0, L, c00, c01);
          FT::frag8(w1, L, c10, c11);
          const uint32_t b0[2] = {c00, c10}, b1[2] = {c01, c11};
          if (ks == 0) exl3::mma8_0(acc[mt][0], af, b0), exl3::mma8_0(acc[mt][1], af, b1);
          else exl3::mma8(acc[mt][0], af, b0), exl3::mma8(acc[mt][1], af, b1);
        }
      }
      const float sg = v0 ? reinterpret_cast<const float*>(r0 + kQ8S)[kb] : 0.f;
      const float sg8 = v1 ? reinterpret_cast<const float*>(r1 + kQ8S)[kb] : 0.f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          T[mt][h][0] = __fmaf_rn(float(acc[mt][h][0]), sg, T[mt][h][0]);
          T[mt][h][1] = __fmaf_rn(float(acc[mt][h][1]), sg, T[mt][h][1]);
          T[mt][h][2] = __fmaf_rn(float(acc[mt][h][2]), sg8, T[mt][h][2]);
          T[mt][h][3] = __fmaf_rn(float(acc[mt][h][3]), sg8, T[mt][h][3]);
        }
      if ((kb & 7) == 7 || kb + 1 == nkb) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) tot[mt][h][j] = __fadd_rn(tot[mt][h][j], T[mt][h][j]), T[mt][h][j] = 0.f;
      }
    }
  }
  const float S0 = v0 ? *reinterpret_cast<const float*>(r0 + kQ8SS) : 0.f;
  const float S1 = v1 ? *reinterpret_cast<const float*>(r1 + kQ8SS) : 0.f;
  constexpr float c8 = fitq::c8<K2>();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (2 * warp + mt) * 16 + h * 8 + 2 * t;
      sm.ey[g][c] = __fmaf_rn(-c8, S0, tot[mt][h][0]), sm.ey[g][c + 1] = __fmaf_rn(-c8, S0, tot[mt][h][1]);
      sm.ey[g + 8][c] = __fmaf_rn(-c8, S1, tot[mt][h][2]), sm.ey[g + 8][c + 1] = __fmaf_rn(-c8, S1, tot[mt][h][3]);
    }
  __syncthreads();
  const uint32_t vo = x.w;
  for (int r = warp; r < 16; r += 8) {
    const int m = sm.rm[r];
    if (m < 0) continue;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = sm.ey[r][bb * 128 + 4 * lane + q];
      const int col = nb * 256 + bb * 128;
      if constexpr (UP) {
        if (col >= ne) break;
        up_finish_fq(v, lane, a.f1 + vo + col, a.svh1 + vo + col, a.suh2 + vo + col, a.xd + size_t(m - mr.x) * kNi + col);
      } else {
        dn_finish_fq(v, lane, a.f2 + size_t(it.x) * kLat + col, a.svh2 + size_t(it.x) * kLat + col,
                     a.y + size_t(sm.rp[r]) * kLat + col);
      }
    }
  }
}

// FITQ layers (every expert kMoeFq3p5): k_gemm_dec's body for that width alone, bounded for 2 CTAs an SM (the
// all-width kernel's registers are the widest width's: 1 CTA an SM) — the same chains, same bits
template <bool UP>
__global__ void __launch_bounds__(256, 2) k_gemm_dec_fq(const ExpArgs a, const int2 mr) {
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x);
  if (UP && (int)blockIdx.y * 256 >= ne) return;
  const uint32_t* w = UP ? a.w1 + x.x : a.w2 + x.y;
  if (ne == kNi) gemm_dec<kMoeFq3p5, UP, kNi>(a, mr, it, w, ne, x.w, sm);
  else gemm_dec<kMoeFq3p5, UP, 0>(a, mr, it, w, ne, x.w, sm);
}

// ---- prefill kernels (64-row items, A staged in shared memory by cp.async in 64-k chunks, double-buffered) ---------
struct PfSm {
  int rm[64], rp[64];
  size_t ra[64];
};
constexpr int kSmemPf = 32 * kEyS * 4;  // ey [32][260] fp32 = 33,280 B ≥ A [2 buf][64][72] fp16 = 18,432 B
static_assert(kSmemPf >= 2 * 64 * kAS * 2 && kSmemPf <= kSmemDefault, "smem");
// the chain of one warp over NC 64-k chunks of the staged rows (DSV4.1 chain_pf): acc[m16][tile n][half h]; the staging
// is the caller's (stage(c, buf) issues chunk c's cp.async into buffer buf). NCc > 0: NC is that constant (the up:
// k = 1536; the down of a widest expert: 3584); NCc = 0: NC = nc (the down: k = n_e, a multiple of 128). GUARD (the up's half CTA only): a warp that is not
// live stages and waits with the CTA but loads and multiplies nothing (its acc stays 0); GUARD false = the chain as is
template <int K2, int NCc, bool GUARD, class Stage>
__device__ __forceinline__ void chain_pf(int nc, bool live, const uint32_t* wg, size_t kStride, const half* As, int abuf,
                                         int nm, int lane, Stage&& stage, float (&acc)[4][2][2][4],
                                         GW<K2> (&wn)[4 / G<K2>::KT]) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, GPC = 4 / KT;  // groups a 64-k chunk
  const int NC = NCc ? NCc : nc;
  const typename LaneOf<K2>::T ln = LaneOf<K2>::make(lane);
  stage(0, 0);
  for (int c = 0; c < NC; ++c) {
    if (c + 1 < NC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    if (!GUARD || live) {
      GW<K2> wc[GPC];
#pragma unroll
      for (int q = 0; q < GPC; ++q) wc[q] = wn[q];
      if (c + 1 < NC)
#pragma unroll
        for (int q = 0; q < GPC; ++q) wn[q] = GG::load(wg + size_t((c + 1) * GPC + q) * kStride, lane);
      const half* A = As + size_t(c & 1) * abuf;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t bq[2][2][2];
#pragma unroll
        for (int n = 0; n < 2; ++n) GG::dec(wc[i / KT], i % KT, n, ln, bq[n][0], bq[n][1]);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          if (m >= nm) break;
          uint32_t af[4];
          ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
          for (int n = 0; n < 2; ++n) {
            mma(acc[m][n][0], af, bq[n][0]);
            mma(acc[m][n][1], af, bq[n][1]);
          }
        }
      }
    }
    __syncthreads();
  }
}
// CTA = (256-column block nb, item); members outside [mr.x, mr.y) are not computed (the range's rows: m − mr.x).
// HALF (the up only): the expert's last CTA holds one 128-block (ne an odd number of them) — warps 0 … 3 live. NF as
// gemm_dec's.
template <int K2, bool UP, bool HALF, int NF>
__device__ __forceinline__ void gemm_pf(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wm, int ne_,
                                        uint32_t vo, unsigned char* smem, PfSm& sm) {
  using GG = G<K2>;
  static_assert((UP || !HALF) && !(HALF && NF), "the down's 1536 columns and a widest expert's are whole CTAs");
  constexpr int XS = UP ? kLat : kNi;  // the operand's row stride (xh / xd)
  const int ne = NF ? NF : ne_;
  const int ND = UP ? ne : kLat, NP = ND / 32;
  const size_t kStride = size_t(NP) * GG::kGW;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const bool live = !HALF || warp < 4;
  const uint32_t* wg = wm + size_t(nb * 8 + warp) * GG::kGW;
  GW<K2> wn[4 / GG::KT];
  if (live) {
#pragma unroll
    for (int q = 0; q < 4 / GG::KT; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  }
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m >= 0 ? size_t(m - mr.x) * XS : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  const half* x = UP ? a.xh : a.xd;
  auto stage = [&](int c, int buf) {  // 64 rows × 128 B: 2 × 16 B a thread
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 3, seg = s & 7;
      cp16(As + (buf * 64 + r) * kAS + seg * 8, x + sm.ra[r] + c * 64 + seg * 8, sm.rm[r] >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};
  chain_pf<K2, (UP ? kLat : NF) / 64, HALF>(ne / 64, live, wg, kStride, As, 64 * kAS, nm, lane, stage, acc, wn);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m4 = 2 * hf + mm;
          ey[r * kEyS + c] = acc[m4][n][h][0], ey[r * kEyS + c + 1] = acc[m4][n][h][1];
          ey[(r + 8) * kEyS + c] = acc[m4][n][h][2], ey[(r + 8) * kEyS + c + 1] = acc[m4][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r, m = sm.rm[row];
      if (m < 0) continue;
#pragma unroll
      for (int bb = 0; bb < 2; ++bb) {
        float v[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) v[z] = ey[r * kEyS + bb * 128 + 4 * lane + z];
        const int col = nb * 256 + bb * 128;
        if constexpr (UP) {
          if (HALF && bb) break;
          if constexpr (moe_k2_fitq(K2))
            up_finish_fq(v, lane, a.f1 + vo + col, a.svh1 + vo + col, a.suh2 + vo + col,
                         a.xd + size_t(m - mr.x) * kNi + col);
          else
            up_finish(v, lane, a.svh1 + vo + col, a.suh2 + vo + col, a.xd + size_t(m - mr.x) * kNi + col);
        } else {
          if constexpr (moe_k2_fitq(K2))
            dn_finish_fq(v, lane, a.f2 + size_t(it.x) * kLat + col, a.svh2 + size_t(it.x) * kLat + col,
                         a.y + size_t(sm.rp[row]) * kLat + col);
          else
            dn_finish(v, lane, a.svh2 + size_t(it.x) * kLat + col, a.y + size_t(sm.rp[row]) * kLat + col);
        }
      }
    }
  }
}
template <bool UP>
__global__ void __launch_bounds__(256, 2) k_gemm_pf(const ExpArgs a, const int2 mr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x), nb = blockIdx.x;
  if (UP && nb * 256 >= ne) return;  // (the grid holds the layer's widest expert)
  const uint32_t* w = UP ? a.w1 + x.x : a.w2 + x.y;
  with_k2(ent_k2(x, UP), [&](auto k) {
    constexpr int K2 = decltype(k)::value;
    if (ne == kNi)
      gemm_pf<K2, UP, false, kNi>(a, mr, it, w, ne, x.w, smem, sm);
    else if (UP && ne - nb * 256 == 128)
      gemm_pf<K2, UP, UP, 0>(a, mr, it, w, ne, x.w, smem, sm);  // (UP: the half CTA; the down never takes this branch)
    else
      gemm_pf<K2, UP, false, 0>(a, mr, it, w, ne, x.w, smem, sm);
  });
}

// ---- P2985 moe_pf_win: each range's item window ---------------------------------------------------------------------
// rw[j] (j < n) = the item holding range j's first member s0_j = ⌊P j / n⌋ (info[0] when no placed member is ≥ s0_j),
// rw[n] = info[0]. Range j's items: [rw[j], rw[j + 1]] (the last one may begin at s0_{j+1}: the range test skips it). One
// CTA, a plain launch after the plan (the GEMMs read rw before their wait: ≥ 2 launches back, as the plan).
__global__ void __launch_bounds__(1024) k_rwin(const int4* __restrict__ items, const int* __restrict__ info, int P,
                                               int n, int* __restrict__ rw) {
  const int ni = info[0];
  for (int j = threadIdx.x; j <= n; j += blockDim.x) rw[j] = ni;
  __syncthreads();
  for (int i = threadIdx.x; i < ni; i += blockDim.x) {
    const int4 it = items[i];
    for (int j = 0; j < n; ++j) {
      const int s0 = int(long(P) * j / n);
      if (it.y <= s0 && s0 < it.y + it.z) rw[j] = i;
    }
  }
}
// k_gemm_pf over range j's item window: CTA row y = item rw[j] + y (the grid's rows ≥ any window: ≤ ⌈range / 64⌉ items
// begin inside the range at 64-member steps of an expert, one more a used expert, + the two ends), the item as
// k_gemm_pf's (the same body, the same early returns before the wait)
template <bool UP>
__global__ void __launch_bounds__(256, 2) k_gemm_pfw(const ExpArgs a, const int2 mr, const int* __restrict__ rw, int j) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  const int i = rw[j] + (int)blockIdx.y;
  if (i > rw[j + 1] || i >= a.info[0]) return;
  const int4 it = a.items[i];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x), nb = blockIdx.x;
  if (UP && nb * 256 >= ne) return;
  const uint32_t* w = UP ? a.w1 + x.x : a.w2 + x.y;
  with_k2(ent_k2(x, UP), [&](auto k) {
    constexpr int K2 = decltype(k)::value;
    if (ne == kNi)
      gemm_pf<K2, UP, false, kNi>(a, mr, it, w, ne, x.w, smem, sm);
    else if (UP && ne - nb * 256 == 128)
      gemm_pf<K2, UP, UP, 0>(a, mr, it, w, ne, x.w, smem, sm);
    else
      gemm_pf<K2, UP, false, 0>(a, mr, it, w, ne, x.w, smem, sm);
  });
}

// ---- P2987 moe_pf_swap: the prompt kind's down with the decoded tile as the MMA's A (Ergo kernels/moe/p2950_pf.cuh,
// P2950 moe_pf_swap — its verified down form at Flash's shapes) ------------------------------------------------------
// Ergo's measurement and reasons (its header): the prefill expert kernels are issue-bound on GB10 — every non-MMA
// instruction (the EXL3 decode once per 64-row item, staging) takes tensor issue slots. Here, as there:
//   - every (member row, 16-column tile) chain is gemm_pf's: acc from 0, k tiles ascending, one mma.m16n8k16 a k tile —
//     with A = W'^T (16 columns × 16 k: the decoded tile's two B fragments {b0[0], b1[0], b0[1], b1[1]} are its A
//     fragment) and B = 8 member rows (k16 × n8): D = the transposed tile of the same sums (the tensor core's sum of a k
//     tile does not depend on which operand a value sits in: Ergo's probe, 0 of 4096 × 256 × 32-tile chains differ);
//     rows in 8-row groups (gemm_pf: 16)
//   - CTA = (64-row item, 256 of the 1536 columns), 8 warps, warp w = the Grp pair 8 nb + w (32 columns, gemm_pf's
//     words); the up's xd rows staged in 128-k chunks (n_e / 128 of them) through 3 stages, 16-B pieces XOR-swizzled by
//     row, 2 CTAs an SM; weights one chunk ahead in registers, loaded with an L2 evict_normal policy (Ergo: the down 5.32
//     → 4.90 ms against plain loads); the operand by plain cp.async (no cache hint: the fused LDGSTS form, gb10-bounds)
//   - the epilogue: gemm_pf's dn_finish per member row and 128-block on the same fp32 sums: same bits. Rows outside
//     [mr.x, mr.y) staged as zeros, not stored.
// Not kept (measured, dev2.md; same bits): the up in this form (Flash layer 60, K 2.5: +1.1 ms; layer 14, K 3 … 5:
// −0.3), Ergo's up rotation on its staged rows instead of k_rot (Flash: ~6 up CTAs an item each rotating the same rows:
// +2.3 / +2.9 ms), 16-warp CTAs (512 columns, 4 stages, 1 an SM: the down +0.9 / +1.2 ms).
constexpr int kPfsST = 3;                         // operand stages
constexpr int kPfsSmem = kPfsST * 64 * 256;       // [ST][64 rows][256 B], swizzled (49,152 B: the opt-in, moe_scratch)
constexpr int kPfsES = 256 + 4, kPfsRP = 32;      // epilogue row stride (fp32), rows a pass
static_assert(kPfsRP * kPfsES * 4 <= kPfsSmem, "epilogue rows");
// halves offset of (row, k) in a stage: 16-B piece k / 8 XOR (row & 7)
__device__ __forceinline__ int pfs_at(int row, int k) { return row * 128 + (((k >> 3) ^ (row & 7)) << 3) + (k & 7); }
__device__ __forceinline__ uint64_t pfs_pol() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 pfs_ldw4(const uint32_t* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t pfs_ldw(const uint32_t* p, uint64_t pol) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
  return v;
}
// Grp<K2>::load's words (the same addresses) through the policy loads
template <int K2>
__device__ __forceinline__ GW<K2> pfs_load(const uint32_t* g, int lane, uint64_t pol) {
  if constexpr (K2 == 10) {
    exl3::GrpW10 v;
    v.m = pfs_ldw4(g + 4 * lane, pol);
    v.t = pfs_ldw(g + 128 + lane, pol);
    return v;
  } else {
    return pfs_ldw4(g + 4 * G<K2>::hold(lane), pol);
  }
}
struct PfsSm {
  int rm[64], rp[64], ra[64];  // member, pair, xd row offset ((m − mr.x)·kNi)
};
template <int K2>
__device__ __forceinline__ void pfs_down(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wm, int ne,
                                         unsigned char* smem, PfsSm& sm) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, GPC = 8 / KT, ST = kPfsST, NT = 256, ES = kPfsES, RP = kPfsRP;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const typename LaneOf<K2>::T ln = LaneOf<K2>::make(lane);
  const int kC = ne / 128;
  const uint64_t pol = pfs_pol();
  const uint32_t* wg = wm + size_t(nb * 8 + warp) * GG::kGW;
  constexpr size_t kStride = size_t(kLat / 32) * GG::kGW;
  GW<K2> wn[GPC];
#pragma unroll
  for (int q = 0; q < GPC; ++q) wn[q] = pfs_load<K2>(wg + size_t(q) * kStride, lane, pol);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m < 0 ? 0 : (m - mr.x) * kNi;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int ng = (it.z + 7) >> 3, nr = 8 * ng;  // 8-row groups, staged rows
  auto stage = [&](int c, int buf) {  // nr rows × 16 pieces of 16 B (rows outside: zeros)
    half* S = As + buf * 64 * 128;
#pragma unroll
    for (int q = 0; q < 64 * 16 / NT; ++q) {
      const int s = q * NT + threadIdx.x, r = s >> 4, seg = s & 15;
      if (r < nr) cp16(S + pfs_at(r, seg * 8), a.xd + sm.ra[r] + c * 128 + seg * 8, sm.rm[r] >= 0);
    }
    cp_commit();
  };
  float acc[8][2][4] = {};  // [8-row group][column tile][4]
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kC) stage(s, s);
    else cp_commit();
  }
  for (int c = 0; c < kC; ++c) {
    cp_wait<ST - 2>();  // chunk c landed
    __syncthreads();    // visible to all; every warp done with chunk c − 1's buffer
    if (c + ST - 1 < kC) stage(c + ST - 1, (c + ST - 1) % ST);
    else cp_commit();
    const half* A = As + (c % ST) * 64 * 128;
#pragma unroll
    for (int q = 0; q < GPC; ++q) {
      const GW<K2> w = wn[q];
      if (c + 1 < kC) wn[q] = pfs_load<K2>(wg + size_t((c + 1) * GPC + q) * kStride, lane, pol);
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int i = q * KT + kk;
        uint32_t aw[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          GG::dec(w, kk, n, ln, b0, b1);
          aw[n][0] = b0[0], aw[n][1] = b1[0], aw[n][2] = b0[1], aw[n][3] = b1[1];
        }
#pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
          if (2 * gp >= ng) break;
          uint32_t bx[4];
          const int row = 16 * gp + (lane & 7) + ((lane >> 4) << 3);
          ldsm4(bx, A + pfs_at(row, i * 16 + ((lane >> 3) & 1) * 8));
          const uint32_t b0[2] = {bx[0], bx[1]}, b1[2] = {bx[2], bx[3]};
          mma(acc[2 * gp][0], aw[0], b0);
          mma(acc[2 * gp][1], aw[1], b0);
          if (2 * gp + 1 < ng) {
            mma(acc[2 * gp + 1][0], aw[0], b1);
            mma(acc[2 * gp + 1][1], aw[1], b1);
          }
        }
      }
    }
  }
  cp_wait<0>();
  // epilogue: passes of 32 rows through ey [32][260] fp32 (the stages' memory), then dn_finish per row and 128-block
#pragma unroll
  for (int hf = 0; hf < 64 / RP; ++hf) {
    if (hf * RP >= nr) break;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RP / 8; ++q)
#pragma unroll
      for (int n = 0; n < 2; ++n) {  // D[column][row]: column 16 n + g (+ 8), rows 2t, 2t + 1 of group hf·RP/8 + q
        const int col = warp * 32 + n * 16 + g, row = 8 * q + 2 * t;
        const float(&d)[4] = acc[hf * (RP / 8) + q][n];
        ey[row * ES + col] = d[0], ey[(row + 1) * ES + col] = d[1];
        ey[row * ES + col + 8] = d[2], ey[(row + 1) * ES + col + 8] = d[3];
      }
    __syncthreads();
    for (int j = warp; j < RP * 2; j += 8) {
      const int r = j >> 1, b = j & 1, row = hf * RP + r, col = nb * 256 + b * 128;
      if (row >= it.z || sm.rm[row] < 0) continue;
      float v[4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) v[jj] = ey[r * ES + b * 128 + 4 * lane + jj];
      if constexpr (moe_k2_fitq(K2))
        dn_finish_fq(v, lane, a.f2 + size_t(e) * kLat + col, a.svh2 + size_t(e) * kLat + col,
                     a.y + size_t(sm.rp[row]) * kLat + col);
      else
        dn_finish(v, lane, a.svh2 + size_t(e) * kLat + col, a.y + size_t(sm.rp[row]) * kLat + col);
    }
  }
}
// CTA (256-column block, item): WIN — P2985's window (row y = item rw[j] + y), else every item of the chunk
template <bool WIN>
__global__ void __launch_bounds__(256, 2) k_pfs(const ExpArgs a, const int2 mr, const int* __restrict__ rw, int j) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ PfsSm sm;
  const int i = WIN ? rw[j] + (int)blockIdx.y : (int)blockIdx.y;
  if ((WIN && i > rw[j + 1]) || i >= a.info[0]) return;
  const int4 it = a.items[i];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint4 x = a.et[it.x];
  with_k2(ent_k2(x, false), [&](auto k) { pfs_down<decltype(k)::value>(a, mr, it, a.w2 + x.y, ent_n(x), smem, sm); });
}

// ---- FITQ A16 prompt chunks in 128-member items (a FITQ layer's A16 experts; EXL3 widths and A8 keep 64) -----------
// The prompt plan in items of ≤ 128 members. CTA = (128 columns, item), 8 warps, warp w = column tile 8 nb + w over the
// item's rows (its pair's group loaded, its own tile decoded: once a 128-member item — gemm_pf / k_pfs decode a tile
// once a 64-member item; an expert's ~80 members of a 4096-row chunk were two items), the rows staged a 64-k chunk at a
// time (cp.async, two stages, 16-B pieces XOR-swizzled by row, ldmatrix), row tiles past the item's members skipped.
// Every (member row, column) chain is gemm_pf's — acc from +0, k tiles ascending, one mma.m16n8k16 a k tile with the
// same operands — and the epilogues are up_finish_fq / dn_finish_fq on the same fp32 sums: same bits as gemm_pf, k_pfs
// (Ergo's probe: operand placement does not change a k tile's sum) and the dec kernels. UP: k = 1536 over xh, columns
// = the expert's n_e (a multiple of 128: whole CTAs; CTAs past it return); else the down: k = n_e over xd, columns 1536.
// WIN: P2985's window (CTA row y = item rw[j] + y), else every item of the chunk. Measured (test_moe_fitq.py, 4096 rows):
// the A16 prompt 12.28 → 11.98 ms — the path sits near its bytes (the layer's expert words read once + xh / xd / y ≈
// 2.35 GB ≈ 9.9 ms at 237 GB/s), not the decode.
constexpr int kRowsF2 = 128;
constexpr int kF2Smem = 2 * kRowsF2 * 128;  // [2 stages][128 rows][64 k fp16] = 32 KB ≥ ey [32][132] fp32
struct F2Sm {
  int rm[kRowsF2], rp[kRowsF2], ra[kRowsF2];  // member (−1: none), pair, operand row offset ((m − mr.x) · row stride)
};
template <bool UP, bool WIN>
__global__ void __launch_bounds__(256, 2) k_fpf(const ExpArgs a, const int2 mr, const int* __restrict__ rw, int j) {
  constexpr int K2 = kMoeFq3p5, XS = UP ? kLat : kNi, ES = 132;
  using GG = G<K2>;
  __shared__ __align__(128) unsigned char smem[kF2Smem];
  __shared__ F2Sm sm;
  const int i = WIN ? rw[j] + (int)blockIdx.y : (int)blockIdx.y;
  if ((WIN && i > rw[j + 1]) || i >= a.info[0]) return;
  const int4 it = a.items[i];
  if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint4 x = a.et[it.x];
  const int ne = ent_n(x), nb = blockIdx.x;
  if (UP && nb * 128 >= ne) return;
  const uint32_t* wm = UP ? a.w1 + x.x : a.w2 + x.y;
  const int ND = UP ? ne : kLat, NC = (UP ? kLat : ne) / 64;  // columns, 64-k chunks
  const size_t kStride = size_t(ND / 32) * GG::kGW;          // words of a group row (KT = 2 k tiles, every pair)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ct = nb * 8 + warp, mt_ = ct & 1;  // the warp's column tile and its place in the pair
  const uint32_t* wg = wm + size_t(ct >> 1) * GG::kGW;
  uint4 wn0 = GG::load(wg, lane), wn1 = GG::load(wg + kStride, lane);  // the chunk's two groups, one chunk ahead
  if (threadIdx.x < kRowsF2) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if (m < mr.x || m >= mr.y) m = -1;
    sm.rm[threadIdx.x] = m, sm.rp[threadIdx.x] = m >= 0 ? a.members[m] : 0;
    sm.ra[threadIdx.x] = m < 0 ? 0 : UP && a.xtok ? (sm.rp[threadIdx.x] / kTK) * XS : (m - mr.x) * XS;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;  // row tiles holding members
  const half* xs = UP ? a.xh : a.xd;
  auto stage = [&](int c, int buf) {  // rows < 16 nm × 8 pieces of 16 B (rows without a member: zeros)
    unsigned char* S = smem + buf * kRowsF2 * 128;
#pragma unroll
    for (int q = 0; q < kRowsF2 * 8 / 256; ++q) {
      const int u = q * 256 + (int)threadIdx.x, r = u >> 3, seg = u & 7;
      if (r < 16 * nm) cp16(S + r * 128 + ((seg ^ (r & 7)) << 4), xs + sm.ra[r] + c * 64 + seg * 8, sm.rm[r] >= 0);
    }
    cp_commit();
  };
  const typename LaneOf<K2>::T ln = LaneOf<K2>::make(lane);
  float acc[8][2][4] = {};
  stage(0, 0);
  for (int c = 0; c < NC; ++c) {
    if (c + 1 < NC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const uint4 w0 = wn0, w1 = wn1;
    if (c + 1 < NC) wn0 = GG::load(wg + size_t(2 * c + 2) * kStride, lane), wn1 = GG::load(wg + size_t(2 * c + 3) * kStride, lane);
    const unsigned char* S = smem + (c & 1) * kRowsF2 * 128;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {  // k tile 4c + kq: group kq / 2, its k tile kq % 2
      uint32_t b0[2], b1[2];
      GG::dec(kq < 2 ? w0 : w1, kq & 1, mt_, ln, b0, b1);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m >= nm) break;
        const int r = m * 16 + (lane & 15), pc = 2 * kq + (lane >> 4);
        uint32_t af[4];
        ldsm4(af, reinterpret_cast<const half*>(S + r * 128 + ((pc ^ (r & 7)) << 4)));
        mma(acc[m][0], af, b0);
        mma(acc[m][1], af, b1);
      }
    }
    __syncthreads();
  }
  // epilogue: passes of 32 rows through ey [32][ES] fp32 (the stages' memory), then the finish per member row
  float* ey = reinterpret_cast<float*>(smem);
  const int col = nb * 128;
#pragma unroll
  for (int ps = 0; ps < 4; ++ps) {
    if (ps * 32 >= 16 * nm) break;
    if (ps) __syncthreads();
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float(&v)[4] = acc[2 * ps + q][h];
        const int r = q * 16 + g, cc = warp * 16 + h * 8 + 2 * t;
        *reinterpret_cast<float2*>(ey + r * ES + cc) = make_float2(v[0], v[1]);
        *reinterpret_cast<float2*>(ey + (r + 8) * ES + cc) = make_float2(v[2], v[3]);
      }
    __syncthreads();
    for (int rr = warp; rr < 32; rr += 8) {
      const int row = ps * 32 + rr, m = sm.rm[row];
      if (m < 0) continue;
      float v[4];
#pragma unroll
      for (int z = 0; z < 4; ++z) v[z] = ey[rr * ES + 4 * lane + z];
      if constexpr (UP)
        up_finish_fq(v, lane, a.f1 + x.w + col, a.svh1 + x.w + col, a.suh2 + x.w + col, a.xd + size_t(m - mr.x) * kNi + col);
      else
        dn_finish_fq(v, lane, a.f2 + size_t(it.x) * kLat + col, a.svh2 + size_t(it.x) * kLat + col,
                     a.y + size_t(sm.rp[row]) * kLat + col);
    }
  }
}

// ---- FITQ A8 prompt chunks (moe_fitq_a8 / moe_fitq_a8_prefill, a FITQ layer; fitqe 12-24) ---------------------------
// k_a8's arithmetic (per 128-block 4 mma.m16n8k32 s8 from 0, T = fma(fl(acc), s, T) over a K1024 split's blocks, the
// splits' total, v = fma(−c8, S, v), the A16 FITQ epilogues) with the operands made once and the GEMM warp-specialized:
//   k_rq8_t  the up operand by token (a FITQ layer's one σ_in1: every member of a token has the token's xh row, so its
//            int8 row too): k_rot_t's fp16 values, quant8 per 128-block, the chain sums and S in k_q8's order → token
//            rows in xh's memory [M][kT8Row] (int8 [1536] | s [12] fp32 | S fp32) — the bytes / s / S k_rot +
//            k_q8<true> give any member row of the token
//   k_fq8    a member range's up / down, persistent (a CTA an SM, tiles from the launch's counter: k_tiles' table of
//            (item, 128 columns), P2985's window of the range): gemm8w_k's form a tile (kernels/fitq/fitq_impl.cuh, the
//            dense A8 prefill GEMM — a producer warpgroup stages a ring of 3 blocks on mbarriers: the rows' 128-block
//            of the operand gathered by row, the column block's 4 pairs' groups of the block, the rows' block scales;
//            the 8 consumer warps decode their column tile's 8 tiles a block once for the item's rows, then the
//            row-tile pairs' chains, T / total in registers, setmaxnreg 2 · 224 + 56, no CTA barrier in the loop; the
//            loop a template on the item's row-tile pairs, pair 0 taking each k32 step's decode just before its MMAs);
//            the ring runs on across tiles (the next tile's blocks stage under this tile's end and epilogue). UP: rows
//            = the members' token rows; the epilogue: v = fma(−c8, S_token, v), up_finish_fq's fp16 values, then k_q8's
//            quant8 of the 128-block → the down's operand row in xd's memory [range rows][kD8Row] (int8 [n_e] | s [28]
//            fp32 | c [28] = fma(s, Σa, +0) fp32) — the bytes / s k_q8<false> makes from the A16 xd row. DOWN: rows =
//            the range's member rows of that; S = k_q8's butterfly over the row's c values (32 lanes, blocks past n_e
//            +0); v = fma(−c8, S, v), dn_finish_fq → y. Epilogues 8 lanes a row, 16 columns a lane (fwht16x8: H128's
//            butterflies in fwht128's order — the same values, ~half the shuffles).
//   Replaced k_fpf8 (rot by member, k_q8 over xh and over xd, one CTA of 8 warps an SM with a CTA barrier a block: 8K
//   chunk staged moe.experts 1,650 ms vs A16 1,268, fitqp base.log). Same bits as k_a8 (test_moe_fitq A8 2.: the dec
//   kind over every row of the chunk == the prompt chunk, bitwise). test_moe_fitq --pf-stages 8192 (rank 0, synthetic
//   uniform routing): A8 32.7 → 16.0 ms the call (up 15.3 → 6.8, down 13.2 → 6.7) vs A16 21.0 (results/runs/
//   2026-12-24-fitq/fitqe). Measured, not kept (same bits): the GEMM as one CTA a (item, column block) (k_fw8: 20.1 ms
//   — 1 CTA an SM, the empty CTAs of the windows' grids and every CTA's prologue / epilogue exposed); range j's down in
//   one persistent launch with range j + 1's up (halved ranges, the int8 rows in two halves of xd: 16.5 ms — both
//   kernels SM-busy); the epilogue 4 rows a warp at once on fwht128 (no gain). 12-28 (results/runs/2026-12-28-m5f-moe;
//   same bits each, test_moe_fitq --pf-stages 8192 --skew --ab, then the engine's pf_timeline 8192-row chunk @0):
//   the main loop over the item's row tiles instead of pairs (odd counts: no zero-scale tile), the epilogue's
//   constants by cp.async at the tile's start (shared memory), the epilogue in an interleaved layout (conflict-free
//   slab reads, signs from the sign bit, tree reductions, the down's S as a reduce-scatter: down epilogue −23 % of its
//   cycles, the up's −2 %), the producers' L2 prefetch of block kb + 3 — unit up / down within ±150 µs of 6.6 / 7.0 ms,
//   engine moe.experts 944 → 930–945 ms a chunk (P4799 / P4810 / P4811 / P4812, retired). The phase profile (above
//   fq8_loop): the up's epilogue 29 % of its time, its main loop ~1.5× the int8 MMA rate (the column-tile form's
//   limit) — a register-resident epilogue needs whole-row warps and a shared decoded B (the 99 KB of shared memory).
constexpr int kT8Row = 1600, kT8S = kLat, kT8SS = kLat + 4 * (kLat / 128);  // token row: bytes, s, S
constexpr int kD8Row = 2 * kNi, kD8S = kNi, kD8C = kNi + 4 * (kNi / 128);   // member row: bytes, s, c
static_assert(kT8SS + 4 <= kT8Row && kT8Row % 16 == 0 && kT8Row <= 2 * kLat, "token operand rows (xh's memory)");
static_assert(kD8C + 4 * (kNi / 128) <= kD8Row && kNi / 128 <= 32, "member operand rows (xd's memory), S over a warp");
__global__ void __launch_bounds__(128) k_rq8_t(const bf16* __restrict__ z, int ldz, const ExpArgs a, int M) {
  pdl_wait();
  pdl_trigger();
  __shared__ float ch[32];
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (t >= M) return;  // (CTA-uniform)
  const bf16* zr = z + size_t(t) * ldz;
  uint8_t* row = reinterpret_cast<uint8_t*>(a.xh) + size_t(t) * kT8Row;
  float chain = 0.f;
  for (int kb = warp; kb < kLat / 128; kb += 4) {
    const uint2 h = rot4(zr + kb * 128, a.suh1 + kb * 128, lane);
    const float2 p = __half22float2(*reinterpret_cast<const half2*>(&h.x));
    const float2 q = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    const float v[4] = {p.x, p.y, q.x, q.y};
    float sc;
    int sa;
    *reinterpret_cast<uint32_t*>(row + kb * 128 + 4 * lane) = fitq::quant8(v, sc, sa);
    if (lane == 0) reinterpret_cast<float*>(row + kT8S)[kb] = sc;
    if (lane == (kb & 31)) chain = __fmaf_rn(sc, float(sa), chain);
  }
  if ((lane & 3) == warp) ch[lane] = chain;
  __syncthreads();
  if (warp == 0) {
    float v = ch[lane];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    if (lane == 0) *reinterpret_cast<float*>(row + kT8SS) = v;
  }
}

// the prompt kind's tile table (one CTA, a plain launch after the plan): P2985's windows rw (rw non-null: k_rwin's
// values), the up's tiles — item i's column blocks 0 … n_e/128 − 1 at toff[i] … (tl[t] = i | nb << 16; toff[info[0]] =
// the total) — and the k_fq8 launches' tile counters zeroed
__global__ void __launch_bounds__(1024) k_tiles(const uint4* __restrict__ et, const int4* __restrict__ items,
                                                const int* __restrict__ info, int P, int n, int* __restrict__ rw,
                                                int* __restrict__ toff, int* __restrict__ tl, int* __restrict__ ctr,
                                                int nctr) {
  __shared__ int ws[32];
  const int ni = info[0], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int k = threadIdx.x; k < nctr; k += 1024) ctr[k] = 0;
  if (rw) {
    for (int k = threadIdx.x; k <= n; k += 1024) rw[k] = ni;
    __syncthreads();
    for (int i = threadIdx.x; i < ni; i += 1024) {
      const int4 it = items[i];
      for (int k = 0; k < n; ++k) {
        const int s0 = int(long(P) * k / n);
        if (it.y <= s0 && s0 < it.y + it.z) rw[k] = i;
      }
    }
  }
  int base = 0;
  for (int c0 = 0; c0 < ni; c0 += 1024) {
    const int i = c0 + int(threadIdx.x);
    const int cnt = i < ni ? ent_n(et[items[i].x]) / 128 : 0;
    int v = cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, d);
      if (lane >= d) v += u;
    }
    if (lane == 31) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
      int w = ws[lane];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, w, d);
        if (lane >= d) w += u;
      }
      ws[lane] = w;
    }
    __syncthreads();
    const int ex = base + (warp ? ws[warp - 1] : 0) + v - cnt;
    if (i < ni) {
      toff[i] = ex;
      for (int b = 0; b < cnt; ++b) tl[ex + b] = i | b << 16;
    }
    base += ws[31];
    __syncthreads();
  }
  if (threadIdx.x == 0) toff[ni] = base;
}

namespace fq8 {
constexpr int NC = 256, NP = 128, NTH = NC + NP, RC = 224, RP = 56, ST = 3, R = kRowsF2, ES = 132, SR = 32;
constexpr int GWD = fitq::FGrp<kMoeFq3p5>::kGW;                      // 112 words a group (2 k tiles × a pair)
constexpr int A_ST = R * 128, W_ST = 4 * 4 * GWD * 4, S_ST = R * 4;  // a block: rows' 128 B, 4 group rows × 4 pairs, s
constexpr int STAGE = A_ST + W_ST + S_ST, RING = ST * STAGE;
constexpr int O_P = RING, O_RA = O_P + SR * ES * 4, O_TQ = O_RA + R * 4, O_PW = O_TQ + 2 * 48, O_BAR = O_PW + 16;
constexpr int SMEM = O_BAR + (2 * ST + 4) * 8;  // full / empty [ST], tile full / empty [2]
static_assert(STAGE % 16 == 0 && O_TQ % 16 == 0 && O_BAR % 8 == 0 && SMEM <= kSmemBlock &&
                  2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8),
              "k_fq8 layout");
struct TQ {  // a tile handed from the producers to the consumers: its index (−1: none left), column block, item, entry
  int t, nb, pad0, pad1;
  int4 it;
  uint4 x;
};
static_assert(sizeof(TQ) == 48, "tile slot");
__device__ __forceinline__ void cp4(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 4 : 0));
}
}  // namespace fq8

// H128 of a row held 16 consecutive values a lane (8 lanes a row: element 16 p + e) — fwht128's butterflies in its
// order (strides 1, 2, 4, … 64; low + high, low − high), so the same values as fwht128 on 4 a lane
__device__ __forceinline__ void fwht16x8(float (&v)[16], int p) {
#pragma unroll
  for (int st = 1; st < 16; st <<= 1)
#pragma unroll
    for (int e = 0; e < 16; ++e)
      if (!(e & st)) {
        const float lo = v[e], hi = v[e + st];
        v[e] = __fadd_rn(lo, hi), v[e + st] = __fsub_rn(lo, hi);
      }
#pragma unroll
  for (int mk = 1; mk < 8; mk <<= 1)
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float o = __shfl_xor_sync(0xffffffffu, v[e], mk);
      v[e] = (p & mk) ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
    }
}
// fmt_fitq.cuh quant8 on a 128-block held as fwht16x8 holds it (max and Σa over the 8 lanes: exact either way): the
// lane's 16 bytes in natural order, s, Σa
__device__ __forceinline__ uint4 quant8x16(const float (&x)[16], float& s, int& sa) {
  float m = fabsf(x[0]);
#pragma unroll
  for (int e = 1; e < 16; ++e) m = fmaxf(m, fabsf(x[e]));
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
  const float amax = fmaxf(m, 1e-8f), inv = __fdiv_rn(127.0f, amax);
  s = __fdiv_rn(amax, 127.0f);
  int a[16], t = 0;
#pragma unroll
  for (int e = 0; e < 16; ++e) a[e] = __float2int_rn(__fmul_rn(x[e], inv)), t += a[e];
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) t += __shfl_xor_sync(0xffffffffu, t, d);
  sa = t;
  uint32_t w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    w[k] = __byte_perm(__byte_perm(a[4 * k], a[4 * k + 1], 0x0040), __byte_perm(a[4 * k + 2], a[4 * k + 3], 0x0040),
                       0x5410);
  return make_uint4(w[0], w[1], w[2], w[3]);
}
// element e of 16 fp16 values held as two uint4 → fp32
__device__ __forceinline__ float sgn(const uint4 (&h)[2], int e) {
  const uint4 q = h[e >> 3];
  const uint32_t w = (e & 7) < 2 ? q.x : (e & 7) < 4 ? q.y : (e & 7) < 6 ? q.z : q.w;
  return __half2float(__ushort_as_half(static_cast<unsigned short>((e & 1) ? w >> 16 : w & 0xffffu)));
}

// float(c) of a block's s8 sum (|c| ≤ 128 · 127 · 42 < 2^22): 1.5 · 2^23 + c in the bits, less 1.5 · 2^23 — exact,
// the same value as the conversion, on the integer and fp32 pipes instead of the conversion unit
__device__ __forceinline__ float i2f22(int c) { return __fsub_rn(__int_as_float(0x4B400000 + c), 12582912.0f); }
// (M5F_MOE_PROF — a test build only, tests/prof_moe_fq8.py; the engine's build never has it, its code then the same
// as without these lines) k_fq8's phase cycles a warp (clock64), summed over a launch's CTAs into g_fq8p[UP][k]:
// consumers 0 tile-queue wait, 1 main loop, 2 its full waits, 3 epilogue, 4 tiles, 5 row tiles; producer 0's thread 0:
// 6 tile take (counter → rows' offsets), 7 empty waits, 8 the CTA's cycles (entry → exit), 9 CTAs. Printed (and cleared)
// by moe_test_stages(256 | mask). 12-28 (test_moe_fitq --pf-stages 8192 --skew, D): up 2.7 M cycles a CTA a range =
// main loop 69 % (its full waits 7 %) + epilogue 29 %; down 2.9 M = loop 70 % (full waits 14 %) + epilogue 21 %;
// producers wait on empty slots 46 / 56 % of the time — consumer-bound
#ifdef M5F_MOE_PROF
#define FQ8P(x) x
__device__ unsigned long long g_fq8p[2][10];
// k_fq8t (P4813): consumers 0 tile-queue wait, 1 main loop, 2 its full waits, 3 its waits for the totals free, 4 tiles,
// 5 row tiles, 11 the end's wait; epilogue warps 6 waits for a tile, 7 busy; producer 0's thread 0: 8 empty waits,
// 9 the CTA's cycles, 10 CTAs
__device__ unsigned long long g_fq8tp[2][13];  // (12: full waits in a tile's first 2 blocks)
__device__ unsigned long long g_fq8tn[2][3][4];  // k_fq8t consumers by the tile's row-tile pairs: loop, full waits, tiles
#else
#define FQ8P(x)
#endif
// k_fq8's consumer main loop over a tile's nkb blocks (ring position b / ph carried across tiles) for an item of NPR
// row-tile pairs: per block, warp w's column tile 8 nb + w — row-tile pair 0 takes each k32 step's decode just before
// its MMAs (the decode under the MMAs), the later pairs reuse the fragments; per row tile 4 mma.m16n8k32 s8 from 0, T =
// fma(fl(acc), s, T), at a K1024 split's end total += T, T = +0 (k_a8's chains). Row tiles past the item's members
// are computed on their zero block scales (T unchanged) and never stored.
template <int NPR>
__device__ __forceinline__ void fq8_loop(int nkb, const unsigned char* smem, uint64_t* full, uint64_t* empty, int& b,
                                         uint32_t& ph, int warp, int lane, const fitq::FLane<kMoeFq3p5>& L,
                                         float (&tot)[8][2][4], unsigned long long& wfull) {
  using namespace fq8;
  using FT = fitq::FTile<kMoeFq3p5>;
  const int g = lane >> 2, mt_ = warp & 1;
  float T[2 * NPR][2][4] = {};
#pragma unroll 1
  for (int kb = 0; kb < nkb; ++kb) {
    FQ8P(const long long w0_ = clock64());
    latent::mb_wait(&full[b], ph);
    FQ8P(wfull += clock64() - w0_);
    const unsigned char* S0 = smem + b * STAGE;
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(S0 + A_ST) + (warp >> 1) * GWD +
                         4 * fitq::FGrp<kMoeFq3p5>::hold(lane);
    const float* sS = reinterpret_cast<const float*>(S0 + A_ST + W_ST);
    uint32_t B[4][4];  // k32 step qq (group row qq): tile (0, mt_) | (1, mt_) of output g, then of g + 8 (k_a8's)
#pragma unroll
    for (int mp = 0; mp < NPR; ++mp) {
      int c[2][2][4];
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) {
        if (mp == 0) {
          const uint4 w = *reinterpret_cast<const uint4*>(sw + qq * 4 * GWD);
          const uint32_t w0[1] = {mt_ ? w.y : w.x}, w1[1] = {mt_ ? w.w : w.z};
          FT::frag8(w0, L, B[qq][0], B[qq][2]);
          FT::frag8(w1, L, B[qq][1], B[qq][3]);
        }
        const uint32_t b0[2] = {B[qq][0], B[qq][1]}, b1[2] = {B[qq][2], B[qq][3]};
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
          const int r = (2 * mp + ii) * 16 + (lane & 15), pc = 2 * qq + (lane >> 4);
          uint32_t af[4];
          ldsm4(af, reinterpret_cast<const half*>(S0 + r * 128 + ((pc ^ (r & 7)) << 4)));
          if (qq == 0) exl3::mma8_0(c[ii][0], af, b0), exl3::mma8_0(c[ii][1], af, b1);
          else exl3::mma8(c[ii][0], af, b0), exl3::mma8(c[ii][1], af, b1);
        }
      }
#pragma unroll
      for (int ii = 0; ii < 2; ++ii) {
        const int mt = 2 * mp + ii;
        const float s0 = sS[mt * 16 + g], s1 = sS[mt * 16 + g + 8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          T[mt][h][0] = __fmaf_rn(i2f22(c[ii][h][0]), s0, T[mt][h][0]);
          T[mt][h][1] = __fmaf_rn(i2f22(c[ii][h][1]), s0, T[mt][h][1]);
          T[mt][h][2] = __fmaf_rn(i2f22(c[ii][h][2]), s1, T[mt][h][2]);
          T[mt][h][3] = __fmaf_rn(i2f22(c[ii][h][3]), s1, T[mt][h][3]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&empty[b]);
    if (++b == ST) b = 0, ph ^= 1u;
    if ((kb & 7) == 7 || kb + 1 == nkb) {  // a K1024 split ends: total += T, T = +0
#pragma unroll
      for (int mt = 0; mt < 2 * NPR; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int e = 0; e < 4; ++e) tot[mt][h][e] = __fadd_rn(tot[mt][h][e], T[mt][h][e]), T[mt][h][e] = 0.f;
    }
  }
}

// one member range's up (UP) or down, persistent: a CTA an SM takes tiles (UP: tl's (item, 128 columns of its n_e);
// else (item, 128 of the 1536)) from the launch's counter until the range's span is done — P2985's window [rw[j],
// rw[j + 1]] (rw null: every item), the up's span toff[i0] … toff[i1]. Producer thread 0 takes a tile, decodes it and
// hands it to the consumers through a 2-slot queue (mbarriers); the ring continues across tiles (the next tile's first
// blocks stage under this tile's last blocks and epilogue). Consumers: the main loop as above; the epilogue in slabs of
// 32 rows through shared memory beside the ring.
template <bool UP>
__global__ void __launch_bounds__(fq8::NTH, 1) k_fq8(const ExpArgs a, const int2 mr, const int* __restrict__ rw, int j,
                                                     const int* __restrict__ toff, const int* __restrict__ tl,
                                                     int* __restrict__ ctr) {
  using namespace fq8;
  constexpr int K2 = kMoeFq3p5;
  extern __shared__ __align__(128) unsigned char smem[];
  FQ8P(const long long tk0_ = clock64());
  FQ8P(unsigned long long pacc_[10] = {});
  float* Pe = reinterpret_cast<float*>(smem + O_P);
  int* sra = reinterpret_cast<int*>(smem + O_RA);
  TQ* tq = reinterpret_cast<TQ*>(smem + O_TQ);
  int* pw = reinterpret_cast<int*>(smem + O_PW);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BAR);
  uint64_t* empty = full + ST;
  uint64_t* tfull = empty + ST;
  uint64_t* tempty = tfull + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t* x8 = reinterpret_cast<const uint8_t*>(a.xh);
  uint8_t* d8 = reinterpret_cast<uint8_t*>(a.xd);
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; ++b) latent::mb_init(&full[b], NP), latent::mb_init(&empty[b], NC / 32);
#pragma unroll
    for (int s = 0; s < 2; ++s) latent::mb_init(&tfull[s], 1), latent::mb_init(&tempty[s], NC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_wait();
  if (warp >= NC / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    const int ni = a.info[0];
    const int i0 = rw ? rw[j] : 0, i1 = rw ? min(rw[j + 1] + 1, ni) : ni;
    const int t0 = UP ? toff[i0] : i0 * (kLat / 128), t1 = UP ? toff[i1] : i1 * (kLat / 128);
    const uint8_t* src = UP ? x8 : d8;
    const int so = UP ? kT8S : kD8S;
    int b = 0, kbg = 0;
    uint32_t ph = 0;
    for (int seq = 0;; ++seq) {
      const int s = seq & 1;
      FQ8P(const long long pa0_ = clock64());
      if (pt == 0) {  // take a tile, decode it, hand it over (slot s free: the consumers read tile seq − 2)
        const int k = atomicAdd(ctr, 1);
        TQ q;
        q.t = t0 + k < t1 ? t0 + k : -1;
        if (q.t >= 0) {
          int i;
          if (UP) {
            const int v = tl[q.t];
            i = v & 0xffff, q.nb = v >> 16;
          } else {
            i = q.t / (kLat / 128), q.nb = q.t - i * (kLat / 128);
          }
          q.it = a.items[i];
          q.x = a.et[q.it.x];
          if (q.it.y + q.it.z <= mr.x || q.it.y >= mr.y) q.it.z = 0;  // (a window's end item outside the range)
        }
        if (seq >= 2) latent::mb_wait(&tempty[s], ((seq >> 1) & 1) ^ 1);
        tq[s] = q;
        pw[s] = q.t >= 0 ? (q.it.z ? 1 : 0) : -1;
        latent::mb_arrive(&tfull[s]);  // (release: the slot's stores before it)
      }
      latent::bar_sync(2, NP);  // the tile in tq[s] for every producer; every producer done with the last tile
      const int st = pw[s];
      if (st < 0) break;
      if (st == 0) continue;
      const int4 it = tq[s].it;
      const uint4 x = tq[s].x;
      const int nb = tq[s].nb, ne = ent_n(x), nkb = (UP ? kLat : ne) / 128, nm = (it.z + 15) >> 4;
      {
        int m = pt < it.z ? it.y + pt : -1;
        if (m < mr.x || m >= mr.y) m = -1;
        sra[pt] = m < 0 ? -1 : UP ? (a.members[m] / kTK) * kT8Row : (m - mr.x) * kD8Row;
      }
      latent::bar_sync(2, NP);  // the rows' offsets
      FQ8P(pacc_[6] += clock64() - pa0_);
      const uint32_t* wb = (UP ? a.w1 + x.x : a.w2 + x.y) + size_t(nb * 4) * GWD;  // the column block's 4 pairs
      const size_t kStride = size_t((UP ? ne : kLat) / 32) * GWD;                  // words of a group row
      for (int kb = 0; kb < nkb; ++kb, ++kbg) {
        FQ8P(const long long pe0_ = clock64());
        if (kbg >= ST) latent::mb_wait(&empty[b], ph);
        FQ8P(pacc_[7] += clock64() - pe0_);
        uint32_t* sw = reinterpret_cast<uint32_t*>(smem + b * STAGE + A_ST);
        for (int u = pt; u < 4 * GWD; u += NP) {  // 4 group rows × 112 pieces of 16 B
          const int q = u / GWD, p = u - q * GWD;
          cp16(sw + q * 4 * GWD + p * 4, wb + size_t(4 * kb + q) * kStride + p * 4, true);
        }
        unsigned char* sb = smem + b * STAGE;
#pragma unroll
        for (int jj = 0; jj < R * 8 / NP; ++jj) {  // rows < 16 nm (no member: zeros)
          const int u = pt + jj * NP, r = u >> 3, p = u & 7;
          if (r < 16 * nm) {
            const int o = sra[r];
            cp16(sb + r * 128 + ((p ^ (r & 7)) << 4), src + (o < 0 ? 0 : o) + kb * 128 + p * 16, o >= 0);
          }
        }
        {
          const int o = sra[pt];
          cp4(sb + A_ST + W_ST + pt * 4, src + (o < 0 ? 0 : o + so + 4 * kb), o >= 0);
        }
        latent::cp_arrive(&full[b]);
        if (++b == ST) {
          b = 0;
          if (kbg >= 2 * ST - 1) ph ^= 1u;
        }
      }
    }
    cp_wait<0>();
#ifdef M5F_MOE_PROF
    if (pt == 0) {
      atomicAdd(&g_fq8p[UP][6], pacc_[6]), atomicAdd(&g_fq8p[UP][7], pacc_[7]);
      atomicAdd(&g_fq8p[UP][8], (unsigned long long)(clock64() - tk0_)), atomicAdd(&g_fq8p[UP][9], 1ull);
    }
#endif
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t = lane & 3;  // (column tile 8 nb + w: pair 4 nb + w / 2, its tile w & 1)
  const fitq::FLane<K2> L(lane);
  constexpr float c8 = fitq::c8<K2>();
  int b = 0;
  uint32_t ph = 0;
  unsigned long long wfull = 0;  // (M5F_MOE_PROF only)
  for (int seq = 0;; ++seq) {
    const int s = seq & 1;
    FQ8P(const long long ct0_ = clock64());
    latent::mb_wait(&tfull[s], (seq >> 1) & 1);
    FQ8P(pacc_[0] += clock64() - ct0_);
    const TQ q = tq[s];
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&tempty[s]);
    if (q.t < 0) break;
    if (q.it.z == 0) continue;
    const int4 it = q.it;
    const int nb = q.nb, ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128, nm = (it.z + 15) >> 4;
    // the warp's epilogue rows (lane l < 16: row warp + 8 l): member, pair, (UP) the token's S — read under the loop
    int em = -1, ep = 0;
    float es = 0.f;
    if (lane < 16) {
      const int r = warp + 8 * lane;
      int m = r < it.z ? it.y + r : -1;
      if (m < mr.x || m >= mr.y) m = -1;
      em = m;
      if (m >= 0) {
        ep = a.members[m];
        if (UP) es = *reinterpret_cast<const float*>(x8 + size_t(ep / kTK) * kT8Row + kT8SS);
      }
    }
    // (down) the rows' c values (lane j: block j of row warp + 8 l), read under the loop
    const int col = nb * 128;
    float cv[UP ? 1 : 16];
    if constexpr (!UP) {
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        const int m = __shfl_sync(0xffffffffu, em, l);
        cv[l] = m >= 0 && lane < nkb ? reinterpret_cast<const float*>(d8 + size_t(m - mr.x) * kD8Row + kD8C)[lane]
                                     : 0.f;
      }
    }
    float tot[8][2][4] = {};
    FQ8P(const long long cl0_ = clock64());
    switch ((nm + 1) >> 1) {  // the item's row-tile pairs: the block's code without branches
      case 1: fq8_loop<1>(nkb, smem, full, empty, b, ph, warp, lane, L, tot, wfull); break;
      case 2: fq8_loop<2>(nkb, smem, full, empty, b, ph, warp, lane, L, tot, wfull); break;
      case 3: fq8_loop<3>(nkb, smem, full, empty, b, ph, warp, lane, L, tot, wfull); break;
      default: fq8_loop<4>(nkb, smem, full, empty, b, ph, warp, lane, L, tot, wfull); break;
    }
    FQ8P(const long long ce0_ = clock64());
    FQ8P(pacc_[1] += ce0_ - cl0_);
    FQ8P(pacc_[4] += 1);
    FQ8P(pacc_[5] += nm);
    // ---- epilogue: (down) the rows' S, then slabs of 32 rows — a warp's 4 rows of a slab at once (independent chains)
    if constexpr (!UP) {  // S of row warp + 8 l: k_q8's butterfly over the row's c (blocks past n_e +0) → lane l's es
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        float v = cv[l];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
        if (lane == l) es = v;
      }
    }
    // the column block's constants for the lane's 16 columns col + 16 p8 …: f (fp32), σ_out1 / σ_in2 or σ_out2 (fp16)
    const int p8 = lane & 7;
    float f[16];
    uint4 s1[2], s2[2];
    {
      const float* fp = (UP ? a.f1 + q.x.w : a.f2 + size_t(it.x) * kLat) + col + 16 * p8;
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) {
        const float4 fv = *reinterpret_cast<const float4*>(fp + 4 * qd);
        f[4 * qd] = fv.x, f[4 * qd + 1] = fv.y, f[4 * qd + 2] = fv.z, f[4 * qd + 3] = fv.w;
      }
      const half* sp = UP ? a.suh2 + q.x.w + col + 16 * p8 : a.svh2 + size_t(it.x) * kLat + col + 16 * p8;
      s2[0] = *reinterpret_cast<const uint4*>(sp), s2[1] = *reinterpret_cast<const uint4*>(sp + 8);
      if constexpr (UP) {
        const half* sq = a.svh1 + q.x.w + col + 16 * p8;
        s1[0] = *reinterpret_cast<const uint4*>(sq), s1[1] = *reinterpret_cast<const uint4*>(sq + 8);
      }
    }
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      if (sl * SR >= 16 * nm) break;
      latent::bar_sync(1, NC);  // the slab buffer free (every warp done with the last slab)
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float(&v)[4] = tot[2 * sl + u][h];
          const int r = u * 16 + g, cc = warp * 16 + h * 8 + 2 * t;
          *reinterpret_cast<float2*>(Pe + r * ES + cc) = make_float2(v[0], v[1]);
          *reinterpret_cast<float2*>(Pe + (r + 8) * ES + cc) = make_float2(v[2], v[3]);
        }
      latent::bar_sync(1, NC);
      // lanes 8 k … 8 k + 7: slab row warp + 8 k (the item's row warp + 8 l, l = 4 sl + k), 16 columns a lane (rows
      // without a member: computed, not stored)
      const int l = sl * 4 + (lane >> 3);
      const int m = __shfl_sync(0xffffffffu, em, l), pr = __shfl_sync(0xffffffffu, ep, l);
      const float S = __shfl_sync(0xffffffffu, es, l);
      float v[16];
#pragma unroll
      for (int qd = 0; qd < 4; ++qd) {
        const float4 qv = *reinterpret_cast<const float4*>(Pe + (warp + 8 * (lane >> 3)) * ES + 16 * p8 + 4 * qd);
        v[4 * qd] = __fmaf_rn(-c8, S, qv.x), v[4 * qd + 1] = __fmaf_rn(-c8, S, qv.y);
        v[4 * qd + 2] = __fmaf_rn(-c8, S, qv.z), v[4 * qd + 3] = __fmaf_rn(-c8, S, qv.w);
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) v[e] = __fmul_rn(v[e], f[e]);
      fwht16x8(v, p8);
      if constexpr (UP) {
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const float g = __fmul_rn(__fmul_rn(v[e], kHad), sgn(s1, e));
          v[e] = __fmul_rn(act_crelu2(g), sgn(s2, e));
        }
        fwht16x8(v, p8);
        float xq[16];
#pragma unroll
        for (int e = 0; e < 16; e += 2) {  // fp16(v · 2^-3.5) — the A16 xd row's values (pack_h4)
          const float2 hf = __half22float2(__floats2half2_rn(__fmul_rn(v[e], kHad), __fmul_rn(v[e + 1], kHad)));
          xq[e] = hf.x, xq[e + 1] = hf.y;
        }
        float sc;
        int sa;
        const uint4 qb = quant8x16(xq, sc, sa);
        if (m >= 0) {
          uint8_t* row = d8 + size_t(m - mr.x) * kD8Row;
          *reinterpret_cast<uint4*>(row + nb * 128 + 16 * p8) = qb;
          if (p8 == 0) {
            reinterpret_cast<float*>(row + kD8S)[nb] = sc;
            reinterpret_cast<float*>(row + kD8C)[nb] = __fmaf_rn(sc, float(sa), 0.f);
          }
        }
      } else {
#pragma unroll
        for (int e = 0; e < 16; ++e) v[e] = __fmul_rn(__fmul_rn(v[e], kHad), sgn(s2, e));
        if (m >= 0) {
          st16(a.y + size_t(pr) * kLat + col + 16 * p8, v);
        }
      }
    }
    FQ8P(pacc_[3] += clock64() - ce0_);
  }
#ifdef M5F_MOE_PROF
  pacc_[2] = wfull;
  if (lane == 0)
    for (int k = 0; k < 6; ++k) atomicAdd(&g_fq8p[UP][k], pacc_[k]);
#endif
  pdl_trigger();
}

// ---- P4813 moe_fq8_ts: k_fq8 with the totals in shared memory and an epilogue warpgroup (12-28, results/runs/
// 2026-12-28-m5f-exp design.md) ----------------------------------------------------------------------------------------
// k_fq8's tiles (tl / the down's (item, 128 of the 1536), the launch's counter, P2985's window), its chains and its
// epilogue operations, arranged so the epilogue runs beside the next tile's main loop (k_fq8: the up's epilogue 29 %,
// the down's 21 % of their cycles with the tensor pipe idle):
//   consumers (8 warps, column tile 8 nb + w as k_fq8) hold only T, the K1024 split's chain; at a split's end they add
//            it into the tile's totals in shared memory (128 × 128 fp32, XOR-swizzled), the first split as +0 + T
//            (k_fq8's __fadd_rn from +0); at the tile's end they hand the totals over and take the next tile, waiting
//            for the buffer only at that tile's first split end
//   epilogue (4 warps) k_fq8's epilogue rows from the totals (8 lanes a row, 16 columns a lane: v = fma(−c8, S, v),
//            · f, fwht16x8, the act, fwht16x8, fp16, quant8x16 → xd; the down's S by k_q8's butterfly, → y)
//   producers (4 warps) a tile manager warp: k_fq8's tile take one tile ahead (the tile, its rows' operand offsets,
//            its first 2 blocks requested into L2), and 3 copier warps: the copies in stages of k32 (the rows' 32 B, one
//            group row of the column block's 4 pairs), the block scales in a 2-entry ring with the block's first
//            stage, block kb + 2's weights and rows requested into L2 (P4812's lines)
// The main loop a k32 stage: the 2 tiles' decode, then per row tile one ldmatrix and 2 MMAs into the block's int sums
// (4 · NPR independent MMAs a stage); the block's last stage: T = fma(fl(acc), s, T). Same int sums (exact), same T /
// total chains, same epilogue operations on the same values: same bits as k_fq8.
// P4814 moe_fq8_res (with P4813): the grid leaves one SM free (P4798's reason: the prefill lanes' collectives).
// 12-28 (results/runs/2026-12-28-m5f-exp): unit up 6.53 → 5.66, down 7.03 → 6.49 ms (test_moe_fitq --pf-stages 8192
// --skew, k_fq8's arm in the same run, unit7); C–D pf_timeline 8192-row chunk @0: moe.experts 921 → 863 ms (848 at 48
// SMs), chunk 2,770 → 2,685. What holds it (phase profile, prof_moe_fq8.py unit8): the consumers' full waits (up 15 %,
// down 21 % of their loop — the totals' 64 KB leave a ring of 1.25 blocks) and the 4 sub-partitions' issue, shared by
// the consumers' decode and T, the copiers and the epilogue warp (a 1-row-tile-pair tile ~32 K cycles vs 47 K at 4
// pairs: a fixed ~500 cycles a k32 stage). Measured, not kept: L2 requests 3 blocks ahead (slower), the decode one stage
// ahead of the MMAs (no change).
namespace fq8t {
constexpr int NC = 256, NE = 128, NP = 128, NTH = NC + NE + NP, RC = 184, RE = 96, RP = 48, ST = 5, R = kRowsF2;
constexpr int GWD = fq8::GWD;
constexpr int A_ST = R * 32, W_ST = 4 * GWD * 4, STAGE = A_ST + W_ST, RING = ST * STAGE;  // a k32 stage
constexpr int NPC = NP - 32;  // copier threads (producer warps 0 … 2; warp 3 the tile manager)
struct MQ {                   // a tile the manager prepared for the copiers: the tile, its rows' operand offsets
  fq8::TQ q;
  int ra[R];
};
constexpr int O_S = RING, O_ACC = O_S + 2 * R * 4, O_TQ = O_ACC + R * 128 * 4, O_ET = O_TQ + 2 * 48,
              O_MQ = O_ET + 48, O_MT = O_MQ + 2 * int(sizeof(MQ)), O_BAR = O_MT + R * 8;
// barriers: full / empty [ST], tile full / empty [2] (consumers), totals full / empty, manager full / empty [2]
constexpr int SMEM = O_BAR + (2 * ST + 10) * 8;
static_assert(STAGE % 16 == 0 && O_ACC % 16 == 0 && O_TQ % 16 == 0 && O_MQ % 16 == 0 && sizeof(MQ) % 16 == 0 &&
                  O_BAR % 8 == 0 && SMEM + 1024 <= kSmemBlock && 2 * RC + RE + RP == 4 * ((65536 / NTH) / 8 * 8) &&
                  W_ST / 16 <= 2 * NPC && R <= 2 * NPC && 2 * R <= 3 * NPC && R == 4 * 32,
              "k_fq8t layout");
// the float index of (row r, column c) in the totals: 16-byte chunk ch of the row at ch ^ (ch / 4 % 8) ^ 2 (r % 4) —
// the consumers' float2 stores (rows g, chunks 4 w + 2 h + t / 2) and the epilogue's float4 reads (a row's chunks
// 4 p8 + q) each on distinct bank groups
__device__ __forceinline__ int acc_at(int r, int c) {
  const int ch = c >> 2;
  return r * 128 + ((ch ^ ((ch >> 2) & 7) ^ ((r & 3) << 1)) << 2) + (c & 3);
}
__device__ __forceinline__ void l2pf(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
constexpr int kPfD = 2;
// d (s32) = A · B + cq (a register quad kept across the loop): the block's int sums start at 1.5 · 2^23 (i2f22's bits)
// instead of 0 — d then holds i2f22's float bits of the sum (|Σ| < 2^22), and no zero quad is made a chain
__device__ __forceinline__ void mma8_c(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int (&cq)[4]) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(cq[0]), "r"(cq[1]), "r"(cq[2]), "r"(cq[3]));
}
// fwht16x8 with each cross-lane butterfly as one fma by ±1 (fma(v, −1, o) = fl(o − v), fma(v, 1, o) = fl(v + o): the
// same values as fwht16x8's subtract / add, signed zeros included)
__device__ __forceinline__ void fwht16x8f(float (&v)[16], int p) {
#pragma unroll
  for (int st = 1; st < 16; st <<= 1)
#pragma unroll
    for (int e = 0; e < 16; ++e)
      if (!(e & st)) {
        const float lo = v[e], hi = v[e + st];
        v[e] = __fadd_rn(lo, hi), v[e + st] = __fsub_rn(lo, hi);
      }
#pragma unroll
  for (int mk = 1; mk < 8; mk <<= 1) {
    const float sg = (p & mk) ? -1.0f : 1.0f;
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] = __fmaf_rn(v[e], sg, __shfl_xor_sync(0xffffffffu, v[e], mk));
  }
}
// an fp16 ±1 (fitq_signs) as fp32 ±1 (the sign bit) and as ±kHad: fl(fl(v · kHad) · σ) = fl(v · σ kHad) (σ = ±1)
__device__ __forceinline__ float sg1f(uint32_t h) { return __int_as_float(0x3f800000u | ((h & 0x8000u) << 16)); }
__device__ __forceinline__ float sgkf(uint32_t h) { return __int_as_float(__float_as_int(kHad) | ((h & 0x8000u) << 16)); }
// half e of 16 fp16 values held as two uint4 (its 16 bits)
__device__ __forceinline__ uint32_t hbits(const uint4 (&h)[2], int e) {
  const uint4 q = h[e >> 3];
  const uint32_t w = (e & 7) < 2 ? q.x : (e & 7) < 4 ? q.y : (e & 7) < 6 ? q.z : q.w;
  return (e & 1) ? w >> 16 : w & 0xffffu;
}  // the blocks ahead a copier requests into L2 (it runs ≤ 1.25 blocks ahead of the consumers)
// P4831 moe_fq8_tma: the down's A rows of a k32 stage (an item's member rows, consecutive in xd) by one 2-D tensor copy
// (box 32 B × 128 rows, 32-byte swizzle = the stage's layout: 16-byte half pp of row r at pp ^ ((r >> 2) & 1)) on the
// stage's full barrier (its bytes expected by the issuing copier before its own arrive)
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" ::"r"(latent::sm(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* m, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(latent::sm(dst)), "l"(m), "r"(x), "r"(y), "r"(latent::sm(bar))
               : "memory");
}
}  // namespace fq8t

// k_fq8t's consumer main loop over a tile's nkb blocks (k32 stages; ring position b / ph and the block count gb carried
// across tiles) for an item of NPR row-tile pairs, the split ends into the totals (ntd: tiles handed to the epilogue
// before this one — the first split end waits for the last of them to be done)
template <int NPR>
__device__ __forceinline__ void fq8t_loop(int nkb, unsigned char* smem, uint64_t* full, uint64_t* empty,
                                          uint64_t* aempty, int& b, uint32_t& ph, int& gb, int ntd, int warp, int lane,
                                          const fitq::FLane<kMoeFq3p5>& L, unsigned long long& wfull,
                                          unsigned long long& waem, unsigned long long& wfst) {
  using namespace fq8t;
  using FT = fitq::FTile<kMoeFq3p5>;
  const int g = lane >> 2, t = lane & 3, mt_ = warp & 1;
  float* acc = reinterpret_cast<float*>(smem + O_ACC);
  const int wo = ((warp >> 1) * GWD + 4 * fitq::FGrp<kMoeFq3p5>::hold(lane)) * 4;  // the lane's words of its pair
  float T[2 * NPR][2][4] = {};
  int c[2 * NPR][2][4];
  int cq[4];  // 1.5 · 2^23 a lane (opaque: kept as one quad)
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, 0x4B400000;\n" : "=r"(cq[i]));
  bool first = true;
#pragma unroll 1
  for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
    for (int qq = 0; qq < 4; ++qq) {
      FQ8P(const long long w0_ = clock64());
      latent::mb_wait(&full[b], ph);
      FQ8P(const long long w1_ = clock64() - w0_);
      FQ8P(wfull += w1_);
      FQ8P(if (kb < 2) wfst += w1_);
      const unsigned char* S0 = smem + b * STAGE;
      const uint4 w = *reinterpret_cast<const uint4*>(S0 + A_ST + wo);
      uint32_t B0, B1, B2, B3;  // tile (0, mt_) | (1, mt_) of output g, then of g + 8 (k_a8's)
      {
        const uint32_t w0[1] = {mt_ ? w.y : w.x}, w1[1] = {mt_ ? w.w : w.z};
        FT::frag8(w0, L, B0, B2);
        FT::frag8(w1, L, B1, B3);
      }
      const uint32_t b0[2] = {B0, B1}, b1[2] = {B2, B3};
#pragma unroll
      for (int mt = 0; mt < 2 * NPR; ++mt) {
        const int r = mt * 16 + (lane & 15), ch = lane >> 4;
        uint32_t af[4];
        ldsm4(af, reinterpret_cast<const half*>(S0 + r * 32 + ((ch ^ ((r >> 2) & 1)) << 4)));
        if (qq == 0) mma8_c(c[mt][0], af, b0, cq), mma8_c(c[mt][1], af, b1, cq);
        else exl3::mma8(c[mt][0], af, b0), exl3::mma8(c[mt][1], af, b1);
      }
      if (qq == 3) {  // the block's int sums done: T = fma(fl(acc), s, T) (k_a8's chains; c = i2f22's bits)
        const float* sS = reinterpret_cast<const float*>(smem + O_S) + (gb & 1) * R;
#pragma unroll
        for (int mt = 0; mt < 2 * NPR; ++mt) {
          const float s0 = sS[mt * 16 + g], s1 = sS[mt * 16 + g + 8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            T[mt][h][0] = __fmaf_rn(__fsub_rn(__int_as_float(c[mt][h][0]), 12582912.0f), s0, T[mt][h][0]);
            T[mt][h][1] = __fmaf_rn(__fsub_rn(__int_as_float(c[mt][h][1]), 12582912.0f), s0, T[mt][h][1]);
            T[mt][h][2] = __fmaf_rn(__fsub_rn(__int_as_float(c[mt][h][2]), 12582912.0f), s1, T[mt][h][2]);
            T[mt][h][3] = __fmaf_rn(__fsub_rn(__int_as_float(c[mt][h][3]), 12582912.0f), s1, T[mt][h][3]);
          }
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&empty[b]);
      if (++b == ST) b = 0, ph ^= 1u;
    }
    ++gb;
    if ((kb & 7) == 7 || kb + 1 == nkb) {  // a K1024 split ends: total += T (the first: +0 + T), T = +0
      FQ8P(const long long a0_ = clock64());
      if (first && ntd > 0) latent::mb_wait(aempty, uint32_t((ntd - 1) & 1));
      FQ8P(waem += clock64() - a0_);
#pragma unroll
      for (int mt = 0; mt < 2 * NPR; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int cc = warp * 16 + h * 8 + 2 * t, r0 = mt * 16 + g;
          float2* p0 = reinterpret_cast<float2*>(acc + acc_at(r0, cc));
          float2* p1 = reinterpret_cast<float2*>(acc + acc_at(r0 + 8, cc));
          const float2 o0 = first ? make_float2(0.f, 0.f) : *p0, o1 = first ? make_float2(0.f, 0.f) : *p1;
          *p0 = make_float2(__fadd_rn(o0.x, T[mt][h][0]), __fadd_rn(o0.y, T[mt][h][1]));
          *p1 = make_float2(__fadd_rn(o1.x, T[mt][h][2]), __fadd_rn(o1.y, T[mt][h][3]));
#pragma unroll
          for (int e = 0; e < 4; ++e) T[mt][h][e] = 0.f;
        }
      first = false;
    }
  }
}

template <bool UP>
__global__ void __launch_bounds__(fq8t::NTH, 1) k_fq8t(const ExpArgs a, const int2 mr, const int* __restrict__ rw,
                                                       int j, const int* __restrict__ toff, const int* __restrict__ tl,
                                                       int* __restrict__ ctr, const __grid_constant__ CUtensorMap tmx,
                                                       int tma) {
  using namespace fq8t;
  using fq8::TQ;
  constexpr int K2 = kMoeFq3p5;
  extern __shared__ __align__(128) unsigned char smem[];
  FQ8P(const long long tk0_ = clock64());
  FQ8P(unsigned long long pacc_[13] = {});
  TQ* tq = reinterpret_cast<TQ*>(smem + O_TQ);
  TQ* et = reinterpret_cast<TQ*>(smem + O_ET);  // the tile whose totals the epilogue takes (t −1: no more)
  MQ* mq = reinterpret_cast<MQ*>(smem + O_MQ);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + O_BAR);
  uint64_t* empty = full + ST;
  uint64_t* tfull = empty + ST;
  uint64_t* tempty = tfull + 2;
  uint64_t* afull = tempty + 2;
  uint64_t* aempty = afull + 1;
  uint64_t* mfull = aempty + 1;
  uint64_t* mempty = mfull + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t* x8 = reinterpret_cast<const uint8_t*>(a.xh);
  uint8_t* d8 = reinterpret_cast<uint8_t*>(a.xd);
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < ST; ++b) latent::mb_init(&full[b], NPC), latent::mb_init(&empty[b], NC / 32);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      latent::mb_init(&tfull[s], 1), latent::mb_init(&tempty[s], NC / 32);
      latent::mb_init(&mfull[s], 1), latent::mb_init(&mempty[s], NPC / 32);
    }
    latent::mb_init(afull, NC / 32), latent::mb_init(aempty, NE / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_wait();
  if (warp >= (NC + NE) / 32) {  // ================= producers =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC - NE;
    const uint8_t* src = UP ? x8 : d8;
    if (pt >= NPC) {  // ---- the tile manager (one warp): k_fq8's tile take one tile ahead of the copiers — the tile, its
      // rows' operand offsets (lane: rows 4 lane … 4 lane + 3), its first 2 blocks' weights and rows requested into L2 —
      // so a tile's first copies need no chain of dependent loads; it hands each tile to the consumers too (tq, in order)
      const int ni = a.info[0];
      const int i0 = rw ? rw[j] : 0, i1 = rw ? min(rw[j + 1] + 1, ni) : ni;
      const int t0 = UP ? toff[i0] : i0 * (kLat / 128), t1 = UP ? toff[i1] : i1 * (kLat / 128);
      for (int seq = 0;; ++seq) {
        const int s = seq & 1;
        if (seq >= 2) latent::mb_wait(&mempty[s], ((seq >> 1) & 1) ^ 1);  // the copiers done with tile seq − 2
        if (lane == 0) {
          const int k = atomicAdd(ctr, 1);
          TQ q;
          q.t = t0 + k < t1 ? t0 + k : -1;
          if (q.t >= 0) {
            int i;
            if (UP) {
              const int v = tl[q.t];
              i = v & 0xffff, q.nb = v >> 16;
            } else {
              i = q.t / (kLat / 128), q.nb = q.t - i * (kLat / 128);
            }
            q.it = a.items[i];
            q.x = a.et[q.it.x];
            if (q.it.y + q.it.z <= mr.x || q.it.y >= mr.y) q.it.z = 0;  // (a window's end item outside the range)
          }
          mq[s].q = q;
          if (seq >= 2) latent::mb_wait(&tempty[s], ((seq >> 1) & 1) ^ 1);  // the consumers read tile seq − 2
          tq[s] = q;
          latent::mb_arrive(&tfull[s]);  // (release: the slot's stores before it)
        }
        __syncwarp();
        const TQ q = mq[s].q;
        if (q.t >= 0 && q.it.z) {
          const int ne = ent_n(q.x);
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int r = 4 * lane + rr;
            int m = r < q.it.z ? q.it.y + r : -1;
            if (m < mr.x || m >= mr.y) m = -1;
            const int o = m < 0 ? -1 : UP ? (a.members[m] / kTK) * kT8Row : (m - mr.x) * kD8Row;
            mq[s].ra[r] = o;
            if (o >= 0) {  // the row's blocks 0, 1 (256 bytes; the up's token rows 1600 B apart: 3 lines)
              l2pf(src + o), l2pf(src + o + 128);
              if constexpr (UP) l2pf(src + o + 255);
            }
          }
          const uint32_t* wb = (UP ? a.w1 + q.x.x : a.w2 + q.x.y) + size_t(q.nb * 4) * GWD;
          const size_t kStride = size_t((UP ? ne : kLat) / 32) * GWD;
          for (int u = lane; u < 120; u += 32) {  // blocks 0, 1's weights: 8 group rows × 15 lines
            const int qr = u / 15, ln = u - qr * 15;
            const uintptr_t g0 = reinterpret_cast<uintptr_t>(wb + size_t(qr) * kStride);
            l2pf(reinterpret_cast<const void*>((g0 & ~uintptr_t(127)) + 128 * uintptr_t(ln)));
          }
        }
        __syncwarp();
        if (lane == 0) latent::mb_arrive(&mfull[s]);  // (release: the entry's stores before it)
        if (q.t < 0) break;
      }
      return;
    }
    // ---- copiers (3 warps): the tile's blocks in k32 stages through the ring
    const int so = UP ? kT8S : kD8S;
    int b = 0, kbg = 0, gb = 0;
    uint32_t ph = 0;
    for (int seq = 0;; ++seq) {
      const int s = seq & 1;
      latent::mb_wait(&mfull[s], uint32_t((seq >> 1) & 1));
      const TQ q = mq[s].q;
      if (q.t < 0) break;
      if (q.it.z) {
        const int* sra = mq[s].ra;
        const int nb = q.nb, ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128, nm = (q.it.z + 15) >> 4;
        const uint32_t* wb = (UP ? a.w1 + q.x.x : a.w2 + q.x.y) + size_t(nb * 4) * GWD;  // the column block's 4 pairs
        const size_t kStride = size_t((UP ? ne : kLat) / 32) * GWD;                      // words of a group row
        // this thread's pieces of every stage, made once a tile: A pieces u = pt + NPC i (row u / 2, 16 B half u % 2;
        // rows < 16 nm only, no member: zeros), the rows' scales (rows pt, pt + NPC), the weights' pieces (u < 112)
        const uint8_t* pa[3];
        uint32_t da[3];
        int fa[3];  // 0: none, 1: copy, 2: zeros
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          const int u = pt + NPC * i, r = u >> 1, pp = u & 1;
          const int o = u < 2 * R && r < 16 * nm ? sra[r] : -2;
          fa[i] = o == -2 ? 0 : o < 0 ? 2 : 1;
          pa[i] = src + (o < 0 ? 0 : o) + pp * 16;
          da[i] = uint32_t(r * 32 + ((pp ^ ((r >> 2) & 1)) << 4));
        }
        const uint8_t* ps[2];
        int fs[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = pt + NPC * i;
          const int o = r < R ? sra[r] : -2;
          fs[i] = o == -2 ? 0 : o < 0 ? 2 : 1;
          ps[i] = src + (o < 0 ? 0 : o + so);
        }
        const bool b1 = pt + NPC < W_ST / 16;
        for (int kb = 0; kb < nkb; ++kb, ++gb) {
          if (kb + kPfD < nkb) {  // block kb + kPfD's weights and rows into L2 now (P4812's lines)
            const int kp = kb + kPfD;
            if (pt < 60) {  // the 4 group rows' 1792 contiguous bytes each: 15 lines from the line holding the first
              const int qr = pt / 15, ln = pt - qr * 15;
              const uintptr_t g0 = reinterpret_cast<uintptr_t>(wb + size_t(4 * kp + qr) * kStride);
              l2pf(reinterpret_cast<const void*>((g0 & ~uintptr_t(127)) + 128 * uintptr_t(ln)));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)  // the rows' 128 bytes of block kb + kPfD (rows pt, pt + NPC)
              if (fs[i] == 1 && pt + NPC * i < 16 * nm) {
                const uint8_t* rp = ps[i] - so + kp * 128;
                l2pf(rp);
                if constexpr (UP) l2pf(rp + 127);
              }
          }
          const uint32_t* wk = wb + size_t(4 * kb) * kStride + pt * 4;
#pragma unroll 1
          for (int qq = 0; qq < 4; ++qq, ++kbg) {
            FQ8P(const long long pe0_ = clock64());
            if (kbg >= ST) latent::mb_wait(&empty[b], ph);
            FQ8P(pacc_[8] += clock64() - pe0_);
            unsigned char* sb = smem + b * STAGE;
            const uint32_t* wq = wk + size_t(qq) * kStride;  // group row 4 kb + qq of the 4 pairs: 112 pieces of 16 B
            cp16(sb + A_ST + pt * 16, wq, true);
            if (b1) cp16(sb + A_ST + (pt + NPC) * 16, wq + NPC * 4, true);
            const int ko = kb * 128 + qq * 32;
            if (!UP && tma) {  // P4831: the 128 rows from the item's first member row (past the range: zeros; past the
              // item: the next rows — computed, never stored)
              if (pt == 0) mb_expect(&full[b], A_ST), tma2d(sb, &tmx, ko, q.it.y - mr.x, &full[b]);
            } else {
#pragma unroll
              for (int i = 0; i < 3; ++i)
                if (fa[i]) cp16(sb + da[i], pa[i] + ko, fa[i] == 1);
            }
            if (qq == 0) {  // the block's scales (entry gb % 2: block gb − 2 is consumed — its last stage waited above)
#pragma unroll
              for (int i = 0; i < 2; ++i)
                if (fs[i]) fq8::cp4(smem + O_S + (gb & 1) * R * 4 + (pt + NPC * i) * 4, ps[i] + 4 * kb, fs[i] == 1);
            }
            latent::cp_arrive(&full[b]);
            if (++b == ST) {
              b = 0;
              if (kbg >= 2 * ST - 1) ph ^= 1u;
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&mempty[s]);  // (the entry's reads done)
    }
    cp_wait<0>();
#ifdef M5F_MOE_PROF
    if (pt == 0) {
      atomicAdd(&g_fq8tp[UP][8], pacc_[8]);
      atomicAdd(&g_fq8tp[UP][9], (unsigned long long)(clock64() - tk0_)), atomicAdd(&g_fq8tp[UP][10], 1ull);
    }
#endif
    return;
  }
  if (warp >= NC / 32) {  // ================= epilogue =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RE));
    const int ew = warp - NC / 32, k8 = lane >> 3, p8 = lane & 7;
    constexpr float c8 = fitq::c8<K2>();
    const float* acc = reinterpret_cast<const float*>(smem + O_ACC);
    int2* mt = reinterpret_cast<int2*>(smem + O_MT);  // a tile's rows: pair (−1: no member), S (fp32 bits)
    const int et_ = tid - NC;                         // (0 … 127: the row this thread prepares)
    for (int n = 0;; ++n) {
      FQ8P(const long long e0_ = clock64());
      latent::mb_wait(afull, uint32_t(n & 1));
      FQ8P(const long long e1_ = clock64());
      FQ8P(pacc_[6] += e1_ - e0_);
      const TQ q = *et;
      if (q.t < 0) break;
      const int4 it = q.it;
      const int nb = q.nb, ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128, col = nb * 128;
      // the column block's constants for the lane's 16 columns col + 16 p8 …: f (fp32), σ_out1 / σ_in2 or σ_out2
      // (k1: ±kHad of σ_out1 (up) or σ_out2 (down); k2: ±1 of σ_in2 (up))
      float f[16], k1[16], k2[UP ? 16 : 1];
      {
        const float* fp = (UP ? a.f1 + q.x.w : a.f2 + size_t(it.x) * kLat) + col + 16 * p8;
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) {
          const float4 fv = *reinterpret_cast<const float4*>(fp + 4 * qd);
          f[4 * qd] = fv.x, f[4 * qd + 1] = fv.y, f[4 * qd + 2] = fv.z, f[4 * qd + 3] = fv.w;
        }
        uint4 s1[2], s2[2];
        const half* sp = UP ? a.suh2 + q.x.w + col + 16 * p8 : a.svh2 + size_t(it.x) * kLat + col + 16 * p8;
        s2[0] = *reinterpret_cast<const uint4*>(sp), s2[1] = *reinterpret_cast<const uint4*>(sp + 8);
        if constexpr (UP) {
          const half* sq = a.svh1 + q.x.w + col + 16 * p8;
          s1[0] = *reinterpret_cast<const uint4*>(sq), s1[1] = *reinterpret_cast<const uint4*>(sq + 8);
#pragma unroll
          for (int e = 0; e < 16; ++e) k1[e] = sgkf(hbits(s1, e)), k2[e] = sg1f(hbits(s2, e));
        } else {
#pragma unroll
          for (int e = 0; e < 16; ++e) k1[e] = sgkf(hbits(s2, e));
        }
      }
      {  // row et_'s member pair and S, once a tile (the passes below read them here)
        int m = et_ < it.z ? it.y + et_ : -1;
        if (m < mr.x || m >= mr.y) m = -1;
        const int pr = m >= 0 ? a.members[m] : -1;
        float S = 0.f;
        if constexpr (UP) {
          if (m >= 0) S = *reinterpret_cast<const float*>(x8 + size_t(pr / kTK) * kT8Row + kT8SS);
        } else if (m >= 0) {  // k_q8's butterfly over the row's c (lane j block j; past n_e +0): every lane's value is
          // the pairwise tree of the 32 (v_i + v_(i xor d), d = 1, 2, … 16; fp32 add commutes) — summed here alike
          float v[32];
          const float4* cp = reinterpret_cast<const float4*>(d8 + size_t(m - mr.x) * kD8Row + kD8C);
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float4 c4 = 4 * jj < nkb ? cp[jj] : make_float4(0.f, 0.f, 0.f, 0.f);
            v[4 * jj] = c4.x, v[4 * jj + 1] = c4.y, v[4 * jj + 2] = c4.z, v[4 * jj + 3] = c4.w;
          }
#pragma unroll
          for (int jj = 0; jj < 32; ++jj)
            if (jj >= nkb) v[jj] = 0.f;
#pragma unroll
          for (int d = 1; d < 32; d <<= 1)
#pragma unroll
            for (int i = 0; i < 32; i += 2 * d) v[i] = __fadd_rn(v[i], v[i + d]);
          S = v[0];
        }
        mt[et_] = make_int2(pr, __float_as_int(S));
      }
      latent::bar_sync(3, NE);  // the tile's rows (every epilogue thread: its last tile's passes are done)
      // rows r0 + 4 ew + k: lanes 8 k … 8 k + 7 (row without a member: computed, not stored)
      for (int r0 = 0; r0 < it.z; r0 += 16) {
        const int row = r0 + 4 * ew + k8;
        const int2 md = mt[row];
        const int pr = md.x, m = pr >= 0 ? it.y + row : -1;
        const float S = __int_as_float(md.y);
        float v[16];
#pragma unroll
        for (int qd = 0; qd < 4; ++qd) {
          const float4 qv = *reinterpret_cast<const float4*>(acc + acc_at(row, 16 * p8 + 4 * qd));
          v[4 * qd] = __fmaf_rn(-c8, S, qv.x), v[4 * qd + 1] = __fmaf_rn(-c8, S, qv.y);
          v[4 * qd + 2] = __fmaf_rn(-c8, S, qv.z), v[4 * qd + 3] = __fmaf_rn(-c8, S, qv.w);
        }
#pragma unroll
        for (int e = 0; e < 16; ++e) v[e] = __fmul_rn(v[e], f[e]);
        fwht16x8f(v, p8);
        if constexpr (UP) {
#pragma unroll
          for (int e = 0; e < 16; ++e) v[e] = __fmul_rn(act_crelu2(__fmul_rn(v[e], k1[e])), k2[e]);
          fwht16x8f(v, p8);
          float xq[16];
#pragma unroll
          for (int e = 0; e < 16; e += 2) {  // fp16(v · 2^-3.5) — the A16 xd row's values (pack_h4)
            const float2 hf = __half22float2(__floats2half2_rn(__fmul_rn(v[e], kHad), __fmul_rn(v[e + 1], kHad)));
            xq[e] = hf.x, xq[e + 1] = hf.y;
          }
          float sc;
          int sa;
          const uint4 qb = quant8x16(xq, sc, sa);
          if (m >= 0) {
            uint8_t* rowp = d8 + size_t(m - mr.x) * kD8Row;
            *reinterpret_cast<uint4*>(rowp + nb * 128 + 16 * p8) = qb;
            if (p8 == 0) {
              reinterpret_cast<float*>(rowp + kD8S)[nb] = sc;
              reinterpret_cast<float*>(rowp + kD8C)[nb] = __fmaf_rn(sc, float(sa), 0.f);
            }
          }
        } else {
#pragma unroll
          for (int e = 0; e < 16; ++e) v[e] = __fmul_rn(v[e], k1[e]);
          if (m >= 0) {
            st16(a.y + size_t(pr) * kLat + col + 16 * p8, v);
          }
        }
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(aempty);  // (release: the warp's reads of the totals and the slot before it)
      FQ8P(pacc_[7] += clock64() - e1_);
    }
#ifdef M5F_MOE_PROF
    if (lane == 0) atomicAdd(&g_fq8tp[UP][6], pacc_[6]), atomicAdd(&g_fq8tp[UP][7], pacc_[7]);
#endif
    pdl_trigger();
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const fitq::FLane<K2> L(lane);
  int b = 0, gb = 0, ntd = 0;
  uint32_t ph = 0;
  unsigned long long wfull = 0, waem = 0, wfst = 0;  // (M5F_MOE_PROF only)
  FQ8P(unsigned long long pn_[3][4] = {});
  for (int seq = 0;; ++seq) {
    const int s = seq & 1;
    FQ8P(const long long ct0_ = clock64());
    latent::mb_wait(&tfull[s], (seq >> 1) & 1);
    FQ8P(pacc_[0] += clock64() - ct0_);
    const TQ q = tq[s];
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&tempty[s]);
    if (q.t < 0) break;
    if (q.it.z == 0) continue;
    const int ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128, nm = (q.it.z + 15) >> 4;
    FQ8P(const long long cl0_ = clock64());
    FQ8P(const unsigned long long wf0_ = wfull);
    switch ((nm + 1) >> 1) {  // the item's row-tile pairs: the block's code without branches
      case 1: fq8t_loop<1>(nkb, smem, full, empty, aempty, b, ph, gb, ntd, warp, lane, L, wfull, waem, wfst); break;
      case 2: fq8t_loop<2>(nkb, smem, full, empty, aempty, b, ph, gb, ntd, warp, lane, L, wfull, waem, wfst); break;
      case 3: fq8t_loop<3>(nkb, smem, full, empty, aempty, b, ph, gb, ntd, warp, lane, L, wfull, waem, wfst); break;
      default: fq8t_loop<4>(nkb, smem, full, empty, aempty, b, ph, gb, ntd, warp, lane, L, wfull, waem, wfst); break;
    }
    FQ8P(pacc_[1] += clock64() - cl0_);
    FQ8P(const int npr_ = min((nm + 1) >> 1, 4) - 1);
    FQ8P(pn_[0][npr_] += clock64() - cl0_);
    FQ8P(pn_[1][npr_] += wfull - wf0_);
    FQ8P(pn_[2][npr_] += 1);
    FQ8P(pacc_[4] += 1);
    FQ8P(pacc_[5] += nm);
    if (tid == 0) *et = q;  // (the epilogue's last tile is done: this tile's first split end waited for it)
    __syncwarp();
    if (lane == 0) latent::mb_arrive(afull);  // (release: the warp's totals before it)
    ++ntd;
  }
  // no tiles left: after the epilogue's last tile, the end mark
  FQ8P(const long long d0_ = clock64());
  if (ntd > 0) latent::mb_wait(aempty, uint32_t((ntd - 1) & 1));
  FQ8P(pacc_[11] += clock64() - d0_);
  if (tid == 0) {
    TQ d = {};
    d.t = -1;
    *et = d;
  }
  __syncwarp();
  if (lane == 0) latent::mb_arrive(afull);
#ifdef M5F_MOE_PROF
  pacc_[2] = wfull, pacc_[3] = waem, pacc_[12] = wfst;
  if (lane == 0)
    for (int k : {0, 1, 2, 3, 4, 5, 11, 12}) atomicAdd(&g_fq8tp[UP][k], pacc_[k]);
  if (lane == 0)
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 4; ++k) atomicAdd(&g_fq8tn[UP][i][k], pn_[i][k]);
#endif
  pdl_trigger();
}

// ---- P4843 moe_fqr: row-owner warps on decoded weights in shared memory (moe_fqr.cuh) ------------------------------
#include "kernels/moe/moe_fqr.cuh"
#ifdef M5F_MOE_PROF
constexpr int FQR_PSM = fqr::PSM;  // (the profiling build's counters past SMEM)
#else
constexpr int FQR_PSM = 0;
#endif

// ---- combine: CTA = a row, thread = 4 columns: fma chain over the 10 slots in slot order from 0 (Nano k_combine) -----
// (waits for the down; no early trigger: the model's next launch sees a finished kernel). YB (P4845 moe_y_bf16): y bf16
// and the official deterministic finalize (FlashInfer moe_unpermute): slot 0 an fp32 multiply, the later slots fp32 fma
// in slot order, one rounding — a skipped slot 0 (id outside [0, 512)) leaves +0 for the fma of the next, as there
template <class OutT, bool YB>
__global__ void __launch_bounds__(kLat / 4) k_comb(const void* __restrict__ y, const int* __restrict__ ids,
                                                   const float* __restrict__ w, OutT* __restrict__ out, int ld) {
  pdl_wait();
  const int t = blockIdx.x, c = 4 * threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kTK; ++k) {
    const int e = ids[size_t(t) * kTK + k];
    if (e < 0 || e >= kNE) continue;  // left out of the plan: no output
    const float wk = w[size_t(t) * kTK + k];
    float d[4];
    if constexpr (YB) load4(static_cast<const bf16*>(y) + (size_t(t) * kTK + k) * kLat + c, d);
    else load4(static_cast<const float*>(y) + (size_t(t) * kTK + k) * kLat + c, d);
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] = comb_step(YB, k, wk, d[q], acc[q]);
  }
  st4(out + size_t(t) * ld + c, acc);
}

// ---- pack, W' (DSV4.1) ---------------------------------------------------------------------------------------------
// one matrix's stored tiles (uint32 view of the int16 trellis [Kt][Nt][kW]) → Grp groups [Kt/KT kg][Nt/2 np][kGW]
template <int K2>
__global__ void __launch_bounds__(256) k_pack(int Kt, int Nt, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, kW = GG::TL::kW;
  const int NP = Nt / 2;
  const size_t n = size_t(Kt) * Nt * kW;
  for (size_t q = size_t(blockIdx.x) * 256 + threadIdx.x; q < n; q += size_t(gridDim.x) * 256) {
    const int i = int(q % kW), m = int((q / kW) % 2), kk = int((q / (2 * kW)) % KT);
    const size_t gi = q / (size_t(2) * kW * KT);
    const int kg = int(gi / NP), np = int(gi % NP);
    dst[gi * GG::kGW + GG::pos(kk, m, i)] = src[(size_t(kg * KT + kk) * Nt + 2 * np + m) * kW + i];
  }
}
// W' of one packed matrix: warp = one group, tile (kk, m) → k tile kg·KT + kk, column tile 2 np + m; out [16 Kt][16 Nt]
template <int K2>
__global__ void __launch_bounds__(256) k_wprime(const uint32_t* __restrict__ buf, int Kt, int Nt, half* __restrict__ out) {
  using GG = G<K2>;
  const int NP = Nt / 2, ngrp = (Kt / GG::KT) * NP;
  const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gi >= ngrp) return;
  const GW<K2> v = GG::load(buf + size_t(gi) * GG::kGW, lane);
  const int kg = gi / NP, j = gi % NP, ld = 16 * Nt;
  const int r = 2 * (lane & 3), c = lane >> 2;
#pragma unroll
  for (int kk = 0; kk < GG::KT; ++kk)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      uint32_t b0[2], b1[2];
      GG::dec(v, kk, m, lane, b0, b1);
      half* o = out + size_t(kg * GG::KT + kk) * 16 * ld + (2 * j + m) * 16;
      const uint32_t q4[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 hh = *reinterpret_cast<const half2*>(&q4[q]);
        const int rr = r + (q & 1) * 8, cc = c + (q >> 1) * 8;
        o[size_t(rr) * ld + cc] = __low2half(hh);
        o[size_t(rr + 1) * ld + cc] = __high2half(hh);
      }
    }
}

// ---- host helpers ----------------------------------------------------------------------------------------------------
// P4831: the down's operand rows of a member range as a 2-D u8 tensor (xd's memory: rows of kD8Row bytes, the int8
// bytes first), rows = the range's members, box 32 B × 128 rows, 32-byte swizzle; false: the driver refused it
bool xd_map(CUtensorMap* m, const void* xd, int rows) {
  static void* fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
      fn = nullptr;
    if (!fn) return false;
  }
  using Enc = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                           const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                           CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  const cuuint64_t dims[2] = {cuuint64_t(kNi), cuuint64_t(std::max(rows, 1))}, strides[1] = {cuuint64_t(kD8Row)};
  const cuuint32_t box[2] = {32, cuuint32_t(fq8t::R)}, es[2] = {1, 1};
  return reinterpret_cast<Enc>(fn)(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(xd), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{g, b, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}
template <class F>
void host_k2(int k2, F&& f) {
  if (k2 == 5) f(std::integral_constant<int, 5>{});
  else if (k2 == 6) f(std::integral_constant<int, 6>{});
  else if (k2 == 7) f(std::integral_constant<int, 7>{});
  else if (k2 == 8) f(std::integral_constant<int, 8>{});
  else if (k2 == kMoeFq3p5) f(std::integral_constant<int, kMoeFq3p5>{});
  else f(std::integral_constant<int, 10>{});
}

}  // namespace

struct MoeExperts {
  uint32_t* w1 = nullptr;  // packed w1 of the 512 experts back to back (offsets in et)
  uint32_t* w2 = nullptr;
  uint4* et = nullptr;     // [512] the experts' entries on the device (ExpArgs)
  half *suh1 = nullptr, *svh1 = nullptr, *suh2 = nullptr, *svh2 = nullptr;
  float *f1 = nullptr, *f2 = nullptr;  // FITQ layers: fl(s_row · unit) of w1 [Σ n] / w2 [512][1536] (else null)
  std::vector<uint4> ht;   // the entries on the host
  size_t nsum = 0;         // Σ n_e (svh1 / suh2 lengths)
  int ncb = 0;             // the up's column blocks: ⌈max n_e / 256⌉ (its grid)
  size_t bytes = 0;
};

struct MoeScratch {
  int max_rows = 0, xr = 0;
  int* members = nullptr;  // [P]
  int* hist = nullptr;     // [kPlanPC][512]
  int4* items = nullptr;   // [P + 512]
  int* info = nullptr;     // [4]
  half* xh = nullptr;      // [xr][1536]
  half* xd = nullptr;      // [xr][3584]
  void* y = nullptr;       // [P][1536] fp32, or bf16 (P4845 on at the scratch's making: yb 2)
  int yb = 4;              // y's bytes an element
  int* rw = nullptr;       // P2985: the ranges' item windows [nmax + 1] (info + 4: one allocation)
  int nmax = 0;            // member ranges of the largest call
  uint8_t* q8 = nullptr;   // FITQ A8 dec kind (made when moe_fitq_a8 is on at moe_scratch): [xr][kQ8Row]
  int* toff = nullptr;     // FITQ A8 prompt kind (k_tiles): the up's tile offsets [items + 1], tiles [items · kNi/128],
  int* tl = nullptr;       //   the k_fq8 launches' counters [2 nmax]
  int* ctr = nullptr;
  int* cctr = nullptr;     // P4902: the dec kind's combine counters [kMoeDecMax][kLat / 256] (0 between calls)
  // moe_scratch_ext (model.cc P4821's prompt arena): xh / xd / y of a decode-kind call in these (own, kMoeDecMax rows),
  // a prompt call's in the caller's memory while moe_scratch_ext set it
  bool ext = false;
  half *oxh = nullptr, *oxd = nullptr;
  void* oy = nullptr;
};

// ---------------------------------------------------------------------------------------------------------- weights
namespace {
int k2_of(const MoeExperts* E, int e, bool down) { return int(down ? (E->ht[e].z >> 8) & 0xffu : E->ht[e].z & 0xffu); }
}  // namespace

MoeExperts* moe_alloc(const int* k2_w1, const int* k2_w2, const int* n) {
  auto* E = new MoeExperts;
  E->ht.resize(kNE);
  size_t o1 = 0, o2 = 0, vo = 0;
  int nmax = 0;
  for (int e = 0; e < kNE; ++e) {
    if (!moe_k2_any(k2_w1[e]) || !moe_k2_any(k2_w2[e]))
      qlog::fail("moe", "expert %d: widths w1 0x%x / w2 0x%x — the expert kernels take EXL3 K 2.5 / 3 / 3.5 / 4 / 5 "
                 "(2·K) or FITQ fq3p5 (0x87)", e, k2_w1[e], k2_w2[e]);
    if (moe_k2_fitq(k2_w1[e]) != moe_k2_fitq(k2_w1[0]) || moe_k2_fitq(k2_w2[e]) != moe_k2_fitq(k2_w1[0]))
      qlog::fail("moe", "expert %d: EXL3 and FITQ widths in one layer", e);
    const int ne = n ? n[e] : kNi;
    if (!moe_hidden_rank_ok(ne))
      qlog::fail("moe", "expert %d: hidden %d a rank — the expert kernels take a multiple of 128 in %d … %d", e, ne,
                 kMoeHiddenMin / 2, kMoeHiddenR);
    E->ht[e] = make_uint4(uint32_t(o1), uint32_t(o2), uint32_t(k2_w1[e]) | uint32_t(k2_w2[e]) << 8 | uint32_t(ne) << 16,
                          uint32_t(vo));
    o1 += moe_q_words(k2_w1[e], ne), o2 += moe_q_words(k2_w2[e], ne), vo += size_t(ne);
    nmax = std::max(nmax, ne);
  }
  if (o1 > size_t(UINT32_MAX) || o2 > size_t(UINT32_MAX)) qlog::fail("moe", "offsets past 32 bits");
  E->nsum = vo, E->ncb = cdiv(nmax, 256);
  CUDA_CHECK(cudaMalloc(&E->w1, o1 * 4));
  CUDA_CHECK(cudaMalloc(&E->w2, o2 * 4));
  CUDA_CHECK(cudaMalloc(&E->et, kNE * sizeof(uint4)));
  CUDA_CHECK(cudaMemcpy(E->et, E->ht.data(), kNE * sizeof(uint4), cudaMemcpyHostToDevice));
  const size_t nl = size_t(kNE) * kLat * 2, nh = vo * 2;
  CUDA_CHECK(cudaMalloc(&E->suh1, nl));
  CUDA_CHECK(cudaMalloc(&E->svh1, nh));
  CUDA_CHECK(cudaMalloc(&E->suh2, nh));
  CUDA_CHECK(cudaMalloc(&E->svh2, nl));
  E->bytes = (o1 + o2) * 4 + kNE * sizeof(uint4) + 2 * (nl + nh);
  if (moe_k2_fitq(k2_w1[0])) {
    CUDA_CHECK(cudaMalloc(&E->f1, vo * 4));
    CUDA_CHECK(cudaMalloc(&E->f2, size_t(kNE) * kLat * 4));
    E->bytes += vo * 4 + size_t(kNE) * kLat * 4;
  }
  return E;
}

void moe_pack_expert(MoeExperts* E, int e, const int16_t* w1, const int16_t* w2, cudaStream_t s) {
  if (e < 0 || e >= kNE) qlog::fail("moe", "pack: expert %d", e);
  auto one = [&](int k2, int Kt, int Nt, const int16_t* src, uint32_t* dst) {
    host_k2(k2, [&](auto k) {
      k_pack<decltype(k)::value><<<512, 256, 0, s>>>(Kt, Nt, reinterpret_cast<const uint32_t*>(src), dst);
    });
    CUDA_CHECK(cudaGetLastError());
  };
  const int nt = moe_hidden(E, e) / 16;
  one(k2_of(E, e, false), kLat / 16, nt, w1, E->w1 + E->ht[e].x);
  one(k2_of(E, e, true), nt, kLat / 16, w2, E->w2 + E->ht[e].y);
}

void moe_set_vectors(MoeExperts* E, const half* suh1, const half* svh1, const half* suh2, const half* svh2) {
  const size_t nl = size_t(kNE) * kLat * 2, nh = E->nsum * 2;
  CUDA_CHECK(cudaMemcpy(E->suh1, suh1, nl, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(E->svh1, svh1, nh, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(E->suh2, suh2, nh, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(E->svh2, svh2, nl, cudaMemcpyDefault));
}

void moe_set_fitq(MoeExperts* E, const half* sin1, const float* srow1, const float* unit1, const half* sout1,
                  const half* sin2, const float* srow2, const float* unit2, const half* sout2) {
  if (!E->f1) qlog::fail("moe", "moe_set_fitq on a layer without FITQ widths");
  moe_set_vectors(E, sin1, sout1, sin2, sout2);
  const size_t nl = size_t(kNE) * kLat;
  std::vector<float> r1(E->nsum), r2(nl), u1(kNE), u2(kNE);
  CUDA_CHECK(cudaMemcpy(r1.data(), srow1, E->nsum * 4, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(r2.data(), srow2, nl * 4, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(u1.data(), unit1, kNE * 4, cudaMemcpyDefault));
  CUDA_CHECK(cudaMemcpy(u2.data(), unit2, kNE * 4, cudaMemcpyDefault));
  for (int e = 0; e < kNE; ++e) {  // f = fl(s_row · unit): one fp32 rounding (IEEE: the same value on the device)
    const size_t o = E->ht[e].w, ne = size_t(moe_hidden(E, e));
    for (size_t i = 0; i < ne; ++i) r1[o + i] = r1[o + i] * u1[e];
    for (int i = 0; i < kLat; ++i) r2[size_t(e) * kLat + i] = r2[size_t(e) * kLat + i] * u2[e];
  }
  CUDA_CHECK(cudaMemcpy(E->f1, r1.data(), E->nsum * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(E->f2, r2.data(), nl * 4, cudaMemcpyHostToDevice));
}

size_t moe_expert_bytes(const MoeExperts* E) { return E ? E->bytes : 0; }

void moe_free(MoeExperts* E) {
  if (!E) return;
  cudaFree(E->w1), cudaFree(E->w2), cudaFree(E->et);
  cudaFree(E->suh1), cudaFree(E->svh1), cudaFree(E->suh2), cudaFree(E->svh2);
  if (E->f1) cudaFree(E->f1), cudaFree(E->f2);
  delete E;
}

int moe_k2(const MoeExperts* E, int e, bool down) { return k2_of(E, e, down); }
int moe_hidden(const MoeExperts* E, int e) { return int(E->ht[e].z >> 16); }
size_t moe_hidden_sum(const MoeExperts* E) { return E->nsum; }

void moe_wprime(const MoeExperts* E, int e, bool down, half* out, cudaStream_t s) {
  if (e < 0 || e >= kNE) qlog::fail("moe", "wprime: expert %d", e);
  const int nt = moe_hidden(E, e) / 16;
  const int Kt = down ? nt : kLat / 16, Nt = down ? kLat / 16 : nt;
  const uint32_t* buf = down ? E->w2 + E->ht[e].y : E->w1 + E->ht[e].x;
  host_k2(k2_of(E, e, down), [&](auto k) {
    constexpr int K2 = decltype(k)::value;
    const int ngrp = (Kt / G<K2>::KT) * (Nt / 2);
    k_wprime<K2><<<cdiv(ngrp, 8), 256, 0, s>>>(buf, Kt, Nt, out);
  });
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------- scratch
namespace {
bool g_fitq_a8 = false;     // moe_fitq_a8 (the model's server.fitq_act)
bool g_fitq_a8_pf = false;  // moe_fitq_a8_prefill (server.fitq_act "a8_prefill"): prompt chunks only
}  // namespace
void moe_fitq_a8(bool on) { g_fitq_a8 = on; }
// (P4863 fitq_dec_a8: the dec kind's A8 scratch also when the patch is on at the scratch's making)
bool dec_a8_any() { return g_fitq_a8 || patch::on(patch::fitq_dec_a8); }
// P4845 moe_y_bf16 (read when the scratch is made): y's bytes an element — bf16 2 (a call with P4845 off over such a
// scratch fails: the fp32 form needs twice the bytes), fp32 4 (either form at a call)
static size_t y_bytes() { return patch::on(patch::moe_y_bf16) ? 2 : 4; }
void moe_fitq_a8_prefill(bool on) { g_fitq_a8_pf = on; }
namespace {
// xh / xd rows: every member of a dec call (≤ 10 × 128: its up and down read them in one launch each); a prompt chunk's
// in member ranges of ≤ kXRange
// P2991 moe_pf_xr16k (read when the scratch is made): ranges of ≤ 16384 members (xh / xd twice the rows); off at a call
// over such a scratch: ranges of ≤ kXRange in its first rows
int xr_cap() { return patch::on(patch::moe_pf_xr16k) ? 2 * kXRange : kXRange; }
int x_rows(int max_rows, int cap) { return std::max(kTK * std::min(max_rows, kMoeDecMax), std::min(kTK * max_rows, cap)); }
// P4981 pf_lane_fit (read when the scratch is made, with P2991): a scratch whose rows pass a whole number k of P2991's
// ranges by at most kXFit members (a LAST step's 8,192 + 1 … 64 rows: 10 members a row) holds ⌈10 · max_rows / k⌉
// members a range — k ranges at such a step, not k + 1 (82,240 members at 8,224 rows: 5 × 16,448, not 6 × ~13,707);
// at most 1,280 more xh / xd rows (12.5 MiB); ranges are an integer partition: same bits
constexpr int kXFit = 1280;
int x_rows(int max_rows) {
  const int cap = xr_cap(), P = kTK * max_rows;
  if (cap == 2 * kXRange && patch::on(patch::pf_lane_fit) && P > cap) {
    const int k = P / cap;
    if (P - k * cap <= kXFit) return x_rows(max_rows, (cdiv(P, k) + 63) / 64 * 64);
  }
  return x_rows(max_rows, cap);
}
// the member range a prompt chunk's call takes (P2991: the scratch's; off: kXRange; P4981 off: at most P2991's)
int x_call(const MoeScratch* sc) {
  if (!patch::on(patch::moe_pf_xr16k)) return std::min(sc->xr, kXRange);
  return patch::on(patch::pf_lane_fit) ? sc->xr : std::min(sc->xr, 2 * kXRange);
}
int max_items(int M, bool dec) {  // ≥ Σ_e ⌈count_e / R⌉ (launch grids; CTAs past info[0] return)
  const int P = M * kTK, R = dec ? kRowsDec : kRowsPf;
  return std::min(P, P / R + std::min(P, kNE));
}
int max_ranges(int max_rows) { return cdiv(kTK * max_rows, x_rows(max_rows, kXRange)); }  // (P2985's window table; the most at either range size)
size_t tile_bytes(int max_rows) {  // k_tiles' table and the k_fq8 counters (MoeScratch toff / tl / ctr)
  const size_t ni = size_t(max_items(max_rows, false));
  return (ni + 1 + ni * (kNi / 128) + 2 * size_t(max_ranges(max_rows))) * 4;
}
int g_nsm = 0;  // SMs (the persistent grids; moe_scratch)
void pfs_attr();  // (P2987: below)
}  // namespace

size_t moe_scratch_bytes(int max_rows) {
  const size_t P = size_t(max_rows) * kTK, X = size_t(x_rows(max_rows));
  return P * 4 + size_t(kMoeDecMax) * (kLat / 256) * 4 + size_t(kPlanPC) * kNE * 4 + (P + kNE) * sizeof(int4) + 16 + size_t(max_ranges(max_rows) + 1) * 4 +
         X * (kLat + kNi) * 2 + P * kLat * y_bytes() + (dec_a8_any() ? X * kQ8Row : 0) + tile_bytes(max_rows);
}
// moe_scratch_ext: xh, xd, y of a scratch for max_rows rows at 256-byte offsets in one block — off[3], → its bytes
size_t moe_scratch_ext_bytes(int max_rows, size_t* off) {
  const size_t X = size_t(x_rows(max_rows)), P = size_t(max_rows) * kTK, a = 255;
  off[0] = 0, off[1] = (X * kLat * 2 + a) & ~a, off[2] = off[1] + ((X * kNi * 2 + a) & ~a);
  return off[2] + ((P * kLat * y_bytes() + a) & ~a);
}
MoeScratch* moe_scratch(int max_rows, bool ext) {
  if (max_rows < 1) qlog::fail("moe", "scratch for %d rows", max_rows);
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  s->xr = x_rows(max_rows);
  pfs_attr();  // P2987's down: 48 KiB of dynamic shared memory; the A8 prompt kind's k_fq8 88 KiB
  if (!g_nsm) {
    int dv = 0;
    CUDA_CHECK(cudaGetDevice(&dv));
    CUDA_CHECK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dv));
  }
  const size_t P = size_t(max_rows) * kTK;
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->cctr, size_t(kMoeDecMax) * (kLat / 256) * 4));
  CUDA_CHECK(cudaMemset(s->cctr, 0, size_t(kMoeDecMax) * (kLat / 256) * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(kPlanPC) * kNE * 4));
  CUDA_CHECK(cudaMalloc(&s->items, (P + kNE) * sizeof(int4)));
  s->nmax = max_ranges(max_rows);
  CUDA_CHECK(cudaMalloc(&s->info, 16 + size_t(s->nmax + 1) * 4));  // info [4] + P2985's rw [nmax + 1]
  s->rw = s->info + 4;
  // (ext: the own xh / xd / y at a decode-kind call's size — its members ≤ kTK · kMoeDecMax rows of each)
  const size_t xo = ext ? size_t(kTK) * std::min(max_rows, kMoeDecMax) : size_t(s->xr);
  const size_t po = ext ? size_t(kTK) * std::min(max_rows, kMoeDecMax) : P;
  CUDA_CHECK(cudaMalloc(&s->xh, xo * kLat * 2));
  CUDA_CHECK(cudaMalloc(&s->xd, xo * kNi * 2));
  s->yb = int(y_bytes());
  CUDA_CHECK(cudaMalloc(&s->y, po * kLat * s->yb));
  s->ext = ext, s->oxh = s->xh, s->oxd = s->xd, s->oy = s->y;
  if (dec_a8_any()) CUDA_CHECK(cudaMalloc(&s->q8, size_t(s->xr) * kQ8Row));  // (the dec kind's A8; prompt: xh / xd)
  {
    const size_t ni = size_t(max_items(max_rows, false));
    CUDA_CHECK(cudaMalloc(&s->toff, tile_bytes(max_rows)));
    s->tl = s->toff + ni + 1, s->ctr = s->tl + ni * (kNi / 128);
  }
  return s;
}
void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->members), cudaFree(s->hist), cudaFree(s->items), cudaFree(s->info), cudaFree(s->cctr);
  cudaFree(s->oxh), cudaFree(s->oxd), cudaFree(s->oy);  // (the own ones: moe_scratch_ext's are the caller's)
  if (s->q8) cudaFree(s->q8);
  cudaFree(s->toff);
  delete s;
}
void moe_scratch_ext(MoeScratch* s, void* base) {
  if (!s->ext) qlog::fail("moe", "moe_scratch_ext: a scratch made without ext");
  if (!base) {
    s->xh = s->oxh, s->xd = s->oxd, s->y = s->oy;
    return;
  }
  size_t off[3];
  moe_scratch_ext_bytes(s->max_rows, off);
  uint8_t* b = static_cast<uint8_t*>(base);
  s->xh = reinterpret_cast<half*>(b + off[0]), s->xd = reinterpret_cast<half*>(b + off[1]), s->y = b + off[2];
}
MoeView moe_view(const MoeScratch* s) {
  return MoeView{s->members, s->items, s->info, s->xh, s->xd, s->y, s->xr, s->yb == 2 || patch::on(patch::moe_y_bf16)};
}
void moe_scratch_poison(MoeScratch* s, cudaStream_t st) {
  CUDA_CHECK(cudaMemsetAsync(s->xh, 0xff, size_t(s->xr) * kLat * 2, st));
  CUDA_CHECK(cudaMemsetAsync(s->xd, 0xff, size_t(s->xr) * kNi * 2, st));
  CUDA_CHECK(cudaMemsetAsync(s->y, 0xff, size_t(s->max_rows) * kTK * kLat * s->yb, st));
}

// ---------------------------------------------------------------------------------------------------------- calls
void moe_route(const float* logits, int ldl, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  if (M <= 0) return;
  if (ldl < kNE || ldl % 4) qlog::fail("moe", "route: ldl %d", ldl);
  if (pdl_more(M)) p380::launch(k_route<true>, dim3(cdiv(M, 4)), dim3(128), 0, s, logits, ldl, bias, M, ids, w);
  else k_route<false><<<cdiv(M, 4), 128, 0, s>>>(logits, ldl, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}
void moe_route_h(const float* lo, const float* hi, int ldh, const float* bias, int M, int* ids, float* w,
                 cudaStream_t s) {
  if (M <= 0) return;
  if (ldh < kNE / 2 || ldh % 4) qlog::fail("moe", "route_h: ldh %d", ldh);
  if (pdl_more(M)) p380::launch(k_route_h<true>, dim3(cdiv(M, 4)), dim3(128), 0, s, lo, hi, ldh, bias, M, ids, w);
  else k_route_h<false><<<cdiv(M, 4), 128, 0, s>>>(lo, hi, ldh, bias, M, ids, w);
  CUDA_CHECK(cudaGetLastError());
}
void moe_route_plan(const float* lo, const float* hi, int ld, const float* bias, int M, int* ids, float* w,
                    MoeScratch* sc, cudaStream_t s) {
  if (M <= 0) return;
  if (M > kMoeDecMax || M > sc->max_rows) qlog::fail("moe", "route_plan: %d rows (dec kind ≤ %d, scratch %d)", M, kMoeDecMax, sc->max_rows);
  if (ld % 4 || ld < (hi ? kNE / 2 : kNE)) qlog::fail("moe", "route_plan: ld %d", ld);
  const PlanOut<kRowsDec> o{sc->items, sc->info, sc->members};
  // (the dec plan's launch form: P380 dec_pdl — as moe_experts' plan_count / plan_place)
  if (patch::on(patch::dec_pdl)) {
    if (hi) launch(k_route_plan<true, true>, dim3(1), dim3(kNE), 0, s, lo, hi, ld, bias, M, ids, w, o);
    else launch(k_route_plan<true, false>, dim3(1), dim3(kNE), 0, s, lo, hi, ld, bias, M, ids, w, o);
  } else if (hi) {
    k_route_plan<false, true><<<1, kNE, 0, s>>>(lo, hi, ld, bias, M, ids, w, o);
  } else {
    k_route_plan<false, false><<<1, kNE, 0, s>>>(lo, hi, ld, bias, M, ids, w, o);
  }
  CUDA_CHECK(cudaGetLastError());
}

namespace {
int g_stages = 31;  // moe_test_stages (tests only): the launches a call issues
void pfs_attr() {  // P2987's down: 48 KiB dynamic + the static rows is past the default limit
  for (auto f : {k_pfs<false>, k_pfs<true>})
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfsSmem));
  for (auto f : {k_fq8<true>, k_fq8<false>})  // (the A8 prompt kind)
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, fq8::SMEM));
  for (auto f : {k_fq8t<true>, k_fq8t<false>})  // (P4813)
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, fq8t::SMEM));
  for (auto f : {k_fqr<true>, k_fqr<false>})  // (P4843)
    CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, fqr::SMEM + FQR_PSM));
}

template <class OutT>
void experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
             bool dec, OutT* part, int ld, cudaStream_t s, bool planned = false) {
  if (M <= 0) return;
  if (!E || !E->w1 || !E->w2) qlog::fail("moe", "layer not loaded");
  if (M > sc->max_rows) qlog::fail("moe", "%d rows > scratch %d", M, sc->max_rows);
  if (dec && M > kMoeDecMax) qlog::fail("moe", "decode kind: %d rows > %d", M, kMoeDecMax);
  if (ldz < kLat || ldz % 4 || ld < kLat || ld % 4) qlog::fail("moe", "experts: ldz %d, ld %d", ldz, ld);
  const int P = M * kTK;
  const int sg = g_stages;
  // moe_fitq_a8 (moe.h): a FITQ layer in A8 — the dec kind 16-row items (k_rot, k_q8, k_a8: the q8 rows), the prompt
  // kind 128-row items (k_rq8_t, k_tiles, k_fq8: token rows in xh's memory, member rows in xd's)
  const bool a8 = E->f1 && (g_fitq_a8 || (dec && patch::on(patch::fitq_dec_a8)) || (g_fitq_a8_pf && !dec));  // (a8_prefill: the prompt kind only)
  if (a8 && dec && !sc->q8) qlog::fail("moe", "fitq_act a8: the scratch was made before moe_fitq_a8(true)");
  if (a8 && !dec && size_t(M) * kT8Row > size_t(sc->xr) * kLat * 2)
    qlog::fail("moe", "fitq A8 prompt chunk: %d token rows do not fit xh (%d rows)", M, sc->xr);
  const bool fq128 = E->f1 && !dec;  // a FITQ layer's prompt chunk: 128-member items (k_fpf / A8 k_fq8)
  const bool fq16 = fq128 && !a8;
  // the plan (plain launches: they start after everything before them on s, the next kernel after them)
  if (planned && !dec) qlog::fail("moe", "experts: a planned call is the dec kind");
  if (!(sg & 1) || planned) {  // (P4900: moe_route_plan made it)
  } else if (dec && patch::on(patch::dec_pdl)) {  // P380 dec_pdl: the decode plan as programmatic dependents (the
    // same instructions after the entry; the launches before them no longer drain the stream first)
    launch(moe_common::plan_count<kNE, 1, true, true>, dim3(1), dim3(256), 0, s, ids, P, sc->hist);
    launch(moe_common::plan_place<kNE, kRowsDec, 1, true, PlanOut<kRowsDec>, true>, dim3(1), dim3(kNE), 0, s, ids, P,
           (const int*)sc->hist, PlanOut<kRowsDec>{sc->items, sc->info, sc->members});
  } else if (dec) {
    moe_common::plan_count<kNE, 1, true><<<1, 256, 0, s>>>(ids, P, sc->hist);
    moe_common::plan_place<kNE, kRowsDec, 1, true>
        <<<1, kNE, 0, s>>>(ids, P, sc->hist, PlanOut<kRowsDec>{sc->items, sc->info, sc->members});
  } else if (fq128) {  // a FITQ layer's prompt chunk: items of ≤ 128 members (k_fpf, A8 k_fq8)
    moe_common::plan_count<kNE, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(ids, P, sc->hist);
    moe_common::plan_place<kNE, kRowsF2, kPlanPC, true>
        <<<kPlanPC, kNE, 0, s>>>(ids, P, sc->hist, PlanOut<kRowsF2>{sc->items, sc->info, sc->members});
  } else {
    moe_common::plan_count<kNE, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(ids, P, sc->hist);
    moe_common::plan_place<kNE, kRowsPf, kPlanPC, true>
        <<<kPlanPC, kNE, 0, s>>>(ids, P, sc->hist, PlanOut<kRowsPf>{sc->items, sc->info, sc->members});
  }
  CUDA_CHECK(cudaGetLastError());
  ExpArgs a{};
  a.w1 = E->w1, a.w2 = E->w2, a.et = E->et;
  a.suh1 = E->suh1, a.svh1 = E->svh1, a.suh2 = E->suh2, a.svh2 = E->svh2;
  a.f1 = E->f1, a.f2 = E->f2;
  a.items = sc->items, a.info = sc->info, a.members = sc->members, a.ids = ids;
  const int ybf = patch::on(patch::moe_y_bf16) ? 1 : 0;  // P4845
  if (!ybf && sc->yb < 4) qlog::fail("moe", "experts: P4845 moe_y_bf16 off over a scratch made with it on (bf16 y)");
  a.xh = sc->xh, a.xd = sc->xd, a.y = YBuf{sc->y, ybf};
  a.pf = dec && patch::on(patch::moe_dec_l2pf) ? 1 : 0;
#if defined(M5F_MOE_PROF) || defined(M5F_FQR_KO)
  if (!dec) {  // (test builds) k_fqr's knockouts (M5F_FQR_KO, timing only)
    static const int ko = std::getenv("M5F_FQR_KO") ? std::atoi(std::getenv("M5F_FQR_KO")) : 0;
    a.pf = ko;
  }
#endif
  const int items = max_items(M, dec);
  bool comb_in_down = false;  // (P4902)
  // a FITQ layer's A16 prompt chunk: xh by token, rotated once before the member ranges (k_rot_t; the ranges' up reads
  // a member's token row) when the chunk's tokens fit xh's rows
  a.xtok = fq16 && M <= sc->xr;
  if (a.xtok && (sg & 2)) launch(k_rot_t, dim3(M), dim3(128), 0, s, z, ldz, a, M);
  if (a8 && dec) {  // P ≤ 1280 ≤ xr: one range
    const int2 mr = make_int2(0, P);
    if (sg & 2) launch(k_rot, dim3(P), dim3(128), 0, s, z, ldz, a, 0, P);
    if (sg & 4) {
      launch(k_q8<true>, dim3(P), dim3(128), 0, s, a, 0, P, sc->q8);
      launch(k_a8<true>, dim3(items, E->ncb), dim3(256), 0, s, a, mr, (const uint8_t*)sc->q8);
    }
    if (sg & 8) {
      launch(k_q8<false>, dim3(P), dim3(128), 0, s, a, 0, P, sc->q8);
      launch(k_a8<false>, dim3(items, kLat / 256), dim3(256), 0, s, a, mr, (const uint8_t*)sc->q8);
    }
  } else if (a8) {
    // the prompt kind: the token rows once, the tile table, then the member ranges (P2991's size, P2985's windows as
    // the A16 path), each range's up and down on persistent grids (a CTA an SM)
    if (sg & 2) launch(k_rq8_t, dim3(M), dim3(128), 0, s, z, ldz, a, M);
    const int xr = x_call(sc);  // (P2991, P4981)
    const int n = cdiv(P, xr);
    const bool win = n > 1 && n <= sc->nmax && patch::on(patch::moe_pf_win);
    if (n > sc->nmax) qlog::fail("moe", "A8 prompt chunk: %d member ranges > %d", n, sc->nmax);
    if (sg & 1)
      k_tiles<<<1, 1024, 0, s>>>(E->et, sc->items, sc->info, P, n, win ? sc->rw : nullptr, sc->toff, sc->tl, sc->ctr,
                                 2 * n);
    CUDA_CHECK(cudaGetLastError());
    const int* rw = win ? sc->rw : nullptr;
    const bool ts = patch::on(patch::moe_fq8_ts);  // P4813: k_fq8t (P4814: its grid one SM short)
    const bool fr = patch::on(patch::moe_fqr);     // P4843: k_fqr's up (P4814's grid)
    const bool frd = patch::on(patch::moe_fqr_dn);  // P4844: k_fqr's down (either up's xd rows: the same bytes)
    const int gt = patch::on(patch::moe_fq8_res) ? std::max(1, g_nsm - 1) : g_nsm;
    for (int j = 0; j < n; ++j) {
      const int2 mr = make_int2(int(long(P) * j / n), int(long(P) * (j + 1) / n));
      if (!(sg & 4)) {
      } else if (fr) {
        launch(k_fqr<true>, dim3(gt), dim3(fqr::NTH), size_t(fqr::SMEM + FQR_PSM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j);
      } else if (ts) {
        launch(k_fq8t<true>, dim3(gt), dim3(fq8t::NTH), size_t(fq8t::SMEM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j, CUtensorMap{}, 0);
      } else {
        launch(k_fq8<true>, dim3(g_nsm), dim3(fq8::NTH), size_t(fq8::SMEM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j);
      }
      if (!(sg & 8)) {
      } else if (frd) {
        launch(k_fqr<false>, dim3(gt), dim3(fqr::NTH), size_t(fqr::SMEM + FQR_PSM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j + 1);
      } else if (ts) {
        CUtensorMap tm{};  // P4831: the down's rows by tensor copies (the driver's map of this range's xd rows)
        const int tma = patch::on(patch::moe_fq8_tma) && xd_map(&tm, a.xd, mr.y - mr.x) ? 1 : 0;
        launch(k_fq8t<false>, dim3(gt), dim3(fq8t::NTH), size_t(fq8t::SMEM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j + 1, tm, tma);
      } else {
        launch(k_fq8<false>, dim3(g_nsm), dim3(fq8::NTH), size_t(fq8::SMEM), s, a, mr, rw, j, (const int*)sc->toff,
               (const int*)sc->tl, sc->ctr + 2 * j + 1);
      }
    }
  } else if (dec) {  // P ≤ 1280 ≤ xr: one range
    const int2 mr = make_int2(0, P);
    // P4902 moe_comb_down: the combine in the down's CTAs (with the down and the combine both in this call)
    if ((sg & 24) == 24 && patch::on(patch::moe_comb_down)) {
      a.cw = w, a.cout = part, a.cld = ld, a.cf32 = std::is_same_v<OutT, float> ? 1 : 0, a.cctr = sc->cctr;
      comb_in_down = true;
    }
    if (sg & 2) launch(k_rot, dim3(P), dim3(128), 0, s, z, ldz, a, 0, P);
    const bool fq = E->f1 != nullptr;  // a FITQ layer: its own kernels (k_gemm_dec_fq)
    if (sg & 4) launch(fq ? k_gemm_dec_fq<true> : k_gemm_dec<true>, dim3(items, E->ncb), dim3(256), 0, s, a, mr);
    if (sg & 8) launch(fq ? k_gemm_dec_fq<false> : k_gemm_dec<false>, dim3(items, kLat / 256), dim3(256), 0, s, a, mr);
  } else {
    // member ranges that fit xh / xd (an integer partition: every member's chains are the same in any range); a range's
    // rot waits on the previous range's down (which waited on its up) before it writes xh. Column block fastest: an
    // item's CTAs run together, so its operand rows come from DRAM once (then L2).
    const int xr = x_call(sc);  // (P2991, P4981)
    const int n = cdiv(P, xr);
    if (n > 1 && n <= sc->nmax && patch::on(patch::moe_pf_win)) {
      // P2985: as below, each range's up / down over its own item window
      const int Y = std::min(items, cdiv(xr, kRowsPf) + std::min(kNE, xr) + 2);  // ≥ any window (k_gemm_pfw)
      if (sg & 1) k_rwin<<<1, 1024, 0, s>>>(sc->items, sc->info, P, n, sc->rw);
      CUDA_CHECK(cudaGetLastError());
      for (int j = 0; j < n; ++j) {
        const int s0 = int(long(P) * j / n), s1 = int(long(P) * (j + 1) / n);
        const int2 mr = make_int2(s0, s1);
        if ((sg & 2) && !a.xtok) launch(k_rot, dim3(s1 - s0), dim3(128), 0, s, z, ldz, a, s0, s1);
        if (!(sg & 4)) {
        } else if (fq16) {
          launch(k_fpf<true, true>, dim3(2 * E->ncb, Y), dim3(256), 0, s, a, mr, (const int*)sc->rw, j);
        } else {
          launch(k_gemm_pfw<true>, dim3(E->ncb, Y), dim3(256), size_t(kSmemPf), s,
                 a, mr, (const int*)sc->rw, j);
        }
        if (!(sg & 8)) {
        } else if (fq16) {
          launch(k_fpf<false, true>, dim3(kLat / 128, Y), dim3(256), 0, s, a, mr, (const int*)sc->rw, j);
        } else if (patch::on(patch::moe_pf_swap)) {  // P2987
          launch(k_pfs<true>, dim3(kLat / 256, Y), dim3(256), size_t(kPfsSmem), s, a,
                 mr, (const int*)sc->rw, j);
        } else {
          launch(k_gemm_pfw<false>, dim3(kLat / 256, Y), dim3(256),
                 size_t(kSmemPf), s, a, mr, (const int*)sc->rw, j);
        }
      }
    } else {
      for (int j = 0; j < n; ++j) {
        const int s0 = int(long(P) * j / n), s1 = int(long(P) * (j + 1) / n);
        const int2 mr = make_int2(s0, s1);
        if ((sg & 2) && !a.xtok) launch(k_rot, dim3(s1 - s0), dim3(128), 0, s, z, ldz, a, s0, s1);
        if (!(sg & 4)) {
        } else if (fq16) {
          launch(k_fpf<true, false>, dim3(2 * E->ncb, items), dim3(256), 0, s, a, mr, (const int*)nullptr, 0);
        } else {
          launch(k_gemm_pf<true>, dim3(E->ncb, items), dim3(256), size_t(kSmemPf),
                 s, a, mr);
        }
        if (!(sg & 8)) {
        } else if (fq16) {
          launch(k_fpf<false, false>, dim3(kLat / 128, items), dim3(256), 0, s, a, mr, (const int*)nullptr, 0);
        } else if (patch::on(patch::moe_pf_swap)) {  // P2987
          launch(k_pfs<false>, dim3(kLat / 256, items), dim3(256), size_t(kPfsSmem),
                 s, a, mr, (const int*)nullptr, 0);
        } else {
          launch(k_gemm_pf<false>, dim3(kLat / 256, items), dim3(256),
                 size_t(kSmemPf), s, a, mr);
        }
        if (sg & 32) {  // (tests: the grids over an empty member range — every CTA returns)
          const int2 me = make_int2(P, P);
          launch(k_gemm_pf<true>, dim3(E->ncb, items), dim3(256), size_t(kSmemPf), s, a, me);
          launch(k_gemm_pf<false>, dim3(kLat / 256, items), dim3(256), size_t(kSmemPf), s, a, me);
        }
      }
    }
  }
  if ((sg & 16) && !comb_in_down) {
    if (ybf) launch(k_comb<OutT, true>, dim3(M), dim3(kLat / 4), 0, s, (const void*)sc->y, ids, w, part, ld);
    else launch(k_comb<OutT, false>, dim3(M), dim3(kLat / 4), 0, s, (const void*)sc->y, ids, w, part, ld);
  }
}
}  // namespace

void moe_experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                 bool dec, bf16* part, int ld, cudaStream_t s, bool planned) {
  experts(E, sc, z, ldz, ids, w, M, dec, part, ld, s, planned);
}
void moe_experts_f32(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w,
                     int M, bool dec, float* part, int ld, cudaStream_t s) {
  experts(E, sc, z, ldz, ids, w, M, dec, part, ld, s);
}

namespace {
// the plan's used experts: items lie in expert order, an expert's first item counts it (moe_count_used)
__global__ void __launch_bounds__(256) k_count(const uint4* __restrict__ et, const int4* __restrict__ items,
                                               const int* __restrict__ info, unsigned long long* __restrict__ acc) {
  unsigned long long c = 0, b = 0;
  const int n = info[0];
  for (int i = threadIdx.x; i < n; i += 256) {
    const int e = items[i].x;
    if (i > 0 && items[i - 1].x == e) continue;
    const uint32_t z = et[e].z;
    const unsigned long long ne = z >> 16, k1 = z & 0xffu, k2 = (z >> 8) & 0xffu;
    c += 1;
    const bool fq = k1 >= 0x80;  // FITQ: words a tile 4 · (k2 & 0x7f), + the fp32 f planes
    b += (unsigned long long)(kLat / 16) * (ne / 16) * 4 * ((k1 & 0x7f) + (k2 & 0x7f)) * 4 + (2 * kLat + 2 * ne) * 2 +
         (fq ? (kLat + ne) * 4 : 0);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o), b += __shfl_xor_sync(0xffffffffu, b, o);
  if ((threadIdx.x & 31) == 0 && c) atomicAdd(&acc[0], c), atomicAdd(&acc[1], b);
}
}  // namespace

void moe_test_stages(int mask) {
#ifdef M5F_MOE_PROF
  if (mask & 256) {  // (the profiling build: print k_fq8's phase sums since the last print, then clear them)
    unsigned long long h[2][10];
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpyFromSymbol(h, g_fq8p, sizeof(h)));
    for (int u = 1; u >= 0; --u) {
      const double n = double(h[u][9] ? h[u][9] : 1), cw = 8.0 * n;  // consumer sums: 8 warps a CTA
      std::printf("[fq8prof] %s CTA %.0f cyc · consumers/CTA: tile-wait %.0f · loop %.0f (full-wait %.0f) · epi %.0f · "
                  "tiles %.0f · row tiles/tile %.2f · producer: take %.0f · empty-wait %.0f\n",
                  u ? "up  " : "down", h[u][8] / n, h[u][0] / cw, h[u][1] / cw, h[u][2] / cw, h[u][3] / cw, h[u][4] / cw,
                  double(h[u][5]) / double(h[u][4] ? h[u][4] : 1), h[u][6] / n, h[u][7] / n);
    }
    unsigned long long ht[2][13];
    CUDA_CHECK(cudaMemcpyFromSymbol(ht, g_fq8tp, sizeof(ht)));
    for (int u = 1; u >= 0; --u) {
      if (!ht[u][10]) continue;
      const double n = double(ht[u][10]), cw = 8.0 * n, ew = 4.0 * n;
      std::printf("[fq8tprof] %s CTA %.0f cyc · consumers/CTA: tile-wait %.0f · loop %.0f (full-wait %.0f [first 2 blocks %.0f], totals-wait "
                  "%.0f) · end-wait %.0f · tiles %.0f · row tiles/tile %.2f · epilogue/CTA: tile-wait %.0f · busy %.0f · "
                  "producer: empty-wait %.0f\n",
                  u ? "up  " : "down", ht[u][9] / n, ht[u][0] / cw, ht[u][1] / cw, ht[u][2] / cw, ht[u][12] / cw, ht[u][3] / cw,
                  ht[u][11] / cw, ht[u][4] / cw, double(ht[u][5]) / double(ht[u][4] ? ht[u][4] : 1), ht[u][6] / ew,
                  ht[u][7] / ew, ht[u][8] / n);
    }
    unsigned long long hn[2][3][4];
    CUDA_CHECK(cudaMemcpyFromSymbol(hn, g_fq8tn, sizeof(hn)));
    for (int u = 1; u >= 0; --u) {
      if (!ht[u][10]) continue;
      std::printf("[fq8tprof] %s by row-tile pairs 1 … 4 (consumer warp sums / tiles): ", u ? "up  " : "down");
      for (int k = 0; k < 4; ++k) {
        const double tn = double(hn[u][2][k] ? hn[u][2][k] : 1);
        std::printf("NPR %d: tiles %.0f · loop %.0f · full-wait %.0f a tile%s", k + 1, double(hn[u][2][k]) / 8.0,
                    hn[u][0][k] / tn, hn[u][1][k] / tn, k < 3 ? " | " : "\n");
      }
    }
    static bool probed = false;  // (once) the IMMA rate: cycles an m16n8k32 s8 a sub-partition
    if (!probed) {
      probed = true;
      int* o = nullptr;
      unsigned long long* cy = nullptr;
      CUDA_CHECK(cudaMalloc(&o, 4));
      CUDA_CHECK(cudaMalloc(&cy, 8));
      const int it = 4096;
      auto run = [&](auto k, int nch, int nw) {
        CUDA_CHECK(cudaMemset(cy, 0, 8));
        k<<<g_nsm ? g_nsm : 48, 32 * nw>>>(it, o, cy);
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long c = 0;
        CUDA_CHECK(cudaMemcpy(&c, cy, 8, cudaMemcpyDeviceToHost));
        const double warps = double(g_nsm ? g_nsm : 48) * nw, per_warp = double(c) / warps;
        std::printf("[immaprobe] %d warps a CTA (%d a sub-partition), %d chains a warp: %.1f cycles an IMMA a sub-partition\n",
                    nw, nw / 4, nch, per_warp / (double(it) * nch * (nw / 4.0)));
      };
      run(fqr::k_immaprobe<4>, 4, 4), run(fqr::k_immaprobe<4>, 4, 8);
      std::printf("[immaprobe] (next two: the main loop's operands — 4 A quads × 16 B pairs, 4 chains)\n");
      run(fqr::k_immaprobe2, 16, 4), run(fqr::k_immaprobe2, 16, 8);
      cudaFree(o), cudaFree(cy);
    }
    {  // P4843 k_fqr
      unsigned long long hr[2][fqr::PQ], hq[2][2][8];
      CUDA_CHECK(cudaMemcpyFromSymbol(hr, fqr::g_fqrp, sizeof(hr)));
      CUDA_CHECK(cudaMemcpyFromSymbol(hq, fqr::g_fqrn, sizeof(hq)));
      for (int u = 1; u >= 0; --u) {
        if (!hr[u][15]) continue;
        const double n = double(hr[u][15]), na = double(hr[u][4] ? hr[u][4] : 1);
        std::printf("[fqrprof] %s CTA %.0f cyc · consumers (sums a CTA over active warps / 8): tile-wait %.0f · loop %.0f "
                    "(operand + fragment waits %.0f, fragment %.0f) · epilogue %.0f · active warp-tiles %.0f · blocks/tile %.1f · inactive turns %.0f · "
                    "decoders (a warp): packed waits %.0f · slot waits %.0f · busy %.0f · blocks %.0f · producer: packed-slot "
                    "waits %.0f · tile-slot waits %.0f · take %.0f · operands: slot waits %.0f · busy %.0f\n",
                    u ? "up  " : "down", hr[u][14] / n, hr[u][0] / (8 * n), hr[u][1] / (8 * n), hr[u][2] / (8 * n), hr[u][18] / (8 * n),
                    hr[u][3] / (8 * n), hr[u][4] / n, double(hr[u][5]) / na, hr[u][6] / (8 * n), hr[u][7] / (4 * n),
                    hr[u][8] / (4 * n), hr[u][9] / (4 * n), hr[u][10] / (4 * n), hr[u][11] / n, hr[u][12] / n, hr[u][13] / n,
                    hr[u][16] / n, hr[u][17] / n);
        std::printf("[fqrprof] %s main loop by row tiles r (cycles a warp-tile): ", u ? "up  " : "down");
        for (int k = 0; k < 8; ++k)
          std::printf("r%d %.0f (%llu)%s", k + 1, hq[u][1][k] ? double(hq[u][0][k]) / double(hq[u][1][k]) : 0.0, hq[u][1][k],
                      k < 7 ? " · " : "\n");
      }
      const unsigned long long zr[2][fqr::PQ] = {}, zq[2][2][8] = {};
      CUDA_CHECK(cudaMemcpyToSymbol(fqr::g_fqrp, zr, sizeof(zr)));
      CUDA_CHECK(cudaMemcpyToSymbol(fqr::g_fqrn, zq, sizeof(zq)));
    }
    std::fflush(stdout);
    const unsigned long long z[2][10] = {};
    const unsigned long long zn[2][3][4] = {};
    CUDA_CHECK(cudaMemcpyToSymbol(g_fq8tn, zn, sizeof(zn)));
    CUDA_CHECK(cudaMemcpyToSymbol(g_fq8p, z, sizeof(z)));
    const unsigned long long zt[2][13] = {};
    CUDA_CHECK(cudaMemcpyToSymbol(g_fq8tp, zt, sizeof(zt)));
    mask &= 255;
  }
#endif
  g_stages = mask;
}

void moe_count_used(const MoeExperts* E, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s) {
  k_count<<<1, 256, 0, s>>>(E->et, sc->items, sc->info, acc);
  CUDA_CHECK(cudaGetLastError());
}

void moe_latent_norm(const bf16* r, int ldr, const bf16* w, int M, bf16* out, int ldo, cudaStream_t s) {
  moe_latent_norm_x(const_cast<bf16*>(r), ldr, nullptr, 0, w, M, out, ldo, nullptr, 0, 0, s);
}
void moe_latent_norm_x(bf16* r, int ldr, bf16* r2, int ldr2, const bf16* w, int M, bf16* out, int ldo, bf16* z, int ldz,
                       int nz, cudaStream_t s) {
  if (M <= 0) return;
  if (ldr % 8 || ldo % 8 || (r2 && ldr2 % 8) || (z && (ldz % 8 || nz % 8)))
    qlog::fail("moe", "latent norm: ldr %d, ldo %d, ldr2 %d, ldz %d, nz %d", ldr, ldo, ldr2, ldz, nz);
  LatX X;
  X.r2 = r2, X.ldr2 = ldr2, X.z = z, X.ldz = ldz, X.nz = z ? nz : 0;
  if (pdl_more(M)) p380::launch(k_latent_norm<true>, dim3(cdiv(M, 4)), dim3(128), 0, s, (const bf16*)r, ldr, w, M, out, ldo, X);
  else k_latent_norm<false><<<cdiv(M, 4), 128, 0, s>>>(r, ldr, w, M, out, ldo, X);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

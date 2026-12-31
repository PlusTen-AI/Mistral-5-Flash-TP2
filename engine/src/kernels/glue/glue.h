// glue.h — Mistral 5 Flash's small step kernels outside the families: the vocabulary-half embedding lookup (the step's
// pre op: each rank looks up the ids in its half, the other half's rows 0, then a bf16 all-reduce — exact, x + 0 = x)
// and the dense / shared FFN activation between its two EXL3 linears (Nano ran it as the MXFP8 GEMM's kEpiRelu2
// epilogue; Flash's w1 is an EXL3 A16 linear with a plain bf16 output, so the activation is its own pass); the ablit
// sidecar's rank-1 correction after a trunk linear (r1_apply).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

constexpr float kRelu2C = 16.f;  // params.json squared_relu_tanh_clamp_scale

// e [M][H] bf16: row m = table[ids[m] − lo] when lo ≤ ids[m] < lo + rows, else 0 (H a multiple of 8; ids device [M])
void embed_half(const bf16* table, int lo, int rows, int H, const int* ids, int M, bf16* e, cudaStream_t s);

// y [M][ldy] = bf16(relu2c(x)) on n columns of x [M][ldx] (x the bf16 output of w1): the clamped squared ReLU
// c · tanh(x · fl(1/c)), max 0 with NaN kept, squared, c = kRelu2C — the fork's F/mlp.py:32-35 (its Triton kernel), the
// expression of common kernels/gemm/gemm_fmt.cuh relu2c (Nano's kEpiRelu2) value for value. Per element: deterministic,
// batch-invariant, graph-capturable. n, ldx, ldy multiples of 8, x / y 16-B aligned; y may be x (in place, ldy = ldx).
void relu2c(const bf16* x, long ldx, bf16* y, long ldy, int M, int n, cudaStream_t s);

// (the ablit sidecar's rank-1 correction, model/load.h R1) per row m < M: s = Σ_k z[k] · x[m][k] (fp32 products of
// the bf16 input and the fp32 z, one fixed tree: thread t takes the 8-value groups t, t + 256, … ascending, then the
// warp's xor butterfly, then the 8 warps' sums in order), then y[m][j] = bf16(fmaf(−(c · s), q[j], y[m][j])) on the n
// columns. Per row: deterministic, batch-invariant, graph-capturable (c a kernel argument). k, n, ldx, ldy multiples
// of 8; x, y, z, q 16-B aligned; x and y must not overlap. A row-parallel linear passes its rank's x columns and z
// half: its partial gets that share, the all-reduce after it sums the two.
void r1_apply(const bf16* x, long ldx, int k, const float* z, const float* q, float c, bf16* y, long ldy, int n, int M,
              cudaStream_t s);

// P4827 pf_gdp_a8: rows [M] of x [M][ldx] bf16 as the A8 operand of FITQ linears whose σ_in is sin (in = 128 · k):
// per row at out + m · ldo (ldo % 16 == 0, ≥ in + 4 · in / 128 + 4) [a: in int8][s: in / 128 fp32][S: fp32] — common
// kernels/fitq quant_k's operations in its order (xr: FitqModel::a8_xr — rot128f's fp32 x_rot, else rot128's fp16
// values; quant8 a 128-block a warp, warp w the blocks w, w + 4, …; S by the 32 chains j over the blocks j, j + 32, …
// from +0, then the xor butterfly 1 … 16): the bytes fitq_linear_n reads as its given operand (FitqOp8) are those of
// its own quant_k pass. Per row: deterministic, batch-invariant.
void a8_rows(const bf16* x, long ldx, const half* sin, int in, bool xr, uint8_t* out, long ldo, int M, cudaStream_t s);

// P4861 gdp_owo (prompt lanes, TP2): GDP owner-wo's A8 rows. kGdpOqIn: the whole wo's input (both ranks' 20 heads);
// a slot (one rank's half of a row) = [a 1280 int8][s 10 fp32][d fp32][pad 4] = 1,328 B; a row = the two slots in rank
// order, 2,656 B — after gdp_oq8_join the whole wo's FitqOp8 operand [a 2560][s 20][S] (2,644 B) and the dots d0, d1.
constexpr int kGdpOqIn = 2560;
constexpr int kGdpOqSlot = (kGdpOqIn / 2 + 4 * (kGdpOqIn / 256) + 8 + 15) / 16 * 16;
constexpr int kGdpOqRow = 2 * kGdpOqSlot;
static_assert(kGdpOqSlot == 1328 && kGdpOqRow >= kGdpOqIn + 4 * (kGdpOqIn / 128) + 4 + 8, "gdp_oq8 rows");
// rows [M] of x [M][ldx] bf16 (this rank's CORE: 1280 columns) → slots at out + m · ldo: a8_rows' a and s for those
// columns (sin: the whole wo's σ_in at this rank's 1280 — the full call's operand blocks of these columns, the same
// bits: per block quant_k's operations), d = with z (the ablit correction's z for these columns) k_r1's kind of dot
// Σ z[k] · x[m][k] (one fixed tree), else 0. Per row: deterministic, batch-invariant
void gdp_oq8(const bf16* x, long ldx, const half* sin, bool xr, const float* z, uint8_t* out, long ldo, int M,
             cudaStream_t s);
// rows [M] at q + m · ldq (ldq ≥ kGdpOqRow, % 16), the two slots → in place the whole operand: a, s in rank order and
// S as quant_k makes it over the 20 blocks (chain j = fl(s_j · Σa_j) from +0, the xor butterfly 1 … 16), then d0, d1
void gdp_oq8_join(uint8_t* q, long ldq, int M, cudaStream_t s);
// the ablit correction of the whole wo on the owner's rows: y[m][j] = bf16(fmaf(−(c · (d0 + d1)), qv[j], y[m][j]))
void gdp_r1_owo(const uint8_t* q, long ldq, const float* qv, float c, bf16* y, long ldy, int n, int M, cudaStream_t s);

// (test-only, M5F_PROF_ZSTAT: model/layer.cc) the w2 input's exact zeros of M rows × n columns of x [M][ldx] (n a
// multiple of 128): c[0] += M, c[1] += M · n, c[2] += zero elements (±0), c[3] += all-zero 128-column groups summed over
// rows, c[4] += groups zero in every row of the call, c[5] += n / 128 (the call's groups) — u64 counters, reads only
void zstat_rows(const bf16* x, long ldx, int M, int n, unsigned long long* c, cudaStream_t s);

}  // namespace PLUS_NS

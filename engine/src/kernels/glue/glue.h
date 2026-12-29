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

// (test-only, M5F_PROF_ZSTAT: model/layer.cc) the w2 input's exact zeros of M rows × n columns of x [M][ldx] (n a
// multiple of 128): c[0] += M, c[1] += M · n, c[2] += zero elements (±0), c[3] += all-zero 128-column groups summed over
// rows, c[4] += groups zero in every row of the call, c[5] += n / 128 (the call's groups) — u64 counters, reads only
void zstat_rows(const bf16* x, long ldx, int M, int n, unsigned long long* c, cudaStream_t s);

}  // namespace PLUS_NS

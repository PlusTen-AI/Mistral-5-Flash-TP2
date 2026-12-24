// glue.h — Mistral 5 Flash's small step kernels outside the families: the vocabulary-half embedding lookup (the step's
// pre op: each rank looks up the ids in its half, the other half's rows 0, then a bf16 all-reduce — exact, x + 0 = x)
// and the dense / shared FFN activation between its two EXL3 linears (Nano ran it as the MXFP8 GEMM's kEpiRelu2
// epilogue; Flash's w1 is an EXL3 A16 linear with a plain bf16 output, so the activation is its own pass).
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

}  // namespace PLUS_NS

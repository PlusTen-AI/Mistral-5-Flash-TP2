// mtp_k.h — the MTP drafter's own glue kernels (model/mtp.{h,cc}; docs/model.md "MTP drafter"). Everything else the
// drafter runs is a library or model family kernel (kernels/exl3 EXL3 A16 linears — the pack's 4-bit MTP layer —,
// kernels/linear bf16, kernels/dsa, kernels/moe, kernels/dsk rms_rows / add_norm, kernels/glue, kernels/misc,
// kernels/sample). Flash's MTP has no shortcut (the router and the latent down read the post-attention norm nf —
// F/mtp.py:167-193): no kernel here reads one; which rows the MoE gets is model/mtp.cc's. Rounding points: vLLM's
// non-fused rms_norm — y = bf16(bf16(x · rsqrt(Σx² / n + eps)) · w), fp32 math — and bf16 residual adds (F/mtp.py:
// the fused add + norm rounds the sum first). Deterministic and batch-invariant: one CTA a row, a fixed block sum (warp xor tree,
// then the warps in order — kernels/dsk's norm_row order).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// out[b] (bf16 [n], row stride n) = this rank's vocabulary part of the embedding: table[ids[b] − off] when off ≤ ids[b]
// < off + rows, else 0 — a bf16 all-reduce of the ranks' rows is then the full lookup, exactly (one rank non-zero).
// over (null, or device [B] pointers): a non-null over[b] replaces the lookup on this rank with that bf16 row [n] (an
// image token's row: the vision tower's output on the rank that holds it (rank 1), a zero row on the other — image ids
// are low ids, rank 0's part, so its lookup must be replaced too). n % 8 == 0.
void mtp_embed(const bf16* table, int off, int rows, const int* ids, const bf16* const* over, int B, int n, bf16* out,
               cudaStream_t s);
// y[m] (row stride ldy) = rms_vllm(x[m]) for rows given by pointers xs [M] (device; each a bf16 row of n) — the target's
// hidden rows of a step (anywhere in its buffers), a held prompt row, a previous step's output. n % 8 == 0.
void mtp_rms_ptr(const bf16* const* xs, int M, int n, const bf16* w, float eps, bf16* y, long ldy, cudaStream_t s);
// The layer's end (F/mtp.py: ffn_out = routed + shared; model.norm(ffn_out, residual)):
//   g[m] = rms_vllm(bf16(bf16(routed[m] + shared[m]) + r[m]); w)     rows M, n ≤ 5632 columns, row strides ld*
void mtp_out_norm(const bf16* routed, long ldr, const bf16* shared, long lds, const bf16* r, long ldres, int M, int n,
                  const bf16* w, float eps, bf16* g, long ldg, cudaStream_t s);

// x (bf16, n elements in place, n % 8 == 0) = bf16(relu2c(x)): the clamped squared ReLU c · tanh(x · fl(1/c)), max 0,
// squared — common kernels/gemm/gemm_fmt.cuh relu2c's expression (as kernels/glue relu2c, its row form) after the
// drafter's shared w1 (an EXL3 linear: no activation epilogue). Elementwise: any n, the same bits a value.
void mtp_relu2(bf16* x, long n, float c, cudaStream_t s);

// P3241 mtp_lrhead (model/mtp.cc head_step): the draft head's candidates from a rank-R factor's scores.
// lr_topsel: per row b < B of sc [B][n] fp32 (the factor's scores of this rank's vocabulary part), the K largest —
// idx[b][K] (local ids; ties at the K-th value taken by ascending id: deterministic, batch-invariant, one CTA a row) —
// and lh's row b (ld n) set to −inf (lh null: not written). n ≤ 2^20, K ≤ 1024. The list: the keys above the K-th
// largest by ascending id, then the ties taken by ascending id.
// cluster (P3243 mtp_lrsel): a row on a cluster of 8 CTAs (512 threads, 32 contiguous ids a thread, the keys held in
// registers; each pass's histogram summed over the cluster through distributed shared memory, the placement's counts
// scanned in id order over the cluster) instead of one CTA re-reading the row from memory each pass — the same passes,
// the same bins, the same placement: the same list in the same order. n ≤ 131,072 (else, or when the device cannot
// hold a cluster, the one-CTA kernel).
void lr_topsel(const float* sc, int B, int n, int K, int* idx, float* lh, cudaStream_t s, bool cluster = false);
// lr_rerank: lh[b][idx[b][j]] = the NVFP4 Lin's own logit of that row for g[b] (bf16 [B][ldg] × the row's e2m1 · e4m3,
// fp32 sums in a fixed order, × the global scale) — the draft head's value for those tokens (its kernel's sums in another
// order). w / s / gs / k: the Lin's kernel layout (kernels/linear: per 16-row tile and k32 block 256 B of codes + 32 B
// of scales); k % 256 == 0. cv (P3244 mtp_lrcomp, non-null): the same value into cv[b][j] instead (lh not written).
void lr_rerank(const void* w, const uint8_t* sc, float gs, int k, const bf16* g, long ldg, const int* idx, int K, int B,
               float* lh, long ldh, cudaStream_t s, float* cv = nullptr);
// P3244 mtp_lrcomp: the full logit rows from the parts' shortlists — lf row b (ld ldf) = −inf everywhere but
// lf[b][p · nh + ci[b][p][j]] = cv[b][p][j] (ci / cv [B][parts][K]: every part's lr_topsel list and lr_rerank's cv after
// the row gather): the bytes the parts' −inf rows with their logits written give after their gather. nh % 4 == 0,
// ldf % 4 == 0.
void lr_expand(const int* ci, const float* cv, int K, int parts, int B, int nh, float* lf, long ldf, cudaStream_t s);

// P3372 mtp_lanes (model/mtp.cc layer: a chain step of a P3006 call): rows b < B with live[b] == 0 (device [B]) take the
// routed ids of the first live row (ids [B][k] in place; no live row: unchanged) — the step's routed experts then read only
// the live rows' experts (a dead row's pairs join those experts' items; every id stays a valid expert). One CTA.
void mtp_lane_ids(int* ids, int k, int B, const int* live, cudaStream_t s);
// P3272 mtp_fq6rr: cv[b][j] = lh[b][idx[b][j]] for j < K (the shortlist's logits in its order, after fitq_rerank wrote
// them into the full rows) — P3244's row gather pieces.
void lr_pick(const float* lh, long ldh, const int* idx, int K, int B, float* cv, cudaStream_t s);
// P3271 mtp_mx8 (host, at load): w bf16 [n][k] row-major → MXFP8 — q e4m3 [n][k], sc ue8m0 [n][k / 32] (kernels/linear
// lin_make's MXFP8 form: w = e4m3 · 2^(sc − 127)): per row and 32 k, sc = the biased exponent of fl(amax / 448) rounded
// up (a power of two kept), q = e4m3_rn_satfinite(clamp(w · 2^(127 − sc), ±448)); an all-zero group sc 0, q 0 — Mia's
// NemoChonk-Engine quantize_bf16_to_mxfp8 (its load-time MXFP8 of the MTP layer). k % 32 == 0.
void mx8_quant(const bf16* w, int n, int k, uint8_t* q, uint8_t* sc);

// (test-only, M5F_PROF_GDUMP) rows g [B][n] bf16 appended to ring [cap][n] at *cnt (atomic; rows past cap dropped)
void gdump_rows(const bf16* g, int B, int n, bf16* ring, unsigned* cnt, int cap, cudaStream_t s);

}  // namespace PLUS_NS

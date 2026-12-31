// moe.h — Mistral 5 Flash's routed latent MoE on this rank (TP2): the routing, the 512 routed experts as EXL3 (our pack:
// exllamav3 mul1 codebook, a width a matrix) and the latent RMSNorm. Behaviour: Mistral's vLLM fork @16916ca8
// (F/ = vllm/models/mistral/mistral_large5/nvidia/) F/moe.py (routing, latent MoE), the expert arithmetic FlashInfer's
// CuTe kernel the fork calls (non-gated, clamped ReLU², the routing weight after GEMM2) — with the pack's A16 EXL3 form in
// place of its W4A8 (quant/m5f/model/m5f.py expert() mode "a16", expert_act "fi"; DSV4.1's EXL3 expert numerics).
// The routing path reads the shortcut c (the MoE's normed read of the streams before the mixer: bf16 [M, 5632]); the
// step runs:
//   router   l = c · gate.weightᵀ          bf16 [512, 5632], replicated; fp32 out (the fork's fp32 GEMM) — the model's
//   route    moe_route (below)
//   down     z = c · routed_expert_down_projᵀ   (the model's linear) → bf16 [M, 1536]
//   experts  moe_experts: z → Σ_k w_k · E_k(z) over this rank's half n_e = N_e / 2 of expert e's hidden (w1 output
//            columns, w2 input rows; N_e = 7168, or the pack's own width of that expert: below), E(z) = w2 · act(w1 · z)
//            → part [M, 1536] (bf16: the fp32 slot-order sum rounded once — the fork's per-rank bf16 output; fp32 for
//            tests)
//   [TP2]    all-reduce part, bf16
//   norm     moe_latent_norm: RMSNorm1536 (routed_expert_norm.weight, eps 1e-5) → bf16 [M, 1536]
//   up       routed = norm · routed_expert_up_projᵀ (the model's linear) → bf16 [M, 5632]
// The MTP layer's MoE is the same code (prefix "mtp_layers.0.", its experts all K 4).
//
// Numerics, one row t, slot k → expert e, weight w (every op fp32 round-to-nearest, never contracted unless written fma):
//   route    the fork's _sigmoid_bias_topk_kernel (F/moe.py:50-108, Triton) with BIAS_ON_LOGITS (Flash's
//            params.json moe.router_bias_space = "logit"; transformers_utils/configs/mistral.py:588; F/moe.py:183):
//            key_e = l_e + bias_e (fp32 add), NaN → +inf; the 10 largest keys by the packed key (ordered fp32 bits,
//            ties → the lower id), slot k = the k-th largest; σ = 1 / (1 + exp(−l)) as Triton lowers tl.sigmoid
//            (ex2.approx.f32 of −l · log2 e, div.full.f32); Σ = tl.sum over BLOCK_K 16 slots (6 zero): the tree
//            (a_i + a_i+8), + 4, + 2, + 1; w_k = div.full(σ_k, Σ) · 3.16 (routed_scale fp32). Mistral 5 Nano's kernel
//            (score space: key = σ + bias), the key changed.
//   experts  (DSV4.1 kernels/moe moe.h's EXL3 expert numerics, reshaped: one w1 (no gate | up pair), weight after w2)
//            xu = fp16(H128(z · suh1[e]) · 2^-3.5)                                              [1536]
//            g  = H128(xu @ W1'[e]) · 2^-3.5 · svh1[e]                       fp32, not rounded  [n_e of this rank]
//            h  = ReLU(16 · tanh(g · (1/16)))²,  tanh(a) = 2 · rcp.approx.ftz(1 + ex2.approx.ftz(−2a · log2 e)) − 1
//                 — FlashInfer's FC1 epilogue (moe_swap_ab_kernel.py _activate_pair, kernel_utils.py tanh_f32; the
//                 fork's clamped_relu2_limit 16), all fp32: GEMM1's output and h never rounded before GEMM2's operand
//                 (m5f.py act32 on the fp32 g; Mistral 5 Nano's lat_a8.cuh CRelu2Fi<16>, copied here)
//            xd = fp16(H128(h · suh2[e]) · 2^-3.5)                                              [n_e]
//            d  = H128(xd @ W2'[e]) · 2^-3.5 · svh2[e]                       fp32, this rank's partial  [1536]
//   y        P4845 moe_y_bf16 (Flash default): y_k = bf16(d_k) — FlashInfer 0.7.6.post1's GEMM2 output, out_dtype bf16,
//            unweighted (fused_moe.py _intermediate_c_dtype; the fork passes alpha 1); off: y_k = d_k (fp32)
//   combine  out[t] = fma chain of w_k · y_k over the row's slots k = 0 … 9 in slot order (fp32; FlashInfer's
//            finalize applies the routing weight after GEMM2 — not on the input as DSV4.1; its atomics replaced by the
//            fixed slot order, Mistral 5 Nano's k_combine); P4845: FlashInfer's deterministic finalize (blackwell/
//            moe_finalize.py moe_unpermute) — slot 0 __fmul_rn(w_0, y_0), then __fmaf_rn in slot order (a skipped slot 0:
//            +0 for the next fma); off: the fma chain from +0. Stored bf16 (one rounding) or fp32. The same form at
//            every M (decode, verify, draft, prompt chunk: batch invariance — official switches its finalize at 1024
//            tokens on SM103, atomics otherwise; results/runs/2026-12-31-m5f-ydtype)
//   norm     vLLM's unfused rms_norm, two roundings: v = Σ x² (fp32: a lane's fma chain, then the xor tree 16 … 1) / 1536,
//            s = rsqrtf(v + 1e-5), out = bf16(bf16(x · s) · w) (Mistral 5 Nano's at 768)
// Every (pair, 16×16 output tile) is one MMA chain: acc = 0; for k tiles ascending: acc = mma(A_k, B_k, acc) — the same in
// the decode and prefill kernels whatever M, the other rows or the item grouping: rows are bitwise batch invariant and a
// prompt-chunk row == the same row decoded. The plan is an integer counting sort (moe_common plan.cuh); no float atomics.
// TP2: each rank holds every expert's hidden half [n_e r, +n_e) — whole 128-blocks, so both H128s stay on the rank.
// Expert hidden widths: the pack may store routed expert e with its own hidden N_e (a multiple of 256, 256 … 7168:
// params.json quantization_config.expert_hidden; 7168 where it lists none) — n_e = N_e / 2 a rank, a multiple of 128.
// Only the loops' extents and the operands' offsets follow n_e: a column's or a k tile's chain is the one above, so a
// layer of all-7168 experts computes the bits it did before widths were per expert (test_moe.py check 0).
//
// Kernel ladder (common/docs/ladder.md) — Family: MoE experts (latent, non-gated) + routing  Format: EXL3 mul1 A16, a
// width a matrix (K 2.5 / 3 / 3.5 / 4 / 5 = K2 5 … 8, 10: fmt_exl3.cuh Grp<K2, mul1>; the item's expert picks the templated
// body; registers / smem = the widest) | FITQ 2.0 fq3p5 A16 (fmt_fitq.cuh FGrp<0x87>: Grp<7>'s packing, values q − c,
// the row scale and signs in the epilogues — moe_set_fitq)
// Regimes: decode / verify / draft (dec, M ≤ 128: 16-row items, operands from L2) | prompt chunk (64-row items — a FITQ
// layer's 128, A16 and A8: moe.cu k_fpf / k_fpf8 —, operands staged by cp.async; the up + down in member ranges of
// ≤ 8192: xh / xd sized by the range) | long ctx n/a.
//   - from DSV4.1 kernels/moe/moe.cu (rot, chain_dec, chain_pf, the 16 / 64-row items, PDL entry, the counting-sort plan,
//     k_pack / k_wprime, load.cu's reads and checks) and Mistral 5 Nano kernels/moe (route, combine, norm, the act)
//   - PDL: the experts' kernels request their item's first weight groups before griddepcontrol.wait (the plan finished
//     ≥ 2 launches back); the plan launches plainly; the combine waits and does not trigger early
//   - workspaces (MoeScratch) reserved at start, sized by rows only; graph-capturable: no host sync, no allocation inside
//     the calls (grids sized by host bounds, CTAs past the plan's items return)
//   v1 = the base (these bits). Not here yet: a persistent decode launch (DSV4.1 P2711 form), weight-interleaved pairs.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "core/common.h"

namespace PLUS_NS {
class Weights;

constexpr int kMoeExperts = 512, kMoeTopK = 10, kMoeLatent = 1536, kMoeHidden = 7168;
constexpr int kMoeHiddenR = kMoeHidden / 2;   // TP2: this rank's expert hidden at most (n_e ≤ 3584)
constexpr int kMoeHiddenMin = 256;            // N_e at least (n_e = 128: one 128-block a rank)
constexpr float kMoeRoutedScale = 3.16f, kMoeNormEps = 1e-5f;  // params.json moe.routed_scale, norm_eps
constexpr int kMoeDecMax = 128;               // dec kind: rows a call at most
constexpr int kMoeK2Min = 5, kMoeK2Max = 10;  // expert widths 2·K: K 2.5, 3, 3.5, 4 (Grp<5 … 8>), 5 (Grp<10>)
// FITQ 2.0 experts (the Mia FITQ2 pack's fq3p5; kernels/fitq/fitq_dense.h FitqCode kFitqFq3p5 = 0x87 = 0x80 | 2·3.5):
// a width value of its own in the same k2 slots (an expert table holds EXL3 or FITQ widths; one layer is one format)
constexpr int kMoeFq3p5 = 0x87;
constexpr bool moe_k2_fitq(int k2) { return k2 == kMoeFq3p5; }
constexpr bool moe_k2_any(int k2) { return (k2 >= 5 && k2 <= 8) || k2 == 10 || moe_k2_fitq(k2); }  // the widths taken
// an expert's hidden N_e the kernels take (TP2: n_e = N_e / 2 a rank, whole 128-blocks)
constexpr bool moe_hidden_ok(int N) { return N >= kMoeHiddenMin && N <= kMoeHidden && N % 256 == 0; }
// a rank's hidden n the kernels take (moe_alloc's check): whole 128-blocks, 128 … 3584 — an uneven 128-block split of
// N_e (the FITQ pack's pruned layers: 6272 = 25 | 24 blocks) included; every moe_hidden_ok N's even half passes
constexpr bool moe_hidden_rank_ok(int n) { return n >= kMoeHiddenMin / 2 && n <= kMoeHiddenR && n % 128 == 0; }
// uint32 words of one stored = packed matrix of this rank (w1 [1536 → n] or w2 [n → 1536], n = n_e) at width k2:
// (1536/16)·(n/16) tiles of 8·k2 int16 (FITQ: of fitq_words — 28 at fq3p5 = 4 · (k2 & 0x7f))
constexpr size_t moe_q_words(int k2, int n = kMoeHiddenR) {
  return size_t(kMoeLatent / 16) * size_t(n / 16) * size_t(4 * (k2 & 0x7f));
}

// ---- weights: one MoE layer's 512 experts on this rank (opaque; ~2.1 GB at K 3 average, ~3.2 GB at 4.5, all 7168) --
struct MoeExperts;
// all 512 of "<prefix>experts.<e>.w1.{trellis,suh,svh,mul1}" / ".w2.{…}" (prefix "layers.5.", "mtp_layers.0.") through
// the tensor table (tools/tensor_table.py TP2: w1 trellis d1 + svh d0, suh / mul1 rep → trellis [96, n/16, 16 K],
// svh [n]; w2 trellis d0 + suh d0, svh / mul1 rep → [n/16, 96, 16 K], suh [n]; n = n_e, 3584 at N_e 7168). Each
// matrix's width from its trellis' last dim (16 K int16 a tile; K not 2.5 / 3 / 3.5 / 4 / 5 → qlog::fail naming the
// tensor), each expert's n_e from its trellis' hidden dim (w1 and w2, suh and svh agreeing; N_e not moe_hidden_ok →
// qlog::fail); dtypes I16 / F16 / I32 and the mul1 constant checked. model/moe_load.cc.
MoeExperts* moe_upload(const Weights& W, const std::string& prefix);
size_t moe_expert_bytes(const MoeExperts* E);  // device bytes of the layer (packed matrices + suh / svh + tables)
void moe_free(MoeExperts* E);

// ---- scratch for M ≤ max_rows (one per engine, calls stream-ordered; reserved at start) ----------------------------
// members / plan [P = 10 M], y [P][1536] by pair — bf16 when P4845 moe_y_bf16 is on at the making (30,720 B a row; a
// call with it off over such a scratch fails), else fp32 (61,440 B; either form at a call) —, xh fp16 [X][1536] + xd fp16 [X][3584] (rows
// at the widest n_e's stride whatever the layer's widths) with
// X = max(10 · min(M, 128), min(10 M, 8192)) members: 8192 rows ≈ 0.59 GB, 128 rows ≈ 21 MB
struct MoeScratch;
size_t moe_scratch_bytes(int max_rows);
// ext (model.cc P4821 pf_arena): the scratch's own xh / xd / y only at a decode-kind call's size (kMoeDecMax rows);
// moe_scratch_ext(s, base) puts them in base (moe_scratch_ext_bytes(max_rows, off): its bytes, xh / xd / y at off[0 … 2])
// for the prompt calls that follow, moe_scratch_ext(s, nullptr) back on the own ones (the same kernels and bytes:
// addresses only)
MoeScratch* moe_scratch(int max_rows, bool ext = false);
size_t moe_scratch_ext_bytes(int max_rows, size_t* off);
void moe_scratch_ext(MoeScratch* s, void* base);
void moe_scratch_free(MoeScratch* s);

// ---- calls ---------------------------------------------------------------------------------------------------------
// logits fp32 [M][ldl] (first 512; ldl % 4 == 0), bias = router_biases fp32 [512] → ids int32 [M][10], w fp32 [M][10]
// in slot order (numerics above)
void moe_route(const float* logits, int ldl, const float* bias, int M, int* ids, float* w, cudaStream_t s);
// P4901 moe_router_pair: the same routing on the router's two column halves as two buffers — lo [M][ldh] experts
// 0 … 255, hi [M][ldh] experts 256 … 511 (ldh ≥ 256, % 4 == 0): each lane reads its 16 logits from its half, the same
// values as moe_route on their concatenation (no copy into one [M][512] buffer)
void moe_route_h(const float* lo, const float* hi, int ldh, const float* bias, int M, int* ids, float* w,
                 cudaStream_t s);
// P4900 moe_route_plan (the dec kind, M ≤ kMoeDecMax, M ≤ the scratch's rows): moe_route (hi null: logits [M][ld]) or
// moe_route_h (hi non-null: halves at ld) and the dec kind's plan of the call (moe_experts' plan_count + plan_place, one
// chunk) in one launch of one CTA — the same ids / w and the same items / info / members into sc; the call's
// moe_experts then runs with planned = true (its plan skipped). Nothing may use sc between the two.
void moe_route_plan(const float* lo, const float* hi, int ld, const float* bias, int M, int* ids, float* w,
                    MoeScratch* sc, cudaStream_t s);
// z bf16 [M][ldz] (first 1536; ldz % 4 == 0), ids / w [M][10] (slot order; an id outside [0, 512) is left out) → this
// rank's partial routed latent part [M][ld] (first 1536; ld % 4 == 0): bf16 (one rounding of the fp32 sum) or fp32.
// dec = the step kind (decode / verify / draft: true, M ≤ 128; prompt chunk: false) — picks kernels, never bits.
// planned (dec only): sc already holds this call's plan (moe_route_plan over the same ids) — its two plan launches
// skipped.
void moe_experts(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                 bool dec, bf16* part, int ld, cudaStream_t s, bool planned = false);
void moe_experts_f32(const MoeExperts* E, MoeScratch* sc, const bf16* z, int ldz, const int* ids, const float* w,
                     int M, bool dec, float* part, int ld, cudaStream_t s);
// RMSNorm1536 of the all-reduced r (numerics above); ldr / ldo % 8 == 0
void moe_latent_norm(const bf16* r, int ldr, const bf16* w, int M, bf16* out, int ldo, cudaStream_t s);
// P4870 moe_lat_mix: the same norm, r2 (non-null) the peer's partial — the input bf16(float(r) + float(r2)) per element
// (the all-reduce's sum), written back over r — and z (non-null) nz columns a row set to −0.0 (ldr2 / ldz / nz % 8 == 0)
void moe_latent_norm_x(bf16* r, int ldr, bf16* r2, int ldr2, const bf16* w, int M, bf16* out, int ldo, bf16* z, int ldz,
                       int nz, cudaStream_t s);

// ---- building a layer (moe_upload's steps; the tests build synthetic layers with them) ------------------------------
// the 512 widths (2·K, moe_k2_any: w1 / w2 of each expert; FITQ kMoeFq3p5) and this rank's hidden n of each
// (moe_hidden_rank_ok(n): N_e / 2, or the rank's share of an uneven 128-block split; nullptr = all 3584) → device memory
// for the layer (packed matrices back to back in expert order, the suh / svh planes — FITQ: σ planes + f planes —, the
// expert table)
MoeExperts* moe_alloc(const int* k2_w1, const int* k2_w2, const int* n = nullptr);
// expert e's stored rank slices (int16 device memory: w1 trellis [96][n/16][8·k2_w1[e]], w2 [n/16][96][8·k2_w2[e]]) →
// its packed groups (fmt_exl3.cuh Grp: w1 [96/KT kg][n/32 np][kGW], w2 [n/16/KT kg][48 np][kGW]), stream-ordered on s
void moe_pack_expert(MoeExperts* E, int e, const int16_t* w1, const int16_t* w2, cudaStream_t s);
// the layer's vectors, expert-major fp16 (host or device memory): suh1 [512][1536], svh2 [512][1536]; svh1 and suh2
// each expert's n back to back in expert order ([Σ n] — [512][3584] when every expert is 7168) — synchronous
void moe_set_vectors(MoeExperts* E, const half* suh1, const half* svh1, const half* suh2, const half* svh2);
// FITQ layers (every expert kMoeFq3p5): instead of moe_set_vectors, host or device memory, synchronous —
//   sin1  [512][1536] fp16 ±1   w1's σ_in (the layer's one gate_up sign_in record, repeated a row an expert)
//   srow1 [Σ n] fp32, unit1 [512] fp32   w1's s_row (this rank's n_e rows, expert order) and unit
//   sout1 [Σ n] fp16 ±1          w1's out_signs
//   sin2  [Σ n] fp16 ±1          w2's σ_in (its sign_in record, this rank's rows)
//   srow2 [512][1536] fp32, unit2 [512]   w2's s_row and unit
//   sout2 [512][1536] fp16 ±1    w2's out_signs
// The kernels read f = fl(s_row · unit) (one fp32 rounding, made here) and the signs. Packed streams: moe_pack_expert
// with the stored U32 streams (w1 [96][n/16][28], w2 [n/16][96][28] — the same bytes as an int16 pointer).
// FITQ expert numerics (moe.cu FITQ section): EXL3's chains with the format's values — g = H128(acc · f1) · 2^-3.5 · σ_out1,
// xd = fp16(H128(h · σ_in2) · 2^-3.5), d = H128(acc · f2) · 2^-3.5 · σ_out2; acc = one fp32 MMA chain over k from +0
void moe_set_fitq(MoeExperts* E, const half* sin1, const float* srow1, const float* unit1, const half* sout1,
                  const half* sin2, const float* srow2, const float* unit2, const half* sout2);
// FITQ A8 (lossy: the model's serve.toml server.fitq_act "a8", cfg.extra["fitq_act"]): every FITQ layer's experts with
// activations int8 per (member row, 128-block) — kernels/fitq/fitq_dense.h's A8 contract, then the A16 epilogues (a
// prompt chunk: the up operand by token, the down's int8 rows made in the up's epilogue — the same bits as the decode
// kind's member rows). Set it at init before moe_scratch (the scratch then holds the decode kind's int8 operand rows;
// a prompt chunk's live in xh / xd); default off (A16).
void moe_fitq_a8(bool on);
// FITQ A8 in prompt chunks only (server.fitq_act "a8_prefill" with the model's kFitqMoePfA8): the prompt kind's calls of
// a FITQ layer as moe_fitq_a8's, the decode kind's A16. Set at init before moe_scratch, as moe_fitq_a8.
void moe_fitq_a8_prefill(bool on);
int moe_hidden(const MoeExperts* E, int e);   // expert e's n (this rank's hidden)
size_t moe_hidden_sum(const MoeExperts* E);  // Σ n over the 512 (svh1 / suh2 lengths)

// ---- tests (engine/tests/test_moe.py) --------------------------------------------------------------------------------
// the scratch of the last moe_experts call: members [P] (pair index t·10 + k of each member: experts ascending, pairs
// ascending inside), items int4 [info[0]] (expert, first member, count, 0), info [4] (items, used experts, members, 0),
// xh fp16 [xr][1536] / xd fp16 [xr][3584] (the last range's members m − m0; a dec call: every member, m0 = 0; a
// member's first n_e of its xd row written),
// y [P][1536] by pair: bf16 when ybf (P4845's form of the last call), else fp32
struct MoeView {
  const int* members;
  const int4* items;
  const int* info;
  const half* xh;
  const half* xd;
  const void* y;
  int xr;  // xh / xd rows
  bool ybf;
};
MoeView moe_view(const MoeScratch* s);
void moe_scratch_poison(MoeScratch* s, cudaStream_t st);  // xh, xd, y ← 0xff bytes (NaN): a skipped store shows
// expert e's W' as the kernels decode it from the packed groups: fp16 row-major, w1 [1536][n] / w2 (down) [n][1536]
// (FITQ: q − c, the fp16 MMA operand)
void moe_wprime(const MoeExperts* E, int e, bool down, half* out, cudaStream_t s);
int moe_k2(const MoeExperts* E, int e, bool down);  // its width (2·K)
// The last moe_experts call's used experts (an expert's first item) → acc[0] += their count, acc[1] += their bytes on
// this rank (packed w1 + w2 at their widths and n_e + the fp16 suh1 / svh1 / suh2 / svh2); acc device uint64 [2]. One
// CTA, a plain launch (waits for the plan), reads nothing the kernels write — the engine's expert-count probe
// (Engine::expert_count: step_prof --experts, the verify step's byte floor; DSV4.1's moe_count_used)
void moe_count_used(const MoeExperts* E, const MoeScratch* sc, unsigned long long* acc, cudaStream_t s);
// tests only (test_moe.py --stages, timing breakdowns; never set by the engine): the launches a moe_experts call issues —
// bit 1 the plan, 2 rot, 4 up, 8 down, 16 the combine (default 31: all); 32 (prompt chunk) each range's up and down
// grids once more over an empty member range (every CTA returns: what the grids cost alone)
void moe_test_stages(int mask);

}  // namespace PLUS_NS

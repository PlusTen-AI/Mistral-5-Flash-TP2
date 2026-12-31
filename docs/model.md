# Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) — what one forward pass computes

The math this engine implements, written from the model maker's serving code: Mistral's vLLM fork
`github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (model files
`vllm/models/mistral/mistral_large5/nvidia/`, config `vllm/transformers_utils/configs/mistral.py`; below `F/` = the model
folder, `cfg` = the config file). Checkpoint `mistralai/NemoChonk-Flash-422B-A24B-Preview` @ `418b84aa` (Mistral
format: `params.json`, `tekken.json`, 13 `consolidated-*` shards). The engine serves **Mia-AiLab's FITQ2 3.5bpw pack** of it (below,
"Precision"). The same fork, the same tokenizer file (`tekken.json` byte-equal to Nano's) and the same serving form as
Mistral 5 Nano; this page lists Flash's shapes and every place Flash's code path differs (fork `configs/mistral.py:373-384`
→ `mistral_bf16_mxfp4_mxfp8_routed_experts`). The fork does not run on GB10 (routed-expert backend capability 10.0 /
10.3, attention backend major 9 / 10) — the numbers below are its arithmetic, the kernels are ours. The torch forward of
this arithmetic is `tools/ref/m5f_fwd.py` (a copy of the conversion's `m5f.py`, checked bit for bit against the Nano
reference on Nano's config).

## Shapes

| | |
|---|---|
| hidden H | 5632; the residual is three bf16 streams (wide residual, `num_residuals` 3) |
| sublayers | 92 = 40 GDP mixers `M` + 12 DSA mixers `*` + 36 MoE `E` + 4 dense FFN `-`, pattern `M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-`; 52 blocks (mixer + at most one FFN): 4 `M-` (blocks 0, 1, 50, 51), 12 bare `M`, 12 `*E`, 24 `ME` (`common/layer_pattern.py:19-41`) |
| checkpoint index | `layers.i.*` = sublayer i; an `E`'s weights sit under its mixer's index, a `-`'s under its own (sublayers 1, 3, 89, 91) |
| vocab | 262,144 (tekken v15, 1,000 special ids) · bos 1 `<s>` · eos 2 `</s>` |
| GDP | 40 heads, q/k 128, v 64, 3 Householder updates a token, conv 4, mamba2 output gate, fp32 state [64][128]; **log decay clamped at −20** (`gdp.decay.lower_bound`) |
| DSA | MQA: 32 q heads × 256, one K and one V head × 256 (separate wk / wv), NoPE; indexer 8 heads × 128, top 2048, FP8 KV and FP8 keys |
| MoE | 512 routed (top 10) in a 1536 latent, expert hidden 7168, non-gated clamped ReLU²; 1 shared expert (hidden 7168) on H; **router bias in logit space** |
| dense FFN | hidden 22528, clamped ReLU² |
| draft | MTP: 1 layer (DSA + MoE, **no shortcut**), depth 3 (applied three times; the engine up to six — the stopping rules) |
| vision | Pixtral-style encoder, 30 layers × 2048, patch 14, image ≤ 1540, merge 2×2; adapter 2048 → 5632 → 5632 |
| context | 1,048,576 (`max_position_embeddings`, no rope in the text model) |

## Precision: the official path and our pack

The official Flash path (fork `F/mxfp4_routed_experts.py:534-563`): the trunk linears (GDP, DSA, indexer wq_b, latent
down / up, shared, dense, `mtp_linear`) are **BF16** with fp32 sums (the checkpoint has no `qscale_weight`, so the fork's
BF16 trunk path); the routed experts MXFP4 W4A8 (MXFP8 dynamic activations); the router an fp32 GEMM; the head fp32
logits (`head_dtype float32`); DSA KV and indexer keys FP8.

The engine serves Mia-AiLab's FITQ 2.0 pack of that checkpoint (`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`
@ `382e7a98`): `fitq_manifest.json` names each encoded tensor's code (fq3p5 / fq5 / fq6) and role; an encoded matrix is
trellis tiles `[K/16, N/16, W]` u32 with a per-row fp32 scale and the 128-point Hadamard rotations on its input and
output (the head: input only); every other tensor is the checkpoint's bytes. The pack carries no `params.json`: the
checkpoint's is `tools/ckpt_params.json`. In four MoE layers (14, 23, 28, 30) the pack's experts are narrower than
7168; TP2 splits them at a 128-block.

| tensors | in the pack | how the engine runs them |
|---|---|---|
| routed experts w1 / w2 | FITQ2 fq3p5 | decode, draft and verify rows **A16** (16-bit activations in the rotated basis, fp32 sums); prompt chunks **A8** (`server.fitq_act = "a8_prefill"`: int8 activations per (token, 128 columns), b12x's FP32 order); each expert's output rounded to bf16, the routing weight after it, the slots summed in fp32 in slot order (FlashInfer's finalize; kernels/moe) |
| GDP wq / wk / wv / wo_gate / wo, DSA wq / wk / wv / wo, latent down / up, shared w1 / w2, dense w1 / w2 | FITQ2 fq5 | the same two routes, bf16 out (common kernels/fitq) |
| indexer wq_b | FITQ2 fq6 | the same |
| `output` (head) | FITQ2 fq6 | A16, fp32 logits |
| MTP layer (`mtp_linear`, its DSA, indexer wq_b, latent, shared) | BF16 as stored | with the drafter sidecar (`tools/drafter_nvfp4.py`: `drafter.json` + `model-drafter-nvfp4.safetensors` beside the pack's hard-linked files) NVFP4 **W4A16** (modelopt stored form: e2m1 codes, e4m3 per 16, fp32 global; RTN = lin_make_nvfp4's quantizer; common kernels/linear, bf16 activations, fp32 sums); without it bf16 GEMMs as stored |
| MTP experts | MXFP4 as stored | MXFP4 W4A8, the official form (kernels/moe/moe_mx.h) |
| `output_draft` (the drafter's head copy) | — (the sidecar's, from the checkpoint's BF16 head) | NVFP4 W4A16, fp32 logits; without the sidecar the drafts use `output` |
| GDP w_decay / w_beta, conv, A_log, dt_bias, o_norm | BF16 as stored | bf16 GEMM, fp32 sums (`F/gdp.py:731-795`); the rest fp32 math |
| indexer wk, weights_proj, norms | BF16 as stored | bf16 (`F/indexer.py:616-623`) |
| router `gate`, `router_biases` | BF16, F32 as stored | fp32 GEMM = a bf16 MMA with fp32 sums (bf16 products are exact in fp32) |
| `tok_embeddings`, norms, read / write logits | BF16 as stored | bf16 / fp32 math |
| DSA KV, indexer keys | — | FP8 (`dsa.fp8_kv_cache`, `fp8_indexer` true): the trained format |
| vision tower | BF16 as stored | bf16 |

## Wide residual (`F/wide_residual.py:58-237`) — as Nano

Three bf16 streams `S = [x0, x1, x2]`, each [T, 5632]. The embedding row is copied into all three (`F/model.py:798`).
Every sublayer has a reader (`read_logit ρ[3]`) and a writer (`write_logit ω[3]`, `retention_logit κ[3]`), loaded as
fp32; static sigmoids, not an input-dependent mix.

```
read:   f_s = bf16(σ(ρ_s));   mix = fma chain over s = 0,1,2 of f_s·x_s   (fp32)
        a = bf16( bf16(mix)·rsqrt(Σ bf16(mix)²/H + 1e-5) · w )            (RMSNorm, fp32 math, div_rn, no fp-fusion)
write:  ret_s = fma(σ(−κ_s), −0.1, 1)         (max_forget 0.1)
        x_s' = bf16( fma(u, 2·σ(ω_s), fl(x_s·ret_s)) )      u = the sublayer's output (+ extra) in fp32
final:  h = bf16(RMSNorm(bf16(Σ f_s·x_s)))  with `wide_residual_readout.read_logit` and `norm.weight` → head
```

The reader's factors are `div_rn(1, 1 + expf(−x))`; the writer's and the retention's Triton `tl.sigmoid` (ex2.approx +
div.full); the writer's 2·σ(ω_s) and ret_s stay fp32.

## Block order (`F/model.py:415-575`) — as Nano

For an `ME` / `*E` block, S the three streams:

```
a  = RMSNorm_attn(Read_attn(S))            attention_norm, attention_connection.reader
c  = RMSNorm_short(Read_short(S))          shortcut_moe_pre_norm, shortcut_moe_reader  (same S: before the mixer)
m  = Mixer(a)                              GDP or DSA
S1 = Write_attn(S, m)                      attention_connection.writer
f  = RMSNorm_ffn(Read_ffn(S1))             ffn_norm, ffn_connection.reader  → shared expert only
shared = W2·act(W1·f)
routed = MoE(c)                            depends only on S, not on the mixer
S2 = Write_ffn(S1, routed + shared)        fp32 sum, one rounding at the write
```

A `M-` block: `S1`, then `f` → dense FFN → `Write_ffn`. A bare `M`: `S1` only.

## GDP mixer (`F/gdp.py`, `F/gdp_decode_prep.py`, `F/gdp_log_decay.py`)

40 heads; TP2 = 20 heads a rank (contiguous halves). Weights: wq [40·128], wk rows [h][j][128], wv rows [h][j][64],
j = 1..3; w_beta rows [h][j] (120), w_decay [h] (40), wo_gate [h][64]; `o_norm.weight` [40·64] (a 64-vector a head);
`decay.A_log`, `decay.dt_bias` BF16 [40] (fp32 in use).

```
[q | k1..3 | v1..3 | z] = x·[wq; wk; wv; wo_gate]ᵀ            bf16, fp32 accumulate (pack: four FITQ2 linears)
[d | b]                 = x·[w_decay; w_beta]ᵀ                 bf16 out (as stored)
q, k, v                 = SiLU(causal_conv4(·))                fp32 products, tap order; bf16 out
g_h   = max(−exp(A_log_h)·softplus(d_h + dt_bias_h), −20)      fp32 (softplus linear above 20; decode / verify torch's
                                                               log1p(exp(x)), prefill log(1 + exp(x))) — Flash's lower bound
                                                               (F/gdp.py compute_log_decay → clamp_min; Nano has none)
β_hj  = σ(b_hj)                                                fp32
q̂ = q/√(Σq² + 1e-6)·128^−½ ;  k̂_j = k_j/√(Σk_j² + 1e-6)
S ← e^g·S                                                     once a token
for j = 1, 2, 3:  δ_j = β_j·(v_j − S·k̂_j);  S ← S + δ_j·k̂_jᵀ  (S [64][128] fp32)
o = S·q̂;  u = o·(z·σ(z));  y = bf16(w_h ⊙ u·rsqrt(mean₆₄(u²) + 1e-5))
out = y·woᵀ                                                    row-parallel, all-reduce bf16
```

The block above is the fork's decode (FlashInfer Cake / FLA fused_recurrent: the token recurrence in fp32). Its prefill
on the Blackwell server path (SM100/103: `F/gdp.py:705-707` `prefills_in_cudnn`, the official numerics, CLAUDE.md §1 ②)
is cuDNN Frost (`gated_delta_net_prefill_cudnn_in_pool`, `F/gdp.py:229-394`; the log decay bounded at −20 outside the
kernel by `F/gdp_log_decay.py`, then Frost's log_gate path): the token expanded to its 3 updates, chunks of 64 updates,
64-token blocks, bf16 q̂ / k̂ (l2norm kernel, x·rsqrt(Σx² + 1e-6)), bf16 M = (k̂·k̂ᵀ ⊙ decay)·β, a blockwise bf16 inverse
(8×8 Gauss–Jordan in fp32, then 16 / 32 / 64), bf16 T⁻¹·β, A, S, Y = v − bf16(K·S) (bf16 subtraction), U and decayed U,
fp32 sums and fp32 state. Its FLA branch (`F/gdp.py:160-210`) is for the other GPUs (Hopper, sm_12x) — not the
reference. Ours (P2966 gdp_pf_chunk, `kernels/delta/delta_pfc.cuh`): Frost's rounding points on mma.sync, the chunk grid
fixed at position 0; the reference with `--gdp-pf frost` (`tools/ref/m5f_ref.py` → m5f_fwd.py's opt-in frost_core).

State a sequence (a rank, 20 heads): S 20·64·128·4 B = 640 KiB a layer, conv 14,080 channels × 3 × 2 B = 82.5 KiB a
layer → 40 layers 28.2 MiB; verify records 16 rows × 74,320 B a layer → 45.4 MiB.

## DSA mixer (`F/sparse_mqa.py`, `F/sparse_mqa_triton.py`, `F/sparse_mqa_fp8_cache.py`, `F/indexer.py`)

```
q [32×256], k [256], v [256] = (wq, wk, wv)(a)               no q/k norm, no bias, NoPE
KV row (528 B): [K e4m3 ×256 | V e4m3 ×256 | 4 fp32 scales, one per 128]   s = 2^ceil(log2(amax/448))
iq  = wq_b(LayerNorm₅₆₃₂(a; w, b, 1e-6))  [8×128]
ik  = bf16(LayerNorm₁₂₈(wk·a; w, b, 1e-6))
w_h = fp32(bf16(weights_proj·a))_h · s_q,h · 128^−½ · 8^−½     (the head count in the scale: 8)
iq, ik → e4m3 with one pow2 scale per 128; keys 132 B a token (64-token blocks)
logit(t, j) = s_k,j · Σ_h w_h · ReLU(q8_h·k8_j)      fp32, j ∈ [0, t]
sel = top-2048(logit) (all rows when t + 1 ≤ 2048); ties → ours: higher score, then lower index
o   = softmax(q·Kselᵀ / 16)·Vsel                     fp32 QK, base-2 online softmax, bf16 P × V, fp32 accumulate;
                                                    o · rcp.approx(l) (FlashMLA's fast-math build)
out = wo(o)                                          TP2: each rank's 16 heads' partial rounded to bf16, the two
                                                    summed in fp32, one rounding (the fork's o_proj at TP 2)
```

All 12 DSA layers are `full` (own indexer), nothing shared. Bytes a token: KV 12 × 528 + keys 12 × 132 = 7,920 B (+ the
MTP layer's 660 B); 2M tokens 17.2 GB, 8.6 GB a rank under the position split.

## MoE (`F/moe.py`, `F/mxfp4_routed_experts.py`)

```
l      = gate·c (fp32)
key_e  = l_e + bias_e                                        Flash: router_bias_space "logit" (cfg:588, F/moe.py:79,183)
top-10 of 512 by key, descending; ties to the lower id
w_k    = σ(l_k) / Σ_10 σ · 3.16                              fp32
z      = routed_expert_down_proj · c                         5632 → 1536, bf16
r      = Σ_k w_k · E_k(z),   E(z) = w2 · act_e(w1 · z)        w1 [7168, 1536], w2 [1536, 7168]; E_k(z) bf16 (GEMM2's
                                                             output), w_0·y_0 then fp32 fma in slot order (FlashInfer)
[TP2: all-reduce r, bf16]
routed = routed_expert_up_proj · RMSNorm₁₅₃₆(r)              vLLM unfused RMSNorm (two roundings), 1536 → 5632
act_e(x) = ReLU(16·tanh(x·fl(1/16)))²                        experts: fp32 (FlashInfer's epilogue form)
act(x) = bf16( ReLU(16·tanh(x_f32·fl(1/16)))² )              dense / shared form on the bf16 w1 output (F/mlp.py:32-35)
```

Routed + shared (both bf16) are summed in fp32 by the wide-residual write, one rounding.

## Dense FFN, head

Dense: `W2·act(W1·f)`, 5632 → 22528 → 5632. Head: `logits = h·outputᵀ` in fp32, vocab 262,144, no softcap.

## MTP drafter (`F/mtp.py`; fork spec decoding `vllm/v1/worker/gpu/spec_decode/`)

One module (`mtp_layers.0`), applied 3 times (`num_speculative_tokens` 3, card; the engine applies it up to 6 times, each
round's count the stopping rules' — model.h kMtpDrafts). Single residual stream, no rope.
**No shortcut** (params.json `mtp` has no `shortcut_moe`; `cfg:898`, `F/mtp.py:61-65,178-189`): the router and the latent
down read the post-attention norm output, as the shared expert does.

```
e = mtp_norm_e(embed(x_{p+1}))   (at image rows: the image embedding)
h = mtp_norm_h(h_p)              h_p = the target's head input of row p; later steps: g of the previous step
u = mtp_linear([e ‖ h])          11264 → 5632
r = bf16(u + DSA(attention_norm(u)))   own KV + own indexer, NoPE
n = ffn_norm(r)
f = bf16(MoE_routed(n) + shared(n))
g = mtp_norm(bf16(f + r))
draft logits = head(g)           ours: the pack's 4-bit `output_draft` (FITQ pack: the drafter sidecar's NVFP4 copy of
                                 the checkpoint's BF16 head; the official: the target's head)
```

The MTP's norms are unfused vLLM RMSNorm, two roundings; its additions bf16. `mtp_linear` under TP2 is RowParallel,
input_is_parallel: rank 0 multiplies the e half, rank 1 the h half, the partials all-reduced. Step 0 runs over every row
of a target step; steps 1–2 their own rows at q.pos − 1 + k, each selecting with its own indexer query. Drafts are
argmax / drawn from the draft logits; acceptance `standard`. MTP KV rows FP8 (the fork's global KV dtype).

## Vision (`vllm/model_executor/models/pixtral.py`, ML5 wrapper `F/model.py:1217-1253`)

```
patches 14×14×3 → patch_conv (588 → 2048, no bias) → ln_pre (RMSNorm 1e-5)
30 × [ x += wo·Attn(RMSNorm(x)) (16 heads × 128, 2D rope θ 1e4);  x += w2·(silu(w1·n) ⊙ w3·n) (6144) ]
pre_mm_projector_norm → 2×2 merge (8192) → patch_merger 8192 → 2048 → w_in 2048 → 5632 → GELU(tanh) → w_out 5632 → 5632
tokens: ([IMG] × w + [IMG_BREAK]) × h, last → [IMG_END]; one token per 28×28 px
```

TP2: the tower on rank 0 only; rank 1 writes zeros at the image rows before the vocab-split embedding's all-reduce.

## Chat format — as Nano (mistral_common 2.0.0rc1, tokenizer v15; the same tekken.json)

```
<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]
[AVAILABLE_TOOLS]json(tools)[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   ← before the FIRST [INST] only
[INST]user[/INST][THINK]reasoning[/THINK]answer or [TOOL_CALLS]name[ARGS]{json}…</s>
```

`reasoning_effort` ∈ {low, high, max}, default high; no off. Sampling (card): T 1.0, top_p 1.0, min_p 0.005. eos `</s>`.

## Official serving (model card) — what the engine takes

| | card / fork | here |
|---|---|---|
| speculative decoding | MTP, `num_speculative_tokens` 3 | the MTP layer, ≤ 6 drafts a round by the drafter rule (no fixed count; drafts 4 … 6 only after confident ones) |
| parsers | `--reasoning-parser mistral --tool-call-parser mistral` | the fork's parser (`server/chat_model.py`) |
| effort | low / high / max, default high | the same + the server's off form |
| context | `--max-model-len 1048576` | 1M |
| sampling | T 1.0, top_p 1.0, min_p 0.005 | the same defaults |
| kernels | SM100 FlashMLA sparse MQA, CuTe MXFP4 MoE, cuDNN GDP | not on sm_121 — ours |
| TP | `--tensor-parallel-size 4` | TP2 (two GB10) on the FITQ2 pack |

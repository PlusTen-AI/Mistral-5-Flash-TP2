# Engine design — Mistral 5 Flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it. The engine is Mistral 5 Nano's
(the same family: its frame, caches, scheduler, drafter and chat side) with Flash's shapes and a FITQ2 pack.

## Precision: Mistral's serving math on a FITQ2 pack

The served weights are Mia-AiLab's FITQ 2.0 pack of `mistralai/NemoChonk-Flash-422B-A24B-Preview` @ `418b84aa`
(`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` @ `382e7a98`: `config.json`, `fitq_manifest.json` — each
tensor's code and role —, `tekken.json`, `model.safetensors.index.json`, `model-*` files), with the drafter sidecar
beside it. The math is that of Mistral's own serving code, its vLLM fork `Mistral5-NemoChonk-Preview` @ `16916ca8`;
the encoded matrices run on the pack's values, every other tensor as the checkpoint stores it.

| tensors | in the pack | how they run |
|---|---|---|
| routed experts (512 a layer, w1 / w2 in a 1536 latent, clamped ReLU² between, non-gated) | FITQ2 3.5 bits | `kernels/moe`: the trellis decoded in registers in the 128-point Hadamard basis (common `kernels/expert/fmt_fitq.cuh`), fp32 accumulate — decode, draft and verify rows on 16-bit activations, prompt chunks on int8 activations per (token, 128 columns) (`server.fitq_act = "a8_prefill"`); the clamped-ReLU² as FlashInfer's epilogue (fp32); each rank's half of the hidden; the routing weight after w2, the slots summed in fp32 |
| GDP wq / wk / wv / wo_gate / wo, DSA wq / wk / wv / wo, latent down / up, shared w1 / w2, dense w1 / w2 | FITQ2 5 bits (indexer wq_b 6 bits) | the common `kernels/fitq` (generation: bf16 activations, fp32 accumulate, bf16 out; prompt chunks: int8 activations on the int8 tensor cores, b12x's FP32 order); the dense / shared activation a bf16 pass after w1 (`kernels/glue` relu2c) |
| GDP β / decay projections, the indexer's key and head weights | BF16 | `kernels/linear` bf16, fp32 accumulate; decode reads P4680's lossless 12-bit copy |
| router `gate`, `router_biases` | BF16, F32 | bf16 MMA with fp32 accumulate = the fork's fp32 GEMM; logit + bias for the choice only (Flash's logit-space bias), top-10 with ties to the lower expert, the weights σ / Σσ × the routed scale in fp32 |
| `output` (head) | FITQ2 6 bits | vocabulary halves, fp32 logits |
| `tok_embeddings` | BF16 | vocabulary halves |
| norms, the wide residual's logits, A_log, dt_bias | BF16 | fp32 math in a fixed order |
| DSA KV, index keys | — | FP8, the model's own cache formats: a 528-byte [K \| V] row and a 132-byte key a token and layer |
| vision tower (Pixtral-style, 30 layers × 2048) | BF16 | `kernels/vision` with the common vit attention at head dim 128, bf16 linears |
| MTP drafter | BF16 linears, MXFP4 experts (as the checkpoint) | the drafter sidecar (`tools/drafter_nvfp4.py`): its ten linears and `output_draft` (a copy of the checkpoint's head) NVFP4 on bf16 activations, the experts MXFP4 as stored; drafts only, the target checks every token |
| ablit sidecar (optional) | Blackfrost's NemoChonk-Flash-422B-A24B-Derisked: 80 BF16 matrices W′ = W − c·q·zᵀ (GDP / DSA `wo`, latent up, shared `w2`, blocks 18–49) | `model-ablit-r1.safetensors` + `ablit.json` (`tools/ablit_sidecar.py`: the rank-1 terms of W′ − W, FP64 → fp32 q, z, c): after each of the 80 linears y −= c·q·(z·x) on the bf16 input (`kernels/glue` r1_apply, one CTA a row, fixed sum order; a row-parallel linear's partial gets its own input half's share before the all-reduce); the pack untouched, the drafter's layer not edited |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step. Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the
same token. Prefill kernels sum in their own fixed order — the same rounding points, deterministic, but not decode's
last bits; they are held to the reference gate instead (below).

## TP = 2

- **DeltaProduct mixers** (40): heads 0–19 on rank 0, 20–39 on rank 1, the checkpoint's row order. Each rank's states
  ([20][64][128] fp32 a layer), convolution rows and verify records stay on that rank. The input projections are split
  by heads (output halves), the output projection by its input columns: one bf16 all-reduce a layer.
- **DSA mixers** (12): one K and one V head serve 32 query heads, so every head runs on both ranks; the cache is split
  instead — each rank keeps the KV rows and index keys of half the positions. The indexer runs on both ranks over its
  own half, the ranks agree on each row's top-2048 threshold (P2971), and the attention partials of the two halves
  are merged. `wo` runs on both; no all-reduce.
- **MoE** (36): the routing path (router, latent down, norm, up) on both ranks — they route alike; every routed expert
  and the shared expert by halves of their 7,168 hidden (w1 by output columns, w2 by input rows, at 128-boundaries: a
  FITQ cut is the same linear's part; the pack's narrower experts in four layers split at a 128-block): the latent partial and the shared partial share one all-reduce (P4670).
- **Dense FFN** (4): w1 by rows, w2 by input columns, one all-reduce. **Embedding and head**: vocabulary halves; a
  rank's tokens outside its half are 0 rows, so the embedding's all-reduce gives the exact rows.
- **Vision tower**: every layer split by columns — 8 heads a rank, half of `wo`'s, `w1`/`w3`'s and `w2`'s outputs;
  row all-gathers (copies) join the halves before `wo`, the residual adds and `w2`, in 2048-row chunks under the next
  chunk's work. Every value is the one-GPU tower's (same chains), at half its FLOPs a rank; each rank holds 1.5–1.6
  GiB of it. Rank 1 runs the merger and the adapter; rank 0 writes zero rows at the image positions, and the
  embedding's all-reduce adds rank 1's.
- **MTP**: `mtp_linear` as the fork splits it (rank 0 the embedding half of its input, rank 1 the hidden half); its
  DSA, indexer, router and latent replicated, its experts as the trunk's.
- Every all-reduce sums the ranks' partials in rank order.

## The wide residual and the MoE shortcut

The residual is three bf16 streams. Every sublayer reads them with static sigmoid weights, then RMSNorm; writes back
with static weights and retention. A sublayer's write, the next read and its norm are one kernel (`kernels/wres`), as
the fork fuses them (the next linear takes the bf16 rows). The routed MoE path reads the streams from
before its block's mixer (the shortcut); the shared expert reads after the mixer; routed and shared are added in fp32
and rounded once in the write.

## The two ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on both nodes: rank 0 (the head) serves HTTP and
  runs the scheduler, rank 1 replays rank 0's engine calls over a command link on the cable. At start the ranks compare
  a digest of settings, engine switches (`M5F_PATCHES`, …) and sources and refuse to run if they differ. If either goes
  away, both go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, the only
  thread that calls the engine.
- **Chat side** (`server/chat_model.py`, `server/m5f_proto/`): the checkpoint ships no Jinja template. `mistral_common`
  2.0.0rc1's v15 path is ported: the OpenAI request conversion, the normalizer (merged turns, tool results ordered by
  their calls), the validator and the instruct encoder — tool definitions and the model settings before the first
  `[INST]`, images first in their message, each piece tokenized on its own. The tokenizer is built in memory from the
  checkpoint's `tekken.json` (its 1,000 special ids, the tiktoken merges); client text is encoded without special
  tokens, so text spelling one stays text. The ids equal the official encoder's on every tested conversation (tools
  and their results, efforts, images, continuations). A raw prompt (`/v1/completions`, `/tokenize`) gets `<s>` before
  it, as vLLM's Mistral tokenizer does.
- **Reply parser**: the fork's Mistral parser on token ids, streaming and not — the reply opens its own `[THINK]` block,
  reasoning until `[/THINK]`, then content; `[TOOL_CALLS] name [ARGS] {…}` a call, its arguments the first JSON value,
  typed by the tool's schema; `</s>` ends the reply.
- **Efforts**: the encoder has low / high / max, default high, and no off. `none` (or `enable_thinking: false`) is the
  high prompt with an empty, closed `[THINK][/THINK]` after the last `[/INST]` — the ids the official encoder writes
  when it continues such a turn; `minimal` / `low` → low, `medium` / `high` / not sent → high, `xhigh` / `max` → max. The
  settings block sits before the first `[INST]`, so changing low / high / max between turns reads the prompt again from
  there; off and high share all but the last two tokens.
- **Images**: `mistral_common`'s preprocessing ported (`server/media.py`, `cv2.resize` INTER_AREA written again in numpy:
  the same pixels bit for bit), 28-pixel tokens, `[IMG_BREAK]` a row, `[IMG_END]` last; in user messages and tool
  results. The tower runs on both ranks before the prompt chunk that holds the image.
- **Model hooks** (`server/model.py`): what the server needs from the model (the world, limits, the memory estimate,
  the drafter, the verify rows and the round-cost table) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`, 16): each running request holds one; prompts are read in 12,288-row prefill chunks (`server.chunk`), prompts
  that need several chunks taking turns one chunk each; while others decode, one decode round runs after each prompt
  call.
- Decode is a speculative round over every decoding sequence: the drafts for each are verified in one target step, the
  accepted tokens plus the target's own next one are emitted, the caches roll back to the accepted length, and the next
  drafts are made. Greedy requests get plain decoding's tokens, sampled ones the same distribution (P016 block
  verification for T > 0).
- Verify lengths: a sequence's drafts a round from their own confidence (P684; P809 for greedy sequences) and the
  round's cost from a table measured on this engine at 1, 4 and 16 sequences (P3006) — one rule at every temperature,
  no fixed count; every rule keeps the output distribution.
- Forced tokens: the thinking budget and loop guard (counted inside the reply's `[THINK]` block only) and
  `tool_choice` forcing — a forced call opens right after a closed thinking block, or at the reply's first token when
  the reply does not think.
- Tool-call grammar (P808, xgrammar 0.2.9 in the image): a call is drawn under its grammar — `[TOOL_CALLS]` name
  `[ARGS]` JSON, the two markers their token ids; `required` / named from the forced opening on (the tool's schema),
  `auto` from the `[TOOL_CALLS]` the model writes to the reply's end (a declared tool, any JSON object unless the tool
  says `strict: true`). The server's matcher sends a mask for each verify row along the drafts; the drafts stay on.
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches — the 12 DSA layers' and the MTP layer's [K | V] rows and index keys, half the positions a rank —
  are counted by P125 `kv_pool` in 2 MiB chunks: 4,290 B a token on each node, so 9 GiB (`server.kv_pool_gib`,
  provisional) ≈ 2.25M tokens shared by the slots. A request is placed when the pool holds its prompt and its output
  reservation; a 1M-token request takes ≈ 4.3 GB a node.
- What only moves forward is the DeltaProduct state: fixed in size, ≈ 73.6 MiB a slot a rank (the 40 layers' states
  and convolution rows, and records of 16 rows so a verify can roll back).
- **Prefix checkpoints** (P146): a slot copies its DeltaProduct state at the prompt's end and at points inside it
  into buffers all slots share (least recently used first); a prompt that leaves the history part-way (an agent that
  drops the last reasoning, an edited message, the turn after a thinking-off reply) restores the longest one at or
  below the common prefix and reads only the rest. A thinking-off prompt keeps its end checkpoint before the empty
  `[THINK][/THINK]`, so the next turn reuses all of it. The point 1,024 tokens before a prompt's end is saved inside
  the prefill step that reads past it (`server.checkpoint_inside`, the engine call `fill_ckpt`, at a multiple of 64 —
  the index keys' 64-token rows): each DeltaProduct core call splits at that row and its state is copied between the
  pieces; every other cache is one row a position. The step is not cut in two, so a cold prompt reads one step fewer
  (first token 8K 1.35 → 1.25 s, 16K 2.46 → 2.33 s); a restore there plus the rest gives the cold read's logits.
- Rollback after a verify: the DSA rows are addressed by absolute position, and the DeltaProduct layers commit the
  accepted rows from their records. Nothing is recomputed.
- **Memory**: the step CUDA graphs up to 176 (least recently used out), reserved at start; new requests wait while a
  node has under 3 GiB available and get HTTP 503 under 2 GiB; the start checks each rank after the pool with the
  graphs, the HTTP process and a dip reserved.

## Speculative decoding (`engine/src/model/mtp.cc`, `kernels/mtp`)

- **Drafter**: the checkpoint's MTP layer with the sidecar's NVFP4 linears — embedding and hidden normed and joined by
  `mtp_linear`, a DSA layer with its own indexer, a latent MoE (no shortcut, MXFP4 experts as stored) with its shared
  expert, the sidecar's NVFP4 copy of the head (without the sidecar: the BF16 linears and the target's head) — applied
  up to six times a round: the card's `num_speculative_tokens` 3 is its
  trained depth, and the stopping rules draw drafts 4 … 6 only after confident drafts (one sequence: Π q ≥ 0.60;
  more: the round-cost table's value, measured on this engine). Each pass writes its own KV row and index key at its position and picks its own top 2048
  (no index sharing). Its norms and adds keep the fork's bf16 rounding points.
- **Draws**: every target draw and every draft use the same noise, a function of seed, position and token; the MTP
  draws its drafts from its own logits when a sequence samples. A round keeps the drafts the target's own draw equals,
  so the emitted tokens are plain decoding's at every temperature.
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history, or
  of the request's `prediction`, verifies the up to 15 tokens that followed it there in place of the drafter's; a wrong
  copy only costs rows.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `gdp` | the DeltaProduct core on the rank's 20 heads (the log decay clamped at −20): convolution, L2-normed keys, three Householder updates a token, decay, the mamba2 output gate; decode and verify rows with their records and commit; the prefill in 64-update chunks (P2962, P2966, the common `kernels/delta`) |
| `dsa` | the indexer (key rows, query, scores, the top-2048 select: dense, sampled bound P2110 / P2113 / P2972, prefix; the 8-head score in the common `kernels/idxsel`), the threshold agreement between ranks (P2971), the sparse MQA over FP8 [K \| V] rows (decode and the prefill core P2970, the common `kernels/latent`), the partials' merge |
| `moe` | router and top-10 (logit-space bias), the latent norm, the routed experts' FITQ2 (the common `kernels/expert` fmt_fitq tiles; A16 generation, A8 prompt chunks), the experts' and the shared expert's partials in one all-reduce (P4670) |
| common `fitq` | the FITQ2 dense library (every trunk linear and the head): generation A16, prompt chunks A8 |
| `wres` | the wide residual's fused write + read + norm |
| `mtp` | the drafter's own norms and adds (vLLM's non-fused rms_norm, bf16 adds) |
| `vision` | the tower's ops: patch embedding, 2D rotary, the 2×2 merger and adapter; attention in the common `kernels/vision` |
| `glue` | the vocabulary-half embedding, the dense / shared clamped ReLU² (relu2c) |
| common `linear`, `sample`, `comm`, `misc` | bf16 / 12-bit linears, sampling and `spec_accept` (P016), the RDMA collectives, decode PDL and small glue |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant and has an off switch: `[patches] name = false` in `serve.local.toml`, or
`M5F_PATCHES="+name,-name"`. A patch that changes arithmetic must give the base's bits — each kernel patch held against
its base kernel bit for bit in its unit test, and the whole default set against recorded stage hashes
([patch_check.py](../engine/tests/patch_check.py), `golden/`). Patches that change only the drafts or how many are
verified keep the output distribution. Patch numbers are one list across the plus engines (common 1–999, formats
1000s, blocks 2000s, drafters 3000s, model-only 4000s); this engine's own are its blocks' (P2110, P2113, P2960–P2992),
the FITQ decode P1401, the drafter's P3006, and the model-only P4670, P4671 and P4680–P4685.

## Communication

The code: `engine/src/core/comm.*`, `engine/src/kernels/comm/`.

- **The cable.** At every start the route to `cluster.worker_addr` gives the interface, this node's address, the RDMA
  device and its RoCE v2 GID; the other half of the same ConnectX-7 port is found on both nodes and used as a second
  rail.
- **Transport** (P001): one-sided RDMA WRITEs on both rails with a CPU proxy, no SMs; all-gathers too (P076). Small
  calls go as a planned low-latency path (P118–P120), large ones through copy-engine staging (P131).
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260); in lanes the
  replicated per-row projections run sequence-parallel on each rank's half of the rows (P261).
- With `cluster.weights_on = "head"` the worker reads its half of the weights from the head over the same cable while
  loading (`cluster.weights_port`).

## Numerics against the reference

The reference is Mistral's vLLM fork @ `16916ca8` (`vllm/models/mistral/mistral_large5/nvidia/`), with `mistral_common`
2.0.0rc1 for the chat and the image preprocessing. The fork does not run on GB10 (its expert backend needs capability
10.0 / 10.3, its attention backend 9 or 10), so its arithmetic is written out in plain PyTorch
([tools/ref/m5f_fwd.py](../tools/ref/m5f_fwd.py)) and run on the pack's weights decoded in torch
([tools/ref/fitq2.py](../tools/ref/fitq2.py), [tools/ref/m5f_ref.py](../tools/ref/m5f_ref.py); the vision tower [tools/ref/m5f_vision_ref.py](../tools/ref/m5f_vision_ref.py)),
the fork's DSA Triton kernels copied verbatim as the op reference of the DSA unit test. The rounding points follow it
([model.md](model.md)): the bf16 streams with the fused read / write, the FITQ2 matrices on the pack's values (16-bit
activations, fp32 sums), the bf16 P of the sparse attention, the experts' fp32 epilogue, the fp32 router and logits, the MTP's
non-fused norms and bf16 adds.
Where the engine differs, on purpose:

- the sparse attention's softmax is online over key tiles (the reference takes a row's max at once) — the same
  function, its last bits its own;
- every all-reduce is a rank-order sum of the partials (the fork's collectives have their own order);
- where the fork leaves a choice open (ties, sum orders), the engine fixes one rule.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs both ranks on a short prompt and a long document:
layer by layer and by the final logits, the whole prompt in one step and in chunks, the cached decode path, a drafter
round, and greedy draft rounds against plain greedy decoding. The engine's FITQ kernels compute in the rotated basis
(after the 128-point Hadamard), the reference with the decoded weights — the same linear, their own roundings. The
int8 prompt chunks (`a8_prefill`) are judged against the reference in the same arithmetic (`m5f_ref.py --act a8`) and
by their logits against the 16-bit reference within the recorded floor.

## Phases

1. **Runs and answers correctly** — every kernel in its format, plain collectives. The gate: the engine against the
   reference forward layer by layer on both ranks, then greedy decoding and draft rounds.
2. **Speed** — measured with the common step profile on the pair, then patches that keep the bits.

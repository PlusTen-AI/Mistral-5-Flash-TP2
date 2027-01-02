# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.0.38 — 2027-01-02
- fixed an intermittent start hang (both ranks stuck in the warm-up's first 4-request draft round): the buffer that makes every rank verify rank 0's draft count was zeroed on a stream not ordered with the exchange, so one rank could read zeros and verify a different number of rows than the other
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.37 — 2027-01-02
- a new prompt is read in whole chunks again while other replies decode (1.0.36's 6,144-row pieces undone): pieces cut the longest stall of a running reply (3.39 → 1.99 s) but re-read the weights each step, so the same work took ~5 % longer and the new prompt's first token came later — worse for agent use
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.36 — 2027-01-02
- smoother streams under load: while other replies decode, a new prompt is read in pieces of 6,144 rows with a decode round after each (decode_chunk) — SparkModelBench P6 c4: longest stall of a running reply 3.39 → 1.99 s, the four-prompt wall 33.6 → 35.4 s, the same output
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.35 — 2027-01-01
- speed: long prompts: the indexer's score pass puts 8 rows of one head on the MMA tile (P2127 idx_score_hs) — the same scores and lists; an 8,192-token chunk at 122,880 −31 ms, at 245,760 −67 ms
- fix: `server.fitq_act = "a16"` works again — its prompt steps no longer stop (P4861 / P4827 / P4828 need the int8 operand and are off under a16), and short prompt steps no longer come out wrong run to run (gemm_wt let the next projections' kernels start under it and rewrite its workspace; now its PDL trigger comes after its epilogue, P1434 fitq_wt_end)
- fix: a follow-up to a request that stopped on its first token is read from the slot's checkpoint on the 64-token grid instead of in place (CONTINUE_ALIGN 64) — the same bits as a fresh read of the same text
- common: FITQ `FitqModel::wt_end` (P1434, default off: no change) — gemm_wt's programmatic-launch trigger after its epilogue instead of at its start
- common: server: `CONTINUE_ALIGN` (server/model.py, default 1: no change) — a slot whose history ends at its last prompt's end off a multiple of it is restored from its checkpoint instead of continued in place
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.34 — 2027-01-01
- speed: P4861 gdp_owo on again, now chosen by row kind: every prompt step (any size, cold or from the prefix cache) takes the whole-wo form, generated rows the halves — the same reply cold or warm; an 8,192-token chunk −23 / −32 ms at 0 / 122,880, 0.16 GiB a rank more weights
- speed: long prompts: the indexer's top-2048 pick takes a small pilot and one pass (P2126 idx_tight; a rare short row is redone in full) — the same picks; at 122,880 the pick 221 → 165 ms an 8,192-token chunk
- common: server: `response_format` together with `tools` is no longer refused (400): with `tool_choice` required or a named tool the call is forced and the schema set aside; with `auto` on engines that guide calls the reply is either a call or the schema's JSON
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.33 — 2027-01-01
- fix: a prompt read again from the prefix cache now gives the same reply as the first, cold read — P4861 gdp_owo off by default (its whole-wo form ran only in large prompt steps, so a short step after a restore rounded the GDP output differently); prefill ≈ +1 % (+16 / +30 ms an 8,192-token chunk at 0 / 122,880), 0.16 GiB a rank less weights
- common: server: a re-sent request with logprobs or logit_bias reuses the prompt's saved end state, so it gets the same reply as the first send (it recomputed the last prompt token in another step form)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.32 — 2026-12-31
- common: rank 1 no longer keeps a second CPU core spinning while it serves (the command link's awake child removed; rank 0's wait at a round's first collective back to ~0.5 ms, as with the spin alone)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.31 — 2026-12-31
- common: README: banner at the top, Performance right after the summary
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.30 — 2026-12-31
- fix: with several slots, a request that began right after a copy round that went on (P168 copy drafts: the reply repeating earlier text, its drafts left for the next round) could stop both ranks with `[mtp] draft: slot A / rows of slot B` — the new request's first drafts had replaced the rows the waiting drafts read. Those drafts are now made first, from the request's own rows; the tokens are the same (reported by legendwind in #1 and magnetism87 in #2; the test scene follows #4).
- fix: an image prompt step is cut at 8,192 rows (`MEDIA_STEP_ROWS`). A step holding image rows runs without prefill lanes, so with the 12,288-row chunk (and the last piece's 64 extra rows) it could pass the linear kernels' 8,192-row limit and stop both ranks with `[linear] M … > 8192`. Prompts without images keep their steps; rows keep their bits whatever step they fall in, so the tokens are the same (reported by magnetism87 in #6, with a fix proposed in #7).
- common: fix: a sequence-parallel prefill lane with fewer rows than ranks (TP2: a one-row last lane, e.g. 1,025 rows in lanes of 256) left its transfers unjoined until their ticket came round again (`[comm] 64 collectives outstanding`); such a lane's transfers are now joined right after they are issued. Since 1.0.21 Flash runs a lane of ≤ 64 rows without sequence parallelism, so its plans are unchanged; same bits on every engine (reported by magnetism87 in #3, with a fix proposed in #5).

## 1.0.29 — 2026-12-31
- fix: a short prompt step on a warm slot (under 1,024 new tokens: a continued conversation or a cached prefix) read stale attention rows of the other rank for the positions it had not seen in a prompt step — the reply's own tokens, or every row after a cache restore. Past position 131,072 those rows held other data and the reply degenerated into repetition; below it the error was silent. Such a step now fetches the missing rows first, as long prompt steps always did. Long prompt steps and decoding are unchanged (same bits).

## 1.0.28 — 2026-12-31
- common: stall watch: every line of a later stall block printed too
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.27 — 2026-12-31
- the stall watch on (`server.stall_s = 300`, a log only — nothing is killed): an engine call without progress for 300 s is logged on both ranks with the engine's own view (`stall_info`: the start's warm-up part it is in, its last steps and draft calls, the last op it launched, the transport's counts, the KV pool), every thread's native stack (`stall_stacks`) and the streams' state (`stall_streams`; a stream inside a graph capture is not queried) — so an intermittent start hang shows where each rank stands. No change to the steps or their bits.

## 1.0.26 — 2026-12-31
- common: idle: memory reads every 30 s while nothing runs (a request reads at once), so an idle TP2 server stops waking the transport proxies every 5 s
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.25 — 2026-12-31
- common: an idle server keeps no CPU core spinning: memory and disk checks no longer wake rank 1's link spinner (TP2)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.24 — 2026-12-31
- README: the speed tables re-measured on 1.0.23 (prompts at exact sizes, replies up to 8,192 tokens); no engine change.

## 1.0.23 — 2026-12-31
- common: fix: TP1 starts again (a one-rank gather buffer was 2 floats short; TP2 unchanged)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.22 — 2026-12-31
- memory: the KV pool ≈ 2.2M tokens a pair (was ≈ 2.0M), the same speed and the same bits: the prompt attention's key-row copies use the hardware bulk copy that links no driver routine, so the first prompt no longer grows the CUDA stack by ≈ 1 GiB a rank (P4927); the EXL3 library is loaded only when a linear needs it (the FITQ pack has none) and the engine is built uncompressed, −0.8 GiB of host memory a rank; NCCL is set up only at a first NCCL call, which Flash never makes (its collectives are RDMA), −0.4 GiB a rank.
- memory: `server.memory_free_gib` 6 → 5 (the start check still leaves ≥ 2 GiB after the decode graphs).
- common: NCCL can be set up lazily (`Comm::set_lazy_nccl`, off by default); the EXL3 library loads on first use.

## 1.0.21 — 2026-12-30
- drafter: the MTP layer's linears in MXFP8 from the pack's BF16 (P3271, on): more drafts accepted at every depth (+3–10 % tokens a round), 1 stream prose 17.54 → 16.65 ms a token, 4 streams 39.64 → 37.76; KV unchanged, +89 MB a rank.
- 4 streams: above 8 rows a verify step's MoE routing runs beside the mixer and the shared expert's first linear on the main stream (P4999, ≤ 8 rows as before): −0.5 ms a 4-stream verify (~0.5 %), 1 stream unchanged, bitwise.
- numerics: computed as Mistral's serving code computes them — the routed experts' outputs in bf16 with FlashInfer's finalize order (P4845), the attention's 1/l as FlashMLA's fast-math build (P4867), the attention output projection rounded per rank's 16 heads as the fork's TP2 o_proj (P4866), the DeltaProduct decode decay by torch's softplus (P4868); the prefill gate passed, golden regenerated.
- prompts: 12,288-row prompt steps in lanes of 2,048 (P4821 one buffer arena, P4822), query-parallel sparse attention with every index key on both ranks (P4836, P1448, P4839, P1447), int8 operands sent between the ranks instead of 16-bit rows (P4827, P4828), each rank's own rows through the whole DeltaProduct output (P4861), the row split to position 262,144 (P4872), new prompt expert kernels (P4843 / P4844), faster int8 prompt GEMMs (P1427, P1442, common gemm8r_k epilogue), the router in one call (P4825): an 8,192-token chunk at position 0 2,730 → 2,262 ms; a cold 128K prompt 2,831 → 3,503 tok/s served, 256K 3,298 tok/s.
- memory: the KV pool ≈ 2.0M tokens a pair (was ≈ 2.2M: the 12K step buffers, the longer row-split stages and P4861's weights; P4913 puts the key stages inside the row-split stages, −198 MiB a rank, and the draft factor keeps only its NVFP4 copy, −64 MiB).
- decode: rank 1 reads the command link itself and spins 20 ms after each call (common `server.link_spin_ms`, on here): rank 0's wait at a round's first collective 1 stream 0.92 → 0.16 ms, 4 streams 1.53 → 0.02 ms; the GDP input at ≤ 32 rows by column stripes beside the experts (P4984): −0.7 ms a 4-stream verify, bitwise.
- first token: long prompts tokenized in parallel pieces, the same ids (a 128K-token prompt 165 → 28 ms).
- common: the server's start objects are frozen out of Python's garbage collector (`gc.freeze`, as vLLM and SGLang do): no ~35 ms collector pauses between prompt chunks or inside a round.
- common: `serve.local.toml` `[patches]` now reach the engine (they were read but not passed on; `XX_PATCHES` was the only way).
- common: `bench_lite` sizes each prompt to the exact token count (an "8K" prompt was about 10.6K before).

## 1.0.20 — 2026-12-30
- prompts: decode-only ops no longer pull a gather into prompt steps (common POp::prompt_none): 8K 2,950 → 2,840 ms, 128K 45.9 → 44.7 s; a cold prompt's last piece runs as one step with its checkpoints inside (−~125 ms a cold prompt), bitwise.
- first token: a request's first draft round verifies at most one draft (P3264); bursts read in one step; a restored request's first round runs first (server.first_round_first): x1 resent 76 → 52 ms, x2 276 → 234, x4 mean 182 → 162.
- drafter: the factor's scores in NVFP4 (P3262), multi-stream chain steps draw only for live rows (P3372: c4 −0.5 ms a round); the draft factor now comes from Plus-Ten/draft-head-factors (same files).
- TP2: the ranks agree on each round's verify rows and drafts (common P816 spec_agree, on): a round where the two ranks' draft lengths differed could stop both ranks; replies unchanged when they agree.
- common: the server clears a request's per-slot settings (logit_bias, log-probs, masks) before the client sees its end.

## 1.0.19 — 2026-12-30
- common: Flash: experts beside the mixer, round-3 decode work, short-prompt first-token fixes, P3241 draft factor fetched from the drafter repo; common: A8 decode family and persistent workers (off by default)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.18 — 2026-12-29
- common: /v1/messages (Anthropic Messages API); decode/prefill speed patches (all bit-identical); bench_lite --std cap 8192
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.17 — 2026-12-28
- API: `logit_bias` and the reply's log-probabilities (chat `logprobs` / `top_logprobs`, `/v1/completions` `logprobs`, with `echo` and `max_tokens` > 1 too; `/v1/responses` `include: ["message.output_text.logprobs"]` + `top_logprobs`) are served instead of a 400 — the engine calls `logit_bias` / `tok_lp` / `tok_lp_out` on the common pass (`kernels/lp/tok_lp.h`): each step's logit rows of an asking request get its bias before the penalties (plain draws, the first token, the rounds' verify rows and copy rounds alike; the drafter's rows untouched, so the acceptance keeps the biased distribution) and keep its raw rows, whose log-softmax (the machines' vocabulary halves merged exactly) gives each emitted token's record. A request without these fields runs the same calls and gets the same tokens as before
- API: `/v1/responses` (OpenAI's Responses API on the chat path, `server/responses.py`; idea and test scenarios from oneES1's PR #2) — what Codex CLI and the OpenAI Agents SDK send: `input` items and `instructions`, function / namespace (shown to the model as `<namespace>__<name>`, the calls split back) / custom (freeform) tools and their results, hosted tools (`web_search`, `mcp`, `code_interpreter` …) dropped as vLLM drops them (this server runs no tool), hosted calls in a history kept when they hold their result, `reasoning.effort` (ultra / persistent → max), `text.format` → `response_format`; named SSE events, with `: ping` after 25 s without a line. `store` (default true), `GET /v1/responses/{id}` and `previous_response_id` from a store taken at start before the KV pool (`server.responses_store_mib` 64, `server.responses_store_seconds` 3600), apart for each API key (`server.api_key`: several keys apart by commas); `background: true` (answered at once as `queued`, `GET` polls, `POST /v1/responses/{id}/cancel` stops it; `store` false or `stream` a 400; 64 at once, 16 an API key, 429 beyond); `truncation: "auto"` a 400, as TensorFold. A turn is the chat endpoint's own (the same template, efforts, thinking budget, loop guard, grammar, parser and scheduler): a Responses request and the chat request it converts to make the same engine calls
- tool calls: streamed live as the model writes them (Mia's DeepSeek-V4.1 0048, TensorFold's tool streamer; common `proto/stream.py` LiveCalls): a call's header (index, id, type, name, arguments `""`) once its name is whole, then its arguments in pieces as they decode (a key with its opening, a string value as JSON-escaped pieces, a typed value when it closes; nothing the parse could still change), the rest and the call under the same id at its parse; a call whose parse differs or never comes gets no more pieces and a warning. On for a streamed reply with tools offered when more than one call is allowed (`parallel_tool_calls` false or a named call: whole at its parse, as before). `/v1/responses`: a call's item opens at its header, each piece a `function_call_arguments.delta` (a custom tool's `input` decoded into `custom_tool_call_input.delta`). Mistral 5 Flash / Nano: as the fork's parser streams them (`parser_engine.py` `_handle_arg_chunk`, `_emit_name_delta`): the header with the first argument text, then the arguments as written in pieces (a closing brace that brings the depth to 0 held until another character or the call's end), the call with its typed arguments at the reply's end under the header's id (the fork's Mistral config has no `arg_converter`: its stream sends the text as written), the call id in the model's own form (9 characters); a reply left without calls: no more pieces and a warning
- API: `response_format` `json_object` / `json_schema` (and `/v1/responses` `text.format`): the answer under the schema's grammar (xgrammar, vLLM's structured-output backend) — with thinking on, the thinking stays free and the grammar starts after `[/THINK]` (TensorFold's `after`, vLLM's reasoning-end gate), with thinking off from the first token; beside `tools`, `tool_choice` `auto` puts the schema's grammar in the place of the calls (TensorFold's rule), `required` or a named function with it is a 400
- API: vLLM's `stop_token_ids` (each ends the reply as an end token: not in the text, finish `stop`) and `min_tokens` (the end tokens and `stop_token_ids` masked until the reply has that many tokens)
- `[prefix]` on (common `server/diskcache.py`, `core/disk_io.h`; `serve.toml` default off, on in this engine's `serve.model.toml`): an idle conversation's reusable prefix (its KV and its prompt-end checkpoint, P146) is saved to each node's own disk (folders `0700`, files `0600`; 64 GiB a node at most, least recently used out) after 10 s idle or before its slot's memory goes to another request, and a later request that starts with it restores it instead of prefilling when reading it is faster — kept in the KV pool while there is room (`prefix.resident_gib`), then in the OS page cache, then on disk, and across restarts; a node's missing, damaged or other-version part (weights, engine, patches, KV layout) sends every node to a normal prefill; prompts with images or video are not saved. Fixed cost: 16 MiB of pinned host memory a node, out of the KV pool's budget (pool 9 → 8.98 GiB here) and counted by the start's memory check. `./start.sh check` has a `prefix` line (free disk against `disk_gib` + 20 GiB; below it the start turns saving off). TP2 check (`engine/tests/disk_check.py`): a 131,008-token point, the bytes below the point = the source's = a cold read's on both ranks, the same greedy tokens after it, a damaged part on one rank → both ranks read from 0, four slots each saved and restored the same; at 128K saved in 0.42 s (0.59 GB a rank), restored in 0.015 s from the page cache / 0.14 s from the disk against a 43.4 s prefill; decode beside a save 56.0 → 57.8 ms a round; three decoding beside a restore 77.9 → 80.8 ms
- prompt speed, TP2: the sparse-attention (DSA) layers' prompt rows in a row split (P4820 `dsa_rsplit`, on) — each rank takes its rows over the whole key list in one pass and writes its output directly, so no fp32 partials are exchanged and none merged (the peer's step rows from per-layer stages, the earlier rows gathered once a chunk). It changes the TP2 prompt rows' summation order (decode / verify / drafts unchanged; TP1 has no P4820): gate `--pf` passed, the row-split lanes equal the eager form and the gathered stage the continuous stage bitwise, golden remade (prompt logits and sampled tokens differ, decode / draft / copy tokens do not). An 8,192-row chunk at position 0 on one pair 2,720.3 → 2,594.2 ms. `server/model.py` `ENGINE_GIB` counts its per-rank stage (+396 MiB) for the start's memory check
- common: P812 `dist_sample` (the verify round's accept from each rank's vocabulary part, tokens bitwise the full-row accept's; off by default, in this engine's list) and P813 `spec_tree` (tree verification: side branches beside each sequence's drafts in one target step, exact at every temperature; in the library, taken by Muse Glimmer only) — outputs unchanged
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.16 — 2026-12-28
- prompt speed of the FITQ A8 prompt chunks, bitwise its base (the same weights, the same outputs: golden unchanged, every stage): the shared / dense w1's clamped squared ReLU is computed in the A8 GEMM's BF16 store instead of a separate pass over its output (P1413 `fitq_relu2c`, the common `fitq_linear_relu2c`). An 8,192-row chunk at position 0 on one pair 2,798 → 2,770 ms (−1 %, inside the run-to-run spread); decode / verify / drafts unchanged
- prompt speed of the FITQ A8 prompt chunks' routed experts, bitwise its base (golden unchanged, every stage): a new expert kernel keeps the tile totals in shared memory and runs the epilogue in its own warps beside the next tile's main loop, with a tile-manager warp fetching one tile ahead (P4813 `moe_fq8_ts`); its persistent grid leaves one SM to the prefill lanes' collectives (P4814 `moe_fq8_res`). An 8,192-row chunk at position 0 on one pair 2,770 → 2,685 ms (routed experts 921 → 863 ms)
- speed (bench_lite, --std's prefill cells, one pair): prefill 16K 2,664 → 2,786 tok/s (7.2 → 6.9 s), 32K 2,614 → 2,826 (14.7 → 13.6 s), 64K 2,742 → 2,895 (23.8 → 22.6 s), 128K 2,662 → 2,837 (48.9 → 45.9 s) — against 1.0.0's README numbers; the decode path is unchanged, so the README keeps 1.0.0's decode numbers (copy_shared only adds copy rounds)
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the engine call `spec_round_copy`): each request whose reply repeats its history verifies its copied tokens (at most 15) in the shared round in place of its MTP drafts, accepted by the same rule (greedy replies keep plain decoding's tokens, sampled ones its distribution); the verify lengths take a copy whole and count its rows in the round (`model/mtp_len.h`). Before, copies ran only while one request decoded
- common: 12-bit prefill linears — a split-2 cluster sum with the partner's values read at once and split-8 without a cluster (P779 `lin12_cl_sum`, P780 `lin12_seq`; Hy4.1 only) — off by default, outputs unchanged
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.15 — 2026-12-28
- `./start.sh download` fetches the drafter sidecar too (`model-drafter-nvfp4.safetensors` + `drafter.json`, 0.98 GB, from `Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-drafter` @ `eaea41ea`, sha256 checked) into the pack's folder on both machines — a fresh install gets the README's speed; a folder that already holds the pack gets it by running the download again. `tools/drafter_nvfp4.py` stays as how it was made
- prompt speed of the FITQ A8 prompt chunks, each patch bitwise its base (the same weights, the same outputs: golden unchanged, every stage): the cached A8 GEMM persistent, the GDP input's wq ‖ wk ‖ wv ‖ wo_gate and the DSA wq ‖ wk ‖ wv each one launch (P1410 `fitq_pf8n`, Muse Glimmer's form); its grid leaves one SM to the prefill lanes' collectives, so the reduce-scatter and gather run under it (P4798 `fitq_pf_res`; P1410 alone lost: 2,973 ms). An 8,192-row chunk at position 0 on one pair 2,871 → 2,798 ms; decode / verify / drafts unchanged (Glimmer's P1406 / P1411 not taken: the same bits, no verify gain at Flash's rows)
- speed (bench_lite --std, one pair): prefill 16K 2,664 → 2,688 tok/s (7.2 s), 32K 2,614 → 2,726 (14.7 → 14.1 s), 64K 2,742 → 2,799 (23.8 → 23.3 s), 128K 2,662 → 2,747 (48.9 → 47.4 s) — against 1.0.0's README numbers; the decode path is unchanged, so the README keeps 1.0.0's decode numbers
- common: `./start.sh download`: a variant from its own repository into the folder named after the default weights' repository stops; bench_lite's decode items use a fixed prompt a task (decode numbers comparable across versions); FITQ unit tests at Mistral 5 Flash's shapes — outputs unchanged
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.14 — 2026-12-28
- common: common FITQ: fused SwiGLU prompt GEMM (fitq_glu_n) and FitqModel::pf_res — off by default
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.13 — 2026-12-28
- common: FITQ dense library: codes fq2p5 … fq5p5, any input width, A16 decode and A8 prompt-chunk forms, FitqModel::a8_xr — all off by default, outputs unchanged
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.12 — 2026-12-27
- common: server.slots default 4 → 8 (engines that set their own keep it)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.11 — 2026-12-26
- prompt log-probabilities on `/v1/completions` (vLLM's `echo` + `logprobs` and `prompt_logprobs`, up to 20 a position; was a 400): the engine's hook on the common pass — the model's own head over the prompt rows (`output` FITQ2 fq6 as the pack stores it, the decode logits' kernel and form, fp32, no soft cap; each rank its vocabulary half, one gather), the log-softmax in double; a request that does not ask runs as before

## 1.0.10 — 2026-12-26
- common: scheduler: an engine's last_ckpt reads the last prompt piece and its planned checkpoint as one step (DeepSeek-V4.1 only; other engines unchanged)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.9 — 2026-12-26
- common: test_exl3d compares against the EXL3 dense library of the previous common tag (no dependency on a stopped engine); outputs unchanged
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.8 — 2026-12-26
- common: library additions for the Hy4.1 engine (INT4 W4A8 experts, e8 re-round FP8 GEMM, 12-bit linear prefill/glu/bias/f32, vit head_dim 72), all default off; chat template path read at call time
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.7 — 2026-12-25
- common: public text: no references to the project owner in comments and docs; check_public rejects them
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.6 — 2026-12-25
- common: drafter library: DFlash-2 selector top 32 and 128 query rows a kv head (Mistral 5 Nano's second drafter); other engines bit-identical
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.5 — 2026-12-25
- common: DSV4.1: prompt-end checkpoints saved inside the prefill step (8K cold first token 2.72 → 2.52 s, SMB C4 37.4 → 34.1 s; same bits)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.4 — 2026-12-25
- common: 12-25: the latent W4A8 expert library's per-neuron w2 path (P2728, used by Mistral 5 Nano; other engines' kernels unchanged, SASS identical)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.3 — 2026-12-25
- common: 12-25 prefill work: fp32 reduce-scatter, the mHC library's fp32 input, the EXL3 prefill rule at more shapes, grouped prompt calls — all off by default, outputs unchanged; with common 1.6.31–1.6.32 (FITQ library, vision split, ablit hooks — unused unless the engine names them)
- image `m5f-plus:2903708b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.2 — 2026-12-24
- `./start.sh --ablit` (start, restart, check): serves the ablit sidecar's folder, `paths.weights` + `-ablit` (`--set` still wins); `./start.sh download --ablit` makes it on both nodes (the serving folder's files hard-linked + the sidecar's two files from Hugging Face at a pinned commit, sha256 checked); the `[ablit]` line checks the sidecar whole (80 rank-1 terms, size and sha256) and the same files on both nodes, and a start stops naming that command when the folder is missing
- image `m5f-plus:2903708b` (the same image as 1.0.0)

## 1.0.1 — 2026-12-24
- vision: the tower split by columns over both nodes (8 heads and half of every layer's outputs a node, row gathers under the next chunk's work — the one-GPU tower's values bit for bit), 1.5–1.6 GiB of it a node; a 1540² image 2.97 → 2.59 s
- memory: 6 GiB kept free a node (was 5; the 9 GiB pool ≈ 2.23M tokens on the test pair)
- ablit sidecar (optional): Blackfrost-Research's NemoChonk-Flash-422B-A24B-Derisked (Curvature-Weighted DWM, 80 BF16 matrices of blocks 18–49) as 80 rank-1 corrections applied after the attention `wo`, latent up and shared `w2` linears (`model-ablit-r1.safetensors` + `ablit.json` beside the pack, Hugging Face `Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-ablit`, or `tools/ablit_sidecar.py`); without the files nothing changes
- image `m5f-plus:2903708b` (the same image as 1.0.0)

## 1.0.0 — 2026-12-24
- engine: Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview` @ 418b84aa, 422B, 24B active) on two GB10, TP2, served from Mia-AiLab's FITQ2 3.5bpw pack (`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` @ 382e7a98, 182.5 GB) — the whole model: 40 gated DeltaProduct and 12 sparse-attention (DSA) mixers, 36 latent MoE layers (512 routed experts, top 10, and a shared expert) and 4 dense FFNs over the wide residual, the MTP layer, the vision tower; built from the Mistral 5 Nano engine (the same family)
- precision: every FITQ2 weight as the pack stores it (routed experts 3.5 bits, the other large linears 5 bits, the head and the indexer query 6 bits) — decode, draft and verify rows on 16-bit activations, prompt chunks on int8 activations (`server.fitq_act = "a8_prefill"`; `"a16"` keeps 16-bit activations there), fp32 sums; every tensor the pack leaves as the checkpoint stores it; router and logits fp32; DSA KV and index keys FP8, the model's own cache formats; numerics after Mistral's vLLM fork `Mistral5-NemoChonk-Preview` @ 16916ca8
- drafting: the checkpoint's MTP layer with its ten linears and a copy of the head at 4 bits (NVFP4, a 0.98 GB sidecar written by `tools/drafter_nvfp4.py` beside the pack; without it the layer as the pack stores it and the target's head), up to six drafts a round (drafts 4 … 6 only after confident ones, a round-cost table measured on this engine) by one rule at every temperature, the reply always plain decoding's; copy drafts and OpenAI predicted outputs
- memory: 16 slots, KV pool up to 9 GiB a node, what each machine leaves after 5 GiB kept free (8.8 GiB ≈ 2.17M tokens on the test pair), 1,048,576 tokens a request; floors 3 GiB (new requests wait) and 2 GiB (HTTP 503)
- chat: Mistral 5 Nano's (1.1.4) — `mistral_common` 2.0.0rc1's v15 encoder ported, the fork's reasoning and tool-call parser on token ids, efforts none → off, minimal / low → low, medium / high → high (also when not sent), xhigh / max → max, images in user messages and tool results; tool-call edges: a call cut by `max_tokens` or left open at the end token gives no calls and the text before them, a call whose arguments are not one JSON object gives no calls and its text as written, undeclared names as the fork returns them, history arguments that are not a JSON object rendered as `mistral_common` does, with a warning
- tool calls under a grammar (xgrammar 0.2.9, as vLLM): `[TOOL_CALLS]` name `[ARGS]` JSON, the markers their token ids; `tool_choice` required / named from the forced opening on (the tool's parameters schema), `auto` from the `[TOOL_CALLS]` the model writes to the reply's end (a declared tool, any JSON object unless the tool says `strict: true`); drafts stay on
- checked: the engine against a reference forward of the fork's arithmetic on the pack's decoded weights (`tools/ref/m5f_ref.py`, the pack decoded by `tools/ref/fitq2.py`) layer by layer on both ranks, greedy draft rounds equal to plain greedy decoding; the int8 prompt chunks judged against the reference at the noise floor
- serving (`./start.sh`, two nodes): `checks/server_check.py` all passed — smoke, API errors, tools (required / named / auto / streamed / parallel off), thinking and efforts, budgets, loop guard, images, exact (sampled and greedy, alone and four at once), prefix reuse ≥ 98 %, the use cases (markers in a value, a long argument, three streamed calls, digits for strings, tool_choice none, a history holding the markers; the parser corpus 41 / 41); needle at 998,936 tokens: the facts at 10 / 50 / 90 % all found, 454 s; `./stop.sh` leaves nothing on either node
- image `m5f-plus:2903708b`

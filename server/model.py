"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""
import os

# the banner's engine name
NAME = "Mistral-5-Flash"

# MODEL: the model's positions (config.json max_position_embeddings); server.context must be within it.
MAX_CONTEXT = 1048576

# MODEL: ranks (cluster.world) the engine builds for — init(cfg) fails for any other world (docs/iface.md §3). The
# model's own code (head / vocabulary halves, position owners) is written for these.
WORLDS = (2,)

# MODEL: drafts a round of the model's drafter (its block − 1; vLLM's num_speculative_tokens). 0 = no drafter: the
# server decodes plainly whatever decode.draft says. Every slot verifies up to DRAFTS + 1 rows a round, so the engine
# keeps logits for slots × (DRAFTS + 1) rows. With a drafter the binding has draft_init(kind, args) (after INIT_CALLS).
# A drafter that ends its own chain (a stopping rule): DRAFTS is the chain's most. Optional DRAFTS_RANGE = (lo, hi):
# the count is a setting (serve.model.toml [decode] drafts, default DRAFTS; draft_args(S) reads it from S) within it.
DRAFTS = 6   # the MTP chain's most (engine model.h kMtpDrafts): the layer applied up to six times — the card's
             # num_speculative_tokens 3 is its trained depth; the stopping rules below pick each round's count, so drafts
             # 4 … 6 come only after confident drafts (one rule for every temperature, CLAUDE.md §4 drafter rule ①)

# MODEL: which drafter (e.g. the checkpoint's MTP layer or a separate block drafter): init's cfg.draft.kind and
# draft_init's kind (server/main.py). "" = the binding's one.
DRAFTER = "mtp"

# MODEL: rows of one sequence in one verify step at most (the engine's per-sequence verify rows, e.g. a recurrent
# layer's verify records): decode.copy_rows must stay within it (at most 64).
VERIFY_ROWS = 16  # the GDP verify records: the last token + 3 drafts, or a P168 copy round's 15 copied tokens (engine
                  # kernels/gdp kGdpRecRows, model.h kMaxSeqRows — Qwen3.8's 16)

# MODEL: the drafter draws its drafts from its own distribution when a sequence samples (T > 0): the engine verifies
# such drafts whole (a verify length chosen from their content would bias them) and a round's cap cuts only the
# emitted tokens (core/spec round).
PROB_DRAFTS = True   # the MTP draws its drafts from its own logits when a sequence samples (GLM-5.3-Flash's frame)

# MODEL: the scheduler cuts prompts (chunk ends, decode_chunk pieces, planned checkpoints, P146's prompt-end
# checkpoint) at multiples of it — the GDP prefill's chunk grid (engine P2966: 64 tokens = 3 chunks of 64 updates on a
# grid from position 0; a cut elsewhere starts a chunk there and changes its bits), so a restored prefix and a fresh
# read run the same chunks.
CKPT_ALIGN = 64

# MODEL: engine binding methods (no arguments) called after eng.init, in this order, before draft_init and the KV pool
# — through the command link on rank 0 (the other ranks replay them); e.g. host-resident tables, a second weight set.
INIT_CALLS = ()


# MODEL: tests (engine/tests: ext.prompts): a file with "prompt_ids" that stands for the test texts when tools/ref's
# prompts.json is missing (e.g. the reference dump's meta.json). "" = none (prompts.json required).
PROMPTS_FALLBACK = ""
# MODEL: tests (engine/tests/conc_prof.py): the stage names (chk points) of the drafter's forward start with one of
# these, and the profile request's thinking decision (the template's top level when on)
DRAFT_PREFIXES = ("mtp.",)  # (model/mtp.cc MTP_CHK: mtp.embed … mtp.c_caches)
CHAT_THINKING = True
# MODEL: tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why (init: read at the
# engine's start; load: the copy chosen at load is the only one; server: the scheduler's; state: a slot's state) — the
# common ones below, then the model's own. Optional SCREEN_DRAFTS = (d1, d4): drafts a sequence in its c 1 / c 4
# verify steps under the engine's rule (default DRAFTS both).
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "copy_draft": "server (scheduler: copy drafts)",
    "tool_grammar": "server (P808: the HTTP front's call grammar, server/grammar.py)",
}


# The drafter rule (12-13; engine model/mtp_len.h, model/mtp.cc): a round's verify rows chosen together, one at a time
# while each raises the round's expected tokens per ms — ms(B sequences, R verify rows) from this round-cost table, a
# draft's value Π q-probabilities of the drafts before it × the measured conditional rate of its index; rounds of one
# sequence draft by P684 / P809's stopping rule with DRAFT_TH (one rule for every temperature: greedy the same values),
# larger rounds draw the whole chain and the table picks its rows. Only the drafts a round verifies change: the tokens
# are plain decoding's (greedy) or the same distribution (sampled).
# The verify step's wall by rows ([width], prose) at B 1 and B 4, the SERVED PACK's (12-24, C–D, the Mia FITQ2 pack +
# the NVFP4 drafter sidecar pack-d4, P1401, step_prof --seqs 1,4 @8192, thinking, serving sampling; the merged tree
# fitqd + fitqdr + fitqp: results/runs/2026-12-24-fitq/merge/logs/prof.log [width], 1 … 7 rows a sequence). P1401
# fitq_dk now takes 17 … 32 rows too: B 4 16 → 20 rows 91.98 → 101.01 ms (fitqdr prof-r1 before it: 101.13 → 139.61, the
# cliff gone). B 16 (the served slots) not measured on this pack: 16 rows ≈ B 4's 16 × the 3.0-bit pack's B 16 / B 4
# ratio (0.964), 17 … 32 rows B 4's measured 16 → 28 slope (2.31 ms a row), past 32 rows (out of fitq_dk) the earlier
# slow-path points — estimates. The rest of a round (draft + accept + commit) at the rule's rounds: fitqd prof-final B 1
# (prose 5.28 + 0.10, code 6.24 + 0.11) and B 4 (8.94 + 0.23, 9.94 + 0.23), B 16 the pruned pack's 21.4 × the B 4 ratio
# (9.7 / 10.9) — an estimate. Rates r_1 … r_3 from the checkpoint's own MTP layer (as stored: BF16 + MXFP4, the 4-bit
# draft head — the pack form of finish.py --mtp keep; results/runs/2026-12-23-m5fdev/dev.md 1): r_j = a_j / a_{j−1} of
# the emitted-length histogram of whole chains at B 4 (f3, prose + code: 215/189/120/244 — Nano's method). r_4 … r_6,
# past the trained depth: fitqdr prof-r1's chains to 6 (prose + code, c 1 + c 4, emitted ≥ j + 1 over ≥ j: 97 / 190,
# 38 / 97, 16 / 38 — lower bounds, a round that stopped counts as a miss) → 0.50 / 0.45 / 0.45.
# CHAIN_MS: one more chain step at B (P3006 draws step k + 1 only when a round verifying a draft k + 1 pays for it too —
# model/mtp_len.h mtp_len_more): the draft phase f3 − f2 (kl/pack's 4-bit layer, prof3: B 1 8.31 − 5.58, B 4 prose + code
# (11.12 + 11.20 − 7.37 − 7.41) / 2); past B 4 the B 4 value (B 16 not measured: an underestimate draws more steps, never
# fewer than without it). The NVFP4 drafter's step is at its bytes (head 415 MB + layer ≈ 0.17 GB a rank ≈ 2.5 ms at
# 237 GB/s), about these values.
# DRAFT_TH (P684 / P809, calls of one sequence): th_j = θ / r_j, θ = λ · ΔT = 0.039 tok/ms (c 1 at the rule, prose 38.9 /
# code 41.6 tok/s, fitqd prof-final) × (≈ 4.3 ms a verify row + 2.6 ms a chain step) = 0.27 (core/spec.h; Nano's
# derivation) → drafts 2, 3: 0.41 / 0.40. Drafts 4 … 6: the formula gives ≈ 0.4–0.5 (rows 5 … 7 cost 1.9–3.9 ms), but
# prof-r1 drew them at 0.40 and prose thinking took ~1 in 8 of those rows (the drafter's Π q over-reads the target past
# its trained depth): 0.60. prof-r2 (A–B, the same pack) [calib], c 1, drafts 1 … j all taken among the verified draft j
# whose Π q ≥ 0.6: j 4 109 / 151, 5 75 / 109, 6 50 / 75 (≈ 0.11 tok/ms a row at ~6.5 ms a row + step, the round's own
# ≈ 0.057); the 0.6–0.7 bin of draft 4 7 / 17 (≈ break-even) — th 0.60 kept. Chains to 6 vs 3, same load: c 1 prose
# 39.6 / 35.7, code (thinking) 49.6 / 46.3, code (no thinking) 57.1 / 49.8, T 0 57.4 / 54.0; c 4 88.2 / 88.0, 102.1 /
# 98.7, 103.5 / 101.8, 112.6 / 108.9 tok/s.
# Mistral 5 Nano's placeholder table before (12-19 … 12-23): verify B 1 18.48 / 20.10 / 21.22 / 22.75, B 4 23.95 / 28.74 /
# 31.58 / 34.60, B 16 40.73 / 51.56 / 60.08 / 68.77, rest 3.13 / 5.54 / 10.18, rates 0.684 / 0.600 / 0.537, th 0.35 / 0.39;
# the 3.0-bit pruned pack's (12-23 … 12-24): verify B 1 35.36 / 38.96 / 42.41 / 45.96, B 4 52.06 / 63.68 / 73.27 / 84.03,
# rest 5.8 / 10.9 / 21.4, th 0.41 / 0.40, the chain 3.
ROUND_VERIFY_MS = {1: ((1, 37.22), (2, 43.10), (3, 47.48), (4, 50.03), (5, 53.30), (6, 56.47), (7, 60.59)),
                   4: ((4, 56.77), (8, 71.90), (12, 84.43), (16, 91.98), (20, 101.01), (24, 109.46), (28, 119.73)),
                   16: ((16, 88.7), (32, 125.7), (33, 177.0), (48, 205.0), (64, 240.0))}
ROUND_REST_MS = ((1, 5.9), (4, 9.7), (16, 19.0))
DRAFT_RATES = (0.720, 0.658, 0.670, 0.50, 0.45, 0.45)   # r_1 … r_6
DRAFT_TH = (0.41, 0.40, 0.60, 0.60, 0.60)  # P684 / P809 th[2] … th[6]
CHAIN_MS = ((1, 2.73), (4, 3.77))     # ms of one more chain step by B (beyond the last point: its value)


def draft_args(S):
    """MODEL: draft_init's args (docs/iface.md §1.2; engine/tests/bind/engine.cpp): round_cost (ms by B = 1 … slots and
    R = 0 … rmax verify rows, flattened — server/dspark_cost.py over the tables above), rmax, rate (r_1 …), th (drafts
    2 …), chain (a chain step's ms by B = 1 … slots: CHAIN_MS). S None (tests): the serving defaults' slots (serve.toml < serve.model.toml) — the tests run the served rule."""
    import dspark_cost  # (common server/, stdlib only)
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    slots = int(S["server"]["slots"])
    rmax = dspark_cost.rmax_of(slots, DRAFTS)
    pts = sorted(CHAIN_MS)
    chain = [dspark_cost.lerp(pts, B) if B <= pts[-1][0] else pts[-1][1] for B in range(1, slots + 1)]
    return {"round_cost": dspark_cost.round_cost(slots, rmax, ROUND_VERIFY_MS, ROUND_REST_MS), "rmax": rmax,
            "rate": list(DRAFT_RATES), "th": list(DRAFT_TH), "chain": chain}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    return "verify lengths by the round-cost table (drafter rule 12-13)"


def init_extra(S):
    """init's cfg.extra: serve.model.toml [model] graph_cap (step graphs kept, the bound on graph memory after start),
    idx_ws_mib (the indexer's select workspace). S None (tests): serve.model.toml's defaults, and their server.fitq_act
    (M5F_FITQ_ACT over it) as the server's (the server lays its own fitq_act over this dict)."""
    tests = S is None
    if tests:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    m = S.get("model", {})
    x = {"graph_cap": int(m.get("graph_cap", 128)), "idx_ws_mib": int(m.get("idx_ws_mib", 512))}
    if tests:  # tests: the server's server.fitq_act (cfg.extra["fitq_act"]) — the settings' value, M5F_FITQ_ACT over it
        x["fitq_act"] = os.environ.get("M5F_FITQ_ACT") or str(S.get("server", {}).get("fitq_act", "a16"))
    return x


# MODEL (optional): the FITQ activation forms beside "a16" that serve.toml server.fitq_act may name (cfg.extra
# ["fitq_act"]): "a8" — every FITQ linear and routed expert with int8 activations; "a8_prefill" — the same in prompt
# chunks only, verify / draft / decode as the pack's values (both lossy; serve.model.toml)
FITQ_ACT = ("a8", "a8_prefill")

# MODEL: memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS).
# ENGINE_GIB: rank 0 before its caches at a 4096-row chunk, MEASURED on the FITQ 2.0 pack (Mia FITQ2 3.5bpw @382e7a98;
# C–D 12-24, fitqm's patch_check load, results/runs/2026-12-24-fitq/fitqm/logs/tp2.log): load_model 81.43 GiB on the device
# (fq3p5 experts, fq5 trunk + fq6 head 4.93, natives, P4680 copies 0.20) and MemAvailable 115.62 → 20.84 GiB at 6000 rows a
# step, 2 slots × 8192, KV 94 chunks (0.18 GiB) — the drop 94.78 = weights + the MTP layer as stored + the vision tower +
# workspaces + warm-up graphs; less the slots' and pool's 0.33 and the 1,904 rows above 4096 at CHUNK_GIB → 93.5
# (our EXL3 pack's was 65.01 / 77.95). Since 12-24 m5fvis the vision tower is split by columns (model/vision.h): rank 0
# holds 1.53 GiB of it (was 3.16 + its 0.13 output / staging buffers) → − 1.76 (results/runs/2026-12-24-fitq/vision);
# rank 1 1.64 + the 0.13 buffers and the uneven layers' extra block (+0.32) → rank 0's + 0.56
ENGINE_GIB = 93.5 + 0.125 - 1.76  # (+ the A8 prompt decode cache, fitqp round 2: model.cc fitq_dcache_init, ≤ 127 MiB)
CHUNK_GIB = 2.0      # per 4096 chunk rows above 4096: step buffers (≈ 1.8× Nano's rows: H 5632, the wider GDP / DSA rows)
                     # + MoE scratch — estimate
# growing caches a token on one rank: 12 DSA layers + the MTP layer × (528 B KV row + 132 B indexer key), split by
# position (each rank half)
TOKEN_BYTES = 13 * (528 + 132) / 2
# a slot's GDP state on one rank (40 layers, 20 heads a rank): S + conv 739,840 B and the verify records 16 × 74,320 B a
# layer — made at start for every slot (kernels/gdp gdp_state_bytes / gdp_rec_bytes; 73.6 MiB a slot)
SLOT_BYTES = 40 * (739840 + 16 * 74320)
MEM_GROUPS = []     # [(label, (tensor_table block names, ...)), ...]


# MODEL: ./start.sh download <variant> --set paths.weights=<its own folder>: other weight sets — name → (what, pinned
# commit, GiB fetched[, repository]), e.g. quantization branches of paths.weights_repo, or (4th field) another
# repository built on the same checkpoint. Empty = only paths.weights_repo @ weights_revision. (server/control.py)
VARIANTS = {}
# MODEL: files that are the same (LFS oid) in the checkpoint and every variant — name → (bytes, sha256), a name may be
# in a subfolder (sub/x.safetensors); hardlinked from a sibling checkpoint folder whose copy has that sha256 instead of
# downloaded again.
SHARED = {}
# MODEL: MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights + a working KV pool.
# 0 = not checked.
NEED_MEM_GIB = 0
# MODEL: the checkpoint's weight files, shell globs in its folder (./start.sh: the checkpoint's fingerprint — a shard in
# a subfolder adds its glob, e.g. "tensors/*.safetensors").
WEIGHT_GLOBS = ("*.safetensors",)
# MODEL (optional): the file that marks a checkpoint in its folder and its shard index (./start.sh start / check /
# download, tools/preflight.sh; default Hugging Face's config.json / model.safetensors.index.json) — the FITQ 2.0 pack
# (config.json + model.safetensors.index.json + fitq_manifest.json; no params.json): its manifest marks it (the table
# reads the pack in the FITQ form when it is there — tools/tensor_table.py)
CKPT_MARKER = "fitq_manifest.json"
CKPT_INDEX = "model.safetensors.index.json"


# MODEL (optional): rank 0's server process growth after start beyond rank 1's (GiB) — the post-load check's "rank 0
# server" take (server/main.py; the common default 0.2 is DeepSeek-V4.1's). Nano's measurement, kept for Flash (the same
# server side, tokenizer and tower): C–D 12-18 (results mem.md): the
# rank difference of MemAvailable over its value at ready, at most 0.98 in mem's gate (a 1.05M-token prompt's tokenizing
# high-water — rank 0's peak RSS 0.73 GiB over the moment before it — on top of the first images' and probes' 0.24),
# 0.82 in fin's session; the tower's own buffers (rank 1's since the split) are in the start's numbers already
RANK0_GIB = 1.0


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (rank 1: the tower's adapter + buffers)."""
    return ENGINE_GIB + (0.56 if rank else 0.0) + max(0, chunk - 4096) * CHUNK_GIB / 4096  # (rank 1: +0.11 + 0.13 + 0.32)


# MODEL: checks/server_check.py — the media the model reads ("image", "video"; () = text only) and the prompt rows of
# its 448×224 test image (0 = not checked); the chat template's own ways to turn thinking off as (case name, request
# fields); the rows of the first turn's prompt a next turn may read again (1: the template renders the earlier reply
# otherwise than generated, e.g. with an empty think block; 0: it keeps the reply as generated)
MEDIA = ("image",)  # stills (Pixtral tower; server/media.py)
IMAGE_ROWS = 136   # 448×224 → 16 × 8 tokens of 28 px: ([IMG] × 16 + [IMG_BREAK]) × 8, the last [IMG_END]
# MODEL (optional, a model with media): MAX_MEDIA_TOKENS = n — the default of server.max_media_tokens, a request's image
# / video tokens at most (the decoded media the server holds until they are fed); none = no cap (vLLM has none)
THINK_OFF = ()     # the encoder has no off form of its own (efforts low / high / max; the server's off: chat_model.py)
REUSE_SHORT = 0    # no generation prompt: the first prompt ends at [/INST] and a next turn holds all of it
# the tokens a plain answer generates beside its text and its end token, hidden by the parser (usage counts them, as
# vLLM): 0 when the generation prompt opens the answer
ANSWER_FRAME = 0

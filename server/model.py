"""MODEL: the model's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent). A new engine fills in every MODEL: item from its docs/model.md and its engine binding. Import has
no side effects, stdlib only."""
import os
import sys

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

# MODEL: a slot whose history ends at its last prompt's end (a request that stopped on its first token: no decode row
# read) is continued in place only at multiples of it; else the slot's checkpoint below restores and the rows from there
# are read again — so the rows run a cold read's chunks: a prompt step that starts inside a GDP chunk (P2966) has the
# same arithmetic but other bits than one read of the same tokens (the chunk's earlier positions neutral)
CONTINUE_ALIGN = CKPT_ALIGN

# MODEL: a prompt's last piece may read up to this many rows past server.chunk (with server.checkpoint_inside and the
# binding's last_ckpts — the scheduler reads a lone prompt's last piece as one LAST step saving its planned points and
# P146's prompt-end point inside it: the GDP state at a point can only be copied while a step passes it): a prompt of
# k · chunk + 1 … 64 rows ends in one step of chunk + its rest, not a chunk and a step of the 1 … 64 rows (a short
# step reads ~45 % of the routed experts: 137 ms at 31 rows, C–D 12-30 call_trace). The step buffers take chunk + 64
# rows (engine_gib: +0.03 GiB a rank, CHUNK_GIB's rate)
CHUNK_LAST = CKPT_ALIGN

# MODEL: a prompt step holding image rows has at most this many rows (the scheduler cuts it at CKPT_ALIGN): such a step
# runs without prefill lanes (engine model.cc: lanes need no image rows — nv_), so every linear takes the whole step and
# lin_forward / lin_forward_f32 stop above linear.h kMaxRows 8,192 (the GDP db, the indexer keys, the router) — with
# server.chunk 12,288 and CHUNK_LAST an image prompt's step reached 8,193 … 12,352 rows (#6). Rows keep their bits
# whatever step they fall in (the GDP chunk grid, P2966), so the cut changes no token
MEDIA_STEP_ROWS = 8192

# MODEL: server.prefill_pack takes only prompts of at most this many tokens into a shared call (0 = no limit): a
# one-sequence prompt step attends its DSA rows by the row split (P4820 dsa_rsplit: the official single pass), a step of
# several sequences by the position split (pages of 256 positions a rank: kernels/dsa kDsaPage, two partials folded) —
# the same bits only while every key lies on rank 0 (engine/tests/pack_check.py at world 2: prompts of 43 / 50 rows
# packed = alone; 700 / 4,800 differ). The short prompts a burst brings (sparkDash's decode prompts, a chat's first
# turn) share one step; longer ones are read alone
PACK_MAX_POS = 256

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
    dc = S.get("decode", {})  # (decode.copy_shared: a shared round's copies reach the logit rows — max(slots × (drafts
    # + 1), copy_rows); the table's values for R ≤ slots × (drafts + 1) are the same either way)
    rmax = dspark_cost.rmax_of(slots, DRAFTS, dc.get("copy_rows", 0) if dc.get("copy") and dc.get("copy_shared") else 0)
    pts = sorted(CHAIN_MS)
    chain = [dspark_cost.lerp(pts, B) if B <= pts[-1][0] else pts[-1][1] for B in range(1, slots + 1)]
    return {"round_cost": dspark_cost.round_cost(slots, rmax, ROUND_VERIFY_MS, ROUND_REST_MS), "rmax": rmax,
            "rate": list(DRAFT_RATES), "th": list(DRAFT_TH), "chain": chain}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    return "verify lengths by the round-cost table (drafter rule 12-13)"


class _Eng:
    """wrap's engine: every call forwarded, except draft_init — after it, P3241's factor attached or made
    (server/lrbuild.py), on every rank in step"""

    def __init__(self, eng, rank, S):
        self._eng, self._rank, self._S = eng, rank, S

    def __getattr__(self, name):
        v = getattr(self._eng, name)
        setattr(self, name, v)  # (the next lookup: a plain attribute)
        return v

    def draft_init(self, kind, args):
        f = self._eng.draft_init(kind, args)
        import lrbuild
        main = sys.modules.get("__main__")
        md = getattr(getattr(main, "a", None), "model", None) or \
            "/models/" + os.path.basename(str(self._S["paths"]["weights"]).rstrip("/"))  # (server/main.py --model)
        lrbuild.run(self._eng, self._rank, self._S, md)
        return f


def wrap(eng, rank, S):
    """MODEL (server/main.py): the engine calls of every rank through _Eng (P3241's factor at draft_init)"""
    return _Eng(eng, rank, S)


# MODEL (control.py): rank 0's log lines ./start.sh shows while it waits — the first start's factor (server/lrbuild.py)
START_PROGRESS = r"^(.\[36m)?\[lr\]"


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
ENGINE_GIB = 93.5 + 0.125 - 1.76 + 0.387 + 0.08 + 0.024 + 0.387 + 0.16  # (+ the A8 prompt decode cache, fitqp round 2:
                                          # model.cc fitq_dcache_init, ≤ 127 MiB; + P4820 dsa_rsplit's stage, 396 MiB a rank
                                          # — load log 12-28 rel-check; + P4827 pf_gdp_a8: w_decay / w_beta on both ranks
                                          # 80 MB and QA8 + DBF 6,144 B a row outside P4821's arena, 4096 rows 0.024;
                                          # + P4872 dsa_rs_long: the stages to position 262,144, 396 MiB more a rank;
                                          # + P4861 gdp_owo: the peer's input half of gdp.wo × 40, the load log 81.51 → 81.67
                                          # GiB, C–D 12-31 m5f-pfG g2 — its OQS / OQ8 rows inside the arena's slack; on
                                          # again since 2027-01-01 session28, every prompt step)
CHUNK_GIB = 2.0      # per 4096 chunk rows above 4096: step buffers (≈ 1.8× Nano's rows: H 5632, the wider GDP / DSA rows)
                     # + MoE scratch — estimate (the base layout: A–B 12-31 m5f-pfA c1, 16,448 against 8,256 rows +3.70 GiB
                     # at ready = 1.85 per 4096). With P4821 pf_arena (the default) a step row takes ~281 KB of buffers
                     # instead of 412 KB (model.cc lay_mem): against this rate's 8,256 rows the allocations add +0.48 GiB
                     # at 12,352 rows and +1.72 at 16,448 (step buffers, MoE scratch, FITQ workspace) — CHUNK_ARENA_GIB
                     # through both, the same 4096-row base (the start check: an over-estimate stays safe)
CHUNK_ARENA_GIB = 1.24 + 0.024  # (+ P4827's QA8 + DBF rows, outside the arena)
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

# The drafter sidecar (tools/drafter_nvfp4.py: the MTP layer's 10 BF16 linears and a copy of the head at NVFP4 —
# tools/tensor_table.py "Drafter sidecar"), published as DRAFTER_RELEASE: ./start.sh download puts its two files into
# paths.weights beside the pack (download_extra below → control.py download_hook: on the head, copied to the worker
# with weights_on "both"; sha256 checked; a file already there with its sha256 kept), so the serving folder is the pack
# + the sidecar. A start without them drafts with the MTP layer as the pack stores it (the target's head).
DRAFTER_RELEASE = ("Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-drafter",
                   "eaea41ea6566a39bde77685d7516f63412ae949e",
                   {"model-drafter-nvfp4.safetensors": (978079396,
                                                        "2e0a419e709df2191c0f6efa852171d43345826ca6a5d206fa2a4c6aadc97e9f"),
                    "drafter.json": (4814, "1bcbc7d6f4fae0153f793af8eacf7e5eaa84fc6023d7dadcfa0c13f9abb0a457")})
# (repo, revision, file → (bytes, sha256) as its SHA256SUMS)
# P3241's draft factor for that sidecar (server/lrbuild.py: tools/draft_lowrank.py --rank 256 over the calibration
# replies' draft states, C–D 12-29), published in the draft factors' repo (Plus-Ten/draft-head-factors, a folder a
# model; the same four files as the drafter repo's lr256/ @ 6468899c): ./start.sh download puts it into
# paths.weights/lr256/ (LR_DEST; download_extra); a first start without it in its cache takes it from there, else
# fetches it from the repo, else makes it. (repo, revision, the repo's folder, file → (bytes, sha256), the drafter.json
# sha256 it was made for)
LR_RELEASE = ("Plus-Ten/draft-head-factors", "4750e4a7dbcf282153c5160cd546ce45b082bd8e", "mistral-5-flash/lr256",
              {"lr.json": (300, "8b8e301d7db03612bb3c54493e23865d3bca6beed78de83aa2142eb32573ecb2"),
               "lr_a.r0.bin": (67108864, "32a6fa4af2c98c3e2e28721ccff55df62c3a5194cd33f0d73ab3d9b81ab4547c"),
               "lr_a.r1.bin": (67108864, "993f6b49b8e0f19d780670005e44a0e53d9b6892bfdd890ae2aa3fa2915698a5"),
               "lr_b.bin": (2883584, "88f266f57434e414aefa60cd1ebf384304d5aa2d1a75ffd1447c87b544152167")},
              DRAFTER_RELEASE[2]["model-drafter-nvfp4.safetensors"][1])
LR_DEST = "lr256"  # (the factor's folder in paths.weights)


# MODEL (server/lrbuild.py, common): P3241's factor — the patch, its input width, its files, the cache key's inputs (the
# drafter sidecar's sha256 of model-drafter-nvfp4.safetensors — the MTP layer's linears and output_draft) and whether
# LR_RELEASE was made for this pack (the same text and test as before the module was common: the caches made then stay)
LR_PATCH, LR_TAG, LR_HIDDEN = "mtp_lrhead", "P3241", 5632
LR_FILES = ("lr_a.r0.bin", "lr_a.r1.bin", "lr_b.bin")


def _drafter_json(model_dir):
    import json
    import os
    with open(os.path.join(model_dir, "drafter.json")) as f:
        return json.load(f)


def lr_key(model_dir, rank, world, fmt):
    dj = _drafter_json(model_dir)
    return f"m5f-lr format {fmt} · drafter {dj['sha256']} {dj.get('bytes')} · rank {rank} world {world}"


def lr_release_ok(model_dir, ident):
    return _drafter_json(model_dir)["sha256"] == ident


def download_extra(S):
    """./start.sh download (server/control.py download_hook): the drafter sidecar's two files (DRAFTER_RELEASE) into
    the checkpoint folder, its draft factor (LR_RELEASE) into its lr256/. → [(repo, revision, file, dest relative to the
    checkpoint folder, sha256)]"""
    repo, rev, files = DRAFTER_RELEASE
    lr_repo, lr_rev, sub, lr_files, _ = LR_RELEASE
    return [(repo, rev, f, f, sha) for f, (_, sha) in files.items()] + \
        [(lr_repo, lr_rev, f"{sub}/{f}", f"{LR_DEST}/{f}", sha) for f, (_, sha) in lr_files.items()]

# ./start.sh --ablit (server/control.py): the ablit variant — paths.weights = <serving folder>-ablit: every file of the
# serving folder (the pack + the drafter sidecar) as a hard link + the ablit sidecar (model-ablit-r1.safetensors +
# ablit.json, ABLIT_RELEASE; the engine applies its 80 rank-1 corrections at load — tools/tensor_table.py "Ablit
# sidecar"); a paths.weights already ending in -ablit stays, a --set paths.weights wins as always. ./start.sh download
# --ablit makes the folder on every node (ablit_make: hard links, the two files from Hugging Face, sha256 checked; the
# original folder only read); check --ablit and every start look at it (ablit_check: the [ablit] line). README "Weights".
ABLIT_SUFFIX = "-ablit"
ABLIT_RELEASE = ("Plus-Ten/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw-ablit",
                 "a763acbaae7eedf32c0206a721d5ea4a40556cee",
                 {"model-ablit-r1.safetensors": (3169368, "abb5c6ad24854b0bf14ee64c8011cd15a3073ba4633ea256c0d5819b04902a2a"),
                  "ablit.json": (3033, "e39e9584fb4839491656b4d0187115aefb9f16f6058e86f3553fda8bd7781003")},
                 80)  # (repo, revision, file → (bytes, sha256) as its SHA256SUMS, rank-1 corrections)
ABLIT_FILES = tuple(ABLIT_RELEASE[2])  # (the sidecar, its description)


def ablit_sets(S):
    w = str(S["paths"]["weights"] or "").rstrip("/")
    if not w:
        raise ValueError("--ablit: set paths.weights (the serving folder: the pack + the drafter sidecar) first")
    src = w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else w
    return ([f"paths.weights={src + ABLIT_SUFFIX}"],
            f"make it with `./start.sh download --ablit` (hard links of {src}'s files + the ablit sidecar from "
            f"{ABLIT_RELEASE[0]}, on every node; README \"Weights\")")


def _ablit_sidecar(folder):
    """The ablit sidecar in folder (read here, on the head) → (rank-1 count, the two files' sha256); ValueError: what is
    wrong. Checked as the table generator checks it (tools/tensor_table.py ablit_sidecar): ablit.json rank1, its keys
    once each, the safetensors' tensors exactly <key>.r1_q / .r1_z / .r1_c, F32 vectors (r1_c [1]), size and sha256
    ablit.json's."""
    import hashlib
    import json
    import struct
    side, desc = (os.path.join(folder, x) for x in ABLIT_FILES)
    for p in (side, desc):
        if not os.path.isfile(p):
            raise ValueError(f"{os.path.basename(p)} missing")
    raw = open(desc, "rb").read()
    try:
        rj = json.loads(raw)
    except ValueError:
        raise ValueError(f"{ABLIT_FILES[1]}: not JSON") from None
    keys = rj.get("keys") or []
    if rj.get("format") != "rank1" or rj.get("file") != ABLIT_FILES[0] or len(set(keys)) != len(keys) or not keys:
        raise ValueError(f"{ABLIT_FILES[1]}: not a rank1 description of {ABLIT_FILES[0]} with distinct keys")
    data = open(side, "rb").read()
    n = struct.unpack("<Q", data[:8])[0] if len(data) >= 8 else 0
    try:
        hdr = json.loads(data[8:8 + n]) if 0 < n < len(data) else None
    except ValueError:
        hdr = None
    if not isinstance(hdr, dict):
        raise ValueError(f"{ABLIT_FILES[0]}: not a safetensors file")
    hdr.pop("__metadata__", None)
    want = {f"{k}.{leaf}" for k in keys for leaf in ("r1_q", "r1_z", "r1_c")}
    if set(hdr) != want:
        raise ValueError(f"{ABLIT_FILES[0]}: its tensors are not the {len(keys)} keys' r1_q / r1_z / r1_c")
    if any(v.get("dtype") != "F32" or len(v.get("shape", ())) != 1 or (k.endswith(".r1_c") and v["shape"] != [1])
           for k, v in hdr.items()):
        raise ValueError(f"{ABLIT_FILES[0]}: a tensor not an F32 vector (r1_c [1])")
    sha = hashlib.sha256(data).hexdigest()
    if len(data) != rj.get("bytes") or sha != rj.get("sha256"):
        raise ValueError(f"{ABLIT_FILES[0]}: {len(data)} B sha256 {sha[:12]}, {ABLIT_FILES[1]} says "
                         f"{rj.get('bytes')} B {str(rj.get('sha256'))[:12]}")
    return len(keys), (sha, hashlib.sha256(raw).hexdigest())


def _ablit_where(ctl):
    """(the --ablit folder, its source folder — "" when the folder does not end in ABLIT_SUFFIX: a --set one)"""
    w = ctl.S["paths"]["weights"].rstrip("/")
    return w, (w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else "")


def _ablit_list(ctl, r, w, src):
    """rank r's look: (the two files' sha256 or "", {file: (bytes, inode)} of w, the same of src or None)"""
    import shlex
    q = shlex.quote
    sums = " ".join(q(os.path.join(w, x)) for x in ABLIT_FILES)
    o = ctl.sh(r, f"for f in {sums}; do echo \"$(sha256sum < \"$f\" 2>/dev/null | cut -c1-64)\"; done; echo --; "
                  f"find {q(w)} -type f -printf '%s %i %P\\n' 2>/dev/null; echo --; " +
                  (f"find {q(src)} -type f -printf '%s %i %P\\n' 2>/dev/null" if src else "true")).stdout
    parts = (o.split("--\n") + ["", ""])[:3]

    def files(t):
        out = {}
        for line in t.splitlines():
            s, i, name = (line.split(" ", 2) + ["", ""])[:3]
            if name:
                out[name] = (int(s), i)
        return out
    return tuple(parts[0].split()), files(parts[1]), (files(parts[2]) if src else None)


def ablit_check(ctl):
    """(control.py ablit_state, once the folder's MARKER is on the head) → (what is wrong, "" = good; the [ablit]
    line's words): the sidecar whole on the head (_ablit_sidecar), the same two files (sha256) on every node, every file
    of the source folder there at its size (hard links counted)."""
    w, src = _ablit_where(ctl)
    how = ablit_sets(ctl.S)[1]
    try:
        n, sums = _ablit_sidecar(w)
    except ValueError as e:
        return f"{w} on {ctl.node(0)}: {e} — move it away, then {how}", ""
    rel = tuple(v[1] for v in ABLIT_RELEASE[2].values())
    words = (f"sidecar {n} rank-1 · sha256 {sums[0][:12]} " +
             (f"= {ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]}" if sums == rel and n == ABLIT_RELEASE[3]
              else "(not the release's: made by tools/ablit_sidecar.py?)"))
    linked = []
    for r in ctl.ranks:
        got, have, orig = _ablit_list(ctl, r, w, src)
        if not have:
            return f"{w}: not on {ctl.node(r)} — {how}", words
        if got != sums:
            return (f"{w} on {ctl.node(r)}: {', '.join(ABLIT_FILES)} not the head's (sha256) — move it away, then "
                    f"{how}"), words
        if orig is not None:
            if not orig:
                return f"{src} on {ctl.node(r)}: no files to compare with", words
            miss = [f for f, (s, _) in orig.items() if have.get(f, (None,))[0] != s]
            if miss:
                return (f"{w} on {ctl.node(r)}: {len(miss)} of {src}'s files missing or of another size "
                        f"({miss[0]}…) — move it away, then {how}"), words
            linked.append(sum(1 for f, (_, i) in orig.items() if have[f][1] == i))
    if src:
        words += (f" · {os.path.basename(src)}'s {len(orig)} files there on {ctl.nodes_txt} (hard links "
                  f"{'/'.join(map(str, linked))})")
    else:
        words += f" · same on {ctl.nodes_txt}"
    return "", words


def _ablit_fetch(name, dst, size, sha):
    """ABLIT_RELEASE's file `name` into dst (stdlib; HF_ENDPOINT, HF_TOKEN from the environment — the token only as the
    header), its size and sha256 checked; → "" or what failed"""
    import hashlib
    import time
    import urllib.request
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{ep}/{ABLIT_RELEASE[0]}/resolve/{ABLIT_RELEASE[1]}/{name}"
    hdr = {"User-Agent": "plus-ablit/1.0"}
    if os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    err = ""
    for t in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                data = r.read()
            got = hashlib.sha256(data).hexdigest()
            if len(data) == size and got == sha:
                with open(dst, "wb") as f:
                    f.write(data)
                return ""
            err = f"{name}: {len(data)} B sha256 {got[:12]}, want {size} B {sha[:12]}"
        except Exception as e:  # noqa: BLE001 (any network failure: tried again, then said)
            err = f"{url}: {e}"
        time.sleep(3 * (t + 1))
    return err


def ablit_make(ctl, args):
    """./start.sh download --ablit [--dry-run] (control.py): the --ablit folder on every node where it is missing —
    <folder>.part: hard links of every file of the source folder (cp -al; the original only read), the two sidecar files
    (fetched once on the head, copied to the workers), their sha256 checked on that node, renamed into place; a node
    that has the folder keeps it. Then the [ablit] line (ablit_check). → exit code"""
    import shlex
    import shutil
    import subprocess
    import tempfile
    import qlog
    q = shlex.quote
    other = [a for a in args if a != "--dry-run"]
    if other:
        qlog.fail("download", f"download --ablit takes only --dry-run (not {other[0]!r}) — the pack itself: "
                              "./start.sh download (without --ablit)")
    w, src = _ablit_where(ctl)
    if not src:
        qlog.fail("ablit", f"paths.weights {w} (--set) does not end in {ABLIT_SUFFIX}: download --ablit makes "
                           f"<serving folder>{ABLIT_SUFFIX} from paths.weights — leave paths.weights at the serving folder")
    part = w + ".part"
    st = {}
    for r in ctl.ranks:
        st[r] = ctl.sh(r, f"if [ -f {q(w)}/{CKPT_MARKER} ]; then echo have; elif [ -e {q(w)} ]; then echo other; "
                          f"elif [ ! -f {q(src)}/{CKPT_MARKER} ]; then echo nosrc; "
                          f"elif [ -e {q(src)}/{ABLIT_FILES[1]} ]; then echo ablit; else echo make; fi").stdout.strip()
        n = ctl.node(r)
        if st[r] == "nosrc":
            qlog.fail("ablit", f"{n}: {src} holds no pack (no {CKPT_MARKER}) — ./start.sh download first (without --ablit)")
        if st[r] == "other":
            qlog.fail("ablit", f"{n}: {w} exists without the pack's {CKPT_MARKER} — move it away, then run again")
        if st[r] == "ablit":
            qlog.fail("ablit", f"{n}: {src} has an {ABLIT_FILES[1]} of its own — paths.weights should be the serving "
                               f"folder without the sidecar")
        if st[r] not in ("have", "make"):
            qlog.fail("ablit", f"{n}: no answer ({st[r] or 'ssh failed'})")
    todo = [r for r in ctl.ranks if st[r] == "make"]
    if "--dry-run" in args:
        for r in ctl.ranks:
            qlog.info("download", f"dry run · {ctl.node(r)}: {w} " + (
                "present (kept)" if st[r] == "have" else
                f"would be made: hard links of {src}'s files + {', '.join(ABLIT_FILES)} from "
                f"{ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]}"))
        return 0
    if todo:
        stage = tempfile.mkdtemp(prefix="plus-ablit-")
        try:
            qlog.info("download", f"{ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]}: {', '.join(ABLIT_FILES)}")
            for name, (size, sha) in ABLIT_RELEASE[2].items():
                err = _ablit_fetch(name, os.path.join(stage, name), size, sha)
                if err:
                    qlog.fail("download", err)
            want = " ".join(v[1] for v in ABLIT_RELEASE[2].values())
            for r in todo:
                n = ctl.node(r)
                o = ctl.sh(r, f"rm -rf -- {q(part)} && mkdir -p {q(part)} && cp -al -- {q(src)}/. {q(part)}/ && echo ok")
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: hard links of {src} into {part} failed (the same disk?): "
                                       f"{o.stderr.strip()[-200:]}")
                files = [os.path.join(stage, x) for x in ABLIT_FILES]
                if r == 0:
                    for f in files:
                        shutil.copyfile(f, os.path.join(part, os.path.basename(f)))
                else:
                    sa, t = ctl.data_ssh(r, fast=ctl.world > 2)
                    c = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), *files, f"{t}:{part}/"],
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
                    if c.returncode:
                        qlog.fail("ablit", f"copy of the sidecar to {n} failed: {c.stderr.strip()[-200:]}")
                sums = " ".join(q(os.path.join(part, x)) for x in ABLIT_FILES)
                o = ctl.sh(r, f"[ \"$(for f in {sums}; do sha256sum < \"$f\" | cut -c1-64; done | xargs)\" = {q(want)} ] "
                              f"&& mv -T -- {q(part)} {q(w)} && echo ok")
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: the sidecar's sha256 in {part} is not the release's, or the rename "
                                       f"failed: {o.stderr.strip()[-200:]}")
                qlog.info("download", f"{n}: {w} made")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    bad, words = ablit_check(ctl)
    if bad:
        qlog.fail("ablit", bad)
    qlog.ok("ablit", f"{w} · " + words + ("" if todo else " · present (nothing made)"))
    return 0


# MODEL (optional): rank 0's server process growth after start beyond rank 1's (GiB) — the post-load check's "rank 0
# server" take (server/main.py; the common default 0.2 is DeepSeek-V4.1's). Nano's measurement, kept for Flash (the same
# server side, tokenizer and tower): C–D 12-18 (results mem.md): the
# rank difference of MemAvailable over its value at ready, at most 0.98 in mem's gate (a 1.05M-token prompt's tokenizing
# high-water — rank 0's peak RSS 0.73 GiB over the moment before it — on top of the first images' and probes' 0.24),
# 0.82 in fin's session; the tower's own buffers (rank 1's since the split) are in the start's numbers already
RANK0_GIB = 1.0


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows (rank 1: the tower's adapter + buffers)."""
    # (rank 1: +0.11 + 0.13 + 0.32; P4821 pf_arena, on by default: its rate)
    return ENGINE_GIB + (0.56 if rank else 0.0) + max(0, chunk - 4096) * CHUNK_ARENA_GIB / 4096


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

# [prefix] (server/diskcache.py): the prefill rate a restore from disk is weighed against before the server measured its
# own (a cold prompt's tok/s, 128K, README 1.0.16)
PREFIX_PREFILL_TPS = 2837

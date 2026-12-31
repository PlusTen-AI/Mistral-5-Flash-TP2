#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview @418b84aa) on our
EXL3 pack (quant/m5f/convert: layout.py / finish.py — the checkpoint's own names, Mistral's consolidated layout). Stdlib
only. Started from the Nano table (models/mistral-5-nano/tools/tensor_table.py: this model family's TP2 placement) and
DeepSeek-V4.1's (models/deepseek-v4.1-flash/tools/tensor_table.py: the EXL3 pack — the `lin` split of a linear's
parts, the index's weight_map followed, --synth).

  python3 tools/tensor_table.py <pack dir> <out.tsv> [--world 2]
  python3 tools/tensor_table.py --synth <ckpt headers.json> <params.json> <widths.json> <out.tsv> [--world 2]
         (before the pack exists: the pack's tensors from the original checkpoint's headers ({file: safetensors header},
          quant/m5f/ckpt-meta/m5f-headers.json) and a widths plan — names, dtypes, shapes, rules exact; files those
          finish.py writes; offsets -1)
  python3 tools/tensor_table.py --mem <ckpt headers.json> <params.json> [--world 2] [--rows 3.0:4,3.3:4,…] [--ctx N]
         [--slots N] [--chunk N] [--hidden <json>]   the memory plan per rank for width rows (routed-expert mean :
         trunk width), no TSV; --hidden: every routed expert's own hidden (below) instead of 7168

widths.json (--synth): the pack's own params.json (its quantization_config.widths: experts {layer: {up: [512], down:
[512]}}, trunk {key: K} with output / output_draft, mtp_experts K), its widths dict alone, or a plan
{"experts": K | {"up": K, "down": K}, "trunk": K | {kind: K}, "head": 6, "draft_head": 4, "indexer_wq_b": 6, "mtp": 4,
"mtp_experts": 4} (kinds gdp dsa latent shared dense — quant/m5f/convert/layout.py's; a mean expert width off the EXL3
grid only in --mem). A plan may also hold "expert_hidden" (below).

Routed expert hidden widths: the pack's params.json quantization_config.expert_hidden {"<layer>": [N_0 … N_511]} gives
each routed expert of that MoE layer (the layer index of its tensor names) its own hidden N_e — w1 [N_e, 1536], w2
[1536, N_e]: trellis [96, N_e/16, 16 K] / [N_e/16, 96, 16 K], svh / suh [N_e]; a multiple of 128 · world, at most
moe.expert_hidden_dim. A layer it does not list (or no such key) keeps every expert at expert_hidden_dim; the MTP
layer's experts always do. --hidden / --synth take the same dict alone, a params.json or a plan holding it.

The pack's files: consolidated.safetensors.index.json's weight_map, as Hugging Face loaders read it — each tensor from
the file the index names only (a sidecar shard the index re-points some keys to — the uncensored pack, attach.py —
replaces them; their old copies stay unread); a header tensor the index does not list, or an entry no header holds,
fails. No index: every *.safetensors, a name in two files fails.

Writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin load
  layer   the sublayer of hybrid_layer_pattern the tensor sits under (0 … 91: an MoE's tensors under its mixer's index, a
          dense FFN's under its own — docs/model.md), 92 = the MTP layer, −1 = model-global / vision
  block   embed lm_head draft_head norm conn gdp dsa indexer router latent shared expert dense mtp mtp_expert vision
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · own:k · d<k>
  lin     an EXL3 linear's split (its trellis / suh / svh / mul1 rows): out | in | rep; '-' for a plain tensor
  load    the form the loader keeps: exl3 (a part as stored: trellis int16, suh / svh fp16, mul1 int32) · bf16 · f32
          (router_biases) · f32<bf16 (BF16 stored, held fp32 exactly: A_log, dt_bias, the wide residual's logits)

EXL3 linear <key> (exllamav3 b1adc573, mul1 codebook; "every matrix is (in, out)"): trellis int16 [in/16, out/16, 16·K]
(K = bits: 2.5 / 3.5 = 40 / 56 words a 256-weight tile), suh fp16 [in], svh fp16 [out], mul1 int32 []. The 128-point
Hadamard on input and output is block-diagonal and a tile decodes alone, so a cut at 128-feature boundaries is the same
linear's part, bit for bit (DeepSeek-V4.1's rule; every EXL3 split here is checked a multiple of 128 a rank):
  out  output features in W parts: trellis d1 + svh d0 (suh, mul1 rep)
  in   input features in W parts:  trellis d0 + suh d0 (svh, mul1 rep) → a partial, summed by the all-reduce
Encoded (layout.py, --trunk exl3 --mtp exl3; the rest as stored): the GDP wq / wk / wv / wo_gate / wo, the DSA wq / wk /
wv / wo, the indexer's wq_b, the latent down / up, the shared w1 / w2, the dense w1 / w2, the routed experts, the head
`output` (6 bits), the drafter's own head copy `output_draft` (4 bits, the same head Hessian: model-top), the whole MTP
layer (4 bits: its DSA / indexer wq_b / latent / shared / experts and mtp_linear). A pack with params.json
quantization_config.mtp "keep" (finish.py --mtp keep) holds the MTP layer as stored instead: its linears BF16 (mtp_linear d1
— rank 0 the e half; shared w1 d0, w2 d1; DSA / indexer wq_b / latent rep), its experts MXFP4 (w1 + w1 scale d0, w2 + w2
scale d1: load e2m1 / ue8m0).

TP2 placement (Nano's, docs/model.md; the EXL3 parts by DeepSeek-V4.1's split rules):
- vocabulary halves: tok_embeddings by rows (d0: 131,072 a rank — a lookup on the owning rank + a combine), the head
  and the draft head out (131,072 columns a rank → the fp32 logits gathered)
- GDP 20 / 20 heads (every projection head-major: wk [h][j][128], wv [h][j][64], w_beta [h][j]): wq / wk / wv / wo_gate
  out (2560 / 7680 / 3840 / 1280 a rank); w_decay [40, H] / w_beta [120, H] (BF16), the three conv filters, A_log /
  dt_bias, o_norm d0; wo in (1280 a rank → a partial, all-reduced)
- DSA: every head on every rank — wq / wk / wv / wo rep (its KV and indexer keys split by position: the cache, not the
  table); the indexer rep (wq_b EXL3 6 bits; wk, weights_proj, q_input_norm, k_norm as stored)
- MoE: router (gate.weight BF16, router_biases F32), the latent down / up (EXL3) and routed_expert_norm rep; routed
  experts by their hidden: w1 out (7168 → 3584 a rank), w2 in (3584 a rank — a rank's latent sum is a partial,
  all-reduced); the shared expert w1 out, w2 in
- dense FFN (sublayers 1, 3, 89, 91): w1 out (22528 → 11264 a rank), w2 in
- norms, connection scalars (incl. shortcut_moe_*), final norm, readout: rep
- MTP: mtp_linear [5632 ← 11264] in (rank 0 the e half of [e ‖ h], rank 1 the h half — the fork's RowParallel
  input_is_parallel); its DSA, indexer, router, latent, norms rep; its experts and shared expert as the trunk's
  (Flash's MTP has no shortcut tensors)
- vision tower: every layer split by columns between the two ranks (12-24 m5fvis; was rank 0 only, Nano's choice):
  attention.wq / wk / wv by output rows (d0: 8 heads a rank), wo, feed_forward.w1 / w3 / w2 by output rows (d0), the
  layer norms, patch_conv and ln_pre rep; pre_mm_projector_norm, the patch merger and the adapter rank 1 (own:1) —
  model/vision.h: each rank computes its heads and its output columns from whole rows, row gathers put the halves
  together (bit for bit the one-rank tower at half its FLOPs a rank); rank 1 holds the output rows, rank 0 writes zero
  rows for the images and the vocabulary-split embedding's all-reduce adds them. World 1: everything own:0
The BF16 natives split by heads (w_decay 20 rows a rank, …) need no 128 rule: they are not tiles.

FITQ: a FITQ 2.0 pack (Mia-AiLab's NemoChonk-Flash FITQ2 3.5bpw, HF @382e7a98 — the served pack since 12-24; a folder
with fitq_manifest.json takes this form): config.json (Hugging Face's — checked field by field against the checkpoint's
params.json, tools/ckpt_params.json, which the table then uses; expert_hidden from its moe_intermediate_size_per_layer,
one width a pruned layer), model.safetensors.index.json, the manifest's records (quant/m5f/kl/fitq2.py: the format as
read from the pack). Rows: an exact record as stored under its name (the natives, the MTP layer — BF16 + MXFP4, read as
a --mtp keep pack's —, the vision tower); a packed record (our key: "<key>.weight" → <key>, a routed expert's gate_up /
down → w1 / w2) as <key>.streams U32 [K/16, N/16, W] (W 28 / 40 / 48 = fq3p5 / fq5 / fq6), <key>.s_row F32 [N],
<key>.out_signs U32 [N/32] (not the head: its output is not rotated) and <key>.sign_in U32 [K/32] = the bits of its signs
record (shared records — a mixer's q / k / v (/ gate), a layer's expert gate_up — one row per user, the same bytes).
Every code's unit is one fp32 constant (FITQ_CODES, checked), rotations 128 in / 128 out (head out 1). The `lin` split as
the EXL3 one, the parts' rules: out = streams d1 + s_row d0 + out_signs d0 (sign_in rep), in = streams d0 + sign_in d0
(s_row, out_signs rep). A cut at 128-blocks keeps every Hadamard block and sign word whole; a routed expert hidden that
is 128-blocks but not 2 × 128-blocks (pruned layers 14 / 23 / 28 / 30) splits unevenly at a block (block_bounds: rank 0
⌊nb/2⌋ blocks, rank 1 the rest) — rng (dim 0) / rng1 (dim 1) rules with the same bounds on every part. load = fitq.

Drafter sidecar (a FITQ folder with drafter.json — tools/drafter_nvfp4.py: the serving folder = the pack's files
hard-linked + model-drafter-nvfp4.safetensors + drafter.json): the MTP layer's BF16 linear records drafter.json
"replaces" (mtp_linear, DSA wq / wk / wv / wo, indexer wq_b, latent down / up, shared w1 / w2: exact BF16 records of the
manifest, checked) are not read as <key>.weight — each stays in the table as <key>.bf16 (block mtp_bf16, load bf16, the
weight's split; not in the memory groups: the engine reads it only for P3271 mtp_mx8's MXFP8 copy); the sidecar gives
each as modelopt NVFP4 — <key>.weight U8 [n, k/2], <key>.weight_scale
F8_E4M3 [n, k/16], <key>.weight_scale_2 F32 [] — and the draft head output_draft the same way (from the checkpoint's
BF16 head). Rules: the BF16 record's split on the codes and the scales alike (mtp_linear d1, shared w1 d0 / w2 d1, the
rest rep; output_draft d0: the vocabulary halves), weight_scale_2 rep; load e2m1 / e4m3 / f32. The sidecar's key set
must be exactly drafter.json's (no partial drafter); the MXFP4 experts and the natives stay the pack's.

Ablit sidecar (a FITQ folder with ablit.json — results/runs/2026-12-24-fitq/ablit decomp.py: the DWM edits of
Blackfrost-Research NemoChonk-Flash-422B-A24B-Derisked as rank-1 corrections W' = W − c·q·zᵀ; the serving folder = the
pack's files hard-linked + the drafter sidecar + model-ablit-r1.safetensors + ablit.json): per corrected linear
<key>.r1_q F32 [out], <key>.r1_z F32 [in], <key>.r1_c F32 [1] (block "ablit", load f32), only GDP / DSA wo, the latent
up and the shared w2 (the engine's four sites: model/layer.cc), each key a FITQ linear of the pack. Rules: z d0 where the
linear is row-parallel (GDP wo, shared w2: the "in" split's halves), else rep; q, c rep. The sidecar's key set must be
exactly ablit.json's, its size and sha256 ablit.json's."""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)
TILE = 128  # an EXL3 split's granularity a rank: the 128-point Hadamard blocks (a test of tiny shapes sets 16: whole tiles)

COLS = "name file offset nbytes dtype shape layer block part tp lin load".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
PARTS = ("trellis", "suh", "svh", "mul1")  # an EXL3 linear's tensors (the pack's <key>.<part>)
INDEX = "consolidated.safetensors.index.json"
HEAD, DRAFT_HEAD = "output", "output_draft"
PATTERN = ""  # params.json hybrid_layer_pattern (main)
MTP_LAYER = 92  # (= len(PATTERN), set in main)
P = {}  # params.json
W = {}  # the widths: {"experts": {layer: {"up": [..], "down": [..]}}, "trunk": {key: K}, "mtp_experts": K}
KEEP = False  # the pack's MTP layer as stored (params.json quantization_config.mtp "keep": finish.py --mtp keep — module doc)
HIDDEN = {}  # the routed experts' own hidden widths: {layer: [N_e × num_experts]} (module doc; absent: expert_hidden_dim)
VISION = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")
GRID = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)  # EXL3 widths (half bits only below 4: tile_k)
# ---- FITQ 2.0 packs (module doc "FITQ"): the form of the encoded linears, "exl3" (ours) or "fitq" (table_fitq)
FORM = "exl3"
FITQ_INDEX, FITQ_MANIFEST = "model.safetensors.index.json", "fitq_manifest.json"
FITQ_PARTS = ("streams", "s_row", "out_signs", "sign_in")  # a FITQ linear's rows (sign_in: its signs record's bits)
# code → (words a 256-value tile, unit (every record of the code carries this fp32 value: checked), centre)
# (quant/m5f/kl/fitq2.py CODES; the pack's manifest meta codes / signature_inputs)
FITQ_CODES = {"fq3p5": (28, 0.14546477794647217, 21.0), "fq5": (40, 0.033017490059137344, 114.5),
              "fq6": (48, 0.0354977548122406, 120.0)}
FCODE = {}  # (fitq) our key → (code, rot_in, rot_out, N, K) of its packed record
DRAFTER_JSON = "drafter.json"  # (fitq) the drafter sidecar's description (module doc "Drafter sidecar")
ABLIT_JSON = "ablit.json"  # (fitq) the ablit sidecar's description (module doc "Ablit sidecar")
R1KEYS = set()  # (fitq + ablit sidecar) the linears with a rank-1 correction (<key>.r1_q / .r1_z / .r1_c)
R1_LEAF = ("r1_q", "r1_z", "r1_c")
R1_RE = r"layers\.(\d+)\.(attention\.wo|routed_expert_up_proj|shared_experts\.w2)"  # (the engine's four sites)
NVKEYS = set()  # (fitq + drafter sidecar) the keys held as NVFP4 (<key>.weight / .weight_scale / .weight_scale_2)
NV_LEAF = {"weight": ("U8", "e2m1"), "weight_scale": ("F8_E4M3", "e4m3"), "weight_scale_2": ("F32", "f32")}
CKPT_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt_params.json")  # the checkpoint's params.json


# ---- classification ---------------------------------------------------------------------------------------------
def _gdp(q):
    """attention.<q> of a GDP sublayer → (block, part, rule)"""
    m = re.fullmatch(r"(wq|wk|wv|wo_gate|wo)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q)
    if m:
        return "gdp", m.group(1), "in" if m.group(1) == "wo" else "out"
    if re.fullmatch(r"(w_beta|w_decay)\.weight", q):  # (both ranks' heads on each: the engine's P4827 runs them on its rows)
        return "gdp", q.rsplit(".weight", 1)[0], "tp:rep"
    if re.fullmatch(r"[qkv]_conv1d\.weight|decay\.(A_log|dt_bias)|o_norm\.weight", q):
        return "gdp", q.rsplit(".weight", 1)[0], "tp:d0"
    raise SystemExit(f"unclassified GDP tensor attention.{q} (wq / wk / wv / wo_gate / wo must be EXL3)")


def _dsa(q):
    """attention.<q> of a DSA sublayer (or the MTP layer's) → (block, part, rule)"""
    m = re.fullmatch(r"(wq|wk|wv|wo)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q)
    if m:
        return "dsa", m.group(1), "rep"
    if re.fullmatch(r"indexer\.wq_b\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q):
        return "indexer", "wq_b", "rep"
    if re.fullmatch(r"indexer\.(wk|weights_proj)\.weight|indexer\.(q_input_norm|k_norm)\.(weight|bias)", q):
        return "indexer", q.split(".")[1], "tp:rep"
    raise SystemExit(f"unclassified DSA tensor attention.{q} (wq / wk / wv / wo / indexer.wq_b must be EXL3)")


def _ffn(q, mtp=False):
    """an FFN tensor (MoE: under the mixer's index; dense: under its own) → (block, part, rule)"""
    m = re.fullmatch(r"experts\.(\d+)\.(w1|w2)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q)
    if m:
        if int(m.group(1)) >= P["moe"]["num_experts"]:
            raise SystemExit(f"expert index {m.group(1)}")
        return ("mtp_expert" if mtp else "expert"), m.group(2), "out" if m.group(2) == "w1" else "in"
    m = re.fullmatch(r"(shared_experts|ffn\.ffn)\.(w1|w2)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q)
    if m:
        return ("shared" if m.group(1) == "shared_experts" else "dense"), m.group(2), \
            "out" if m.group(2) == "w1" else "in"
    if q in ("gate.weight", "router_biases"):
        return "router", q.split(".")[0], "tp:rep"
    m = re.fullmatch(r"routed_expert_(down_proj|up_proj)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", q)
    if m:
        return "latent", "routed_expert_" + m.group(1), "rep"
    if q == "routed_expert_norm.weight":
        return "latent", "routed_expert_norm", "tp:rep"
    raise SystemExit(f"unclassified FFN tensor {q} (experts / shared / dense / latent linears must be EXL3)")


def _mtp_keep(name):
    """(KEEP) an MTP tensor the pack holds as stored where an EXL3 pack encodes it → (layer, block, part, rule), or None
    (the natives both forms share: classify's own rules)"""
    L = str(MTP_LAYER)
    key, leaf = name.rsplit(".", 1)
    if leaf == "bf16" and key in NVKEYS:                   # (P3271: a replaced BF16 record — its weight's rule)
        k = _mtp_keep(key + ".weight")
        return k[0], "mtp_bf16", k[2], k[3]
    if leaf != "weight" and (key not in NVKEYS or leaf not in NV_LEAF):
        if not re.fullmatch(r"mtp_layers\.0\.experts\.\d+\.w[12]", key):
            return None                                    # (natives: classify's own rules)
    if leaf == "weight_scale_2" and key in NVKEYS:
        return L, "mtp", key.rsplit(".", 1)[-1], "tp:rep"  # (the drafter sidecar's NVFP4 global scale)
    # (a BF16 record's rule; the drafter sidecar's NVFP4 codes and block scales split the same dim alike)
    if key == "mtp_linear":
        return L, "mtp", "mtp_linear", "tp:d1"            # [5632 ← 11264]: rank 0 the e half, rank 1 the h half
    m = re.fullmatch(r"mtp_layers\.0\.(.+)", name)
    if not m:
        return None
    q = m.group(1)
    if re.fullmatch(r"attention\.(wq|wk|wv|wo|indexer\.wq_b)\.weight(_scale)?", q):
        return L, "mtp", q.split(".")[-2], "tp:rep"
    if re.fullmatch(r"routed_expert_(down|up)_proj\.weight(_scale)?", q):
        return L, "mtp", q.split(".")[0], "tp:rep"
    m = re.fullmatch(r"shared_experts\.(w1|w2)\.weight(_scale)?", q)
    if m:
        return L, "mtp", m.group(1), "tp:d0" if m.group(1) == "w1" else "tp:d1"
    m = re.fullmatch(r"experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)", q)
    if m:
        if int(m.group(1)) >= P["moe"]["num_experts"]:
            raise SystemExit(f"expert index {m.group(1)}")
        return L, "mtp_expert", m.group(2), "tp:d0" if m.group(2) == "w1" else "tp:d1"
    return None


def classify(name):
    """→ (layer, block, part, rule): rule 'out' | 'in' | 'rep' for an EXL3 linear's parts, or 'tp:<rule>'"""
    key, _, leaf = name.rpartition(".")
    if leaf in R1_LEAF and key in R1KEYS:                  # (the ablit sidecar: z split as the linear's input)
        m = re.fullmatch(R1_RE, key)
        rp = m.group(2) == "shared_experts.w2" or (m.group(2) == "attention.wo" and PATTERN[int(m.group(1))] == "M")
        return m.group(1), "ablit", key, "tp:d0" if leaf == "r1_z" and rp else "tp:rep"
    if name == "tok_embeddings.weight":
        return "-1", "embed", "tok_embeddings", "tp:d0"
    m = re.fullmatch(r"(output|output_draft)\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", name)
    if m:
        return "-1", ("lm_head" if m.group(1) == HEAD else "draft_head"), m.group(1), "out"
    m = re.fullmatch(r"output_draft\.(weight|weight_scale|weight_scale_2)", name)
    if m and DRAFT_HEAD in NVKEYS:                         # (the drafter sidecar's NVFP4 head copy: vocabulary halves)
        return "-1", "draft_head", DRAFT_HEAD, "tp:rep" if m.group(1) == "weight_scale_2" else "tp:d0"
    if name in ("norm.weight", "wide_residual_readout.read_logit"):
        return "-1", ("norm" if name[0] == "n" else "conn"), name.rsplit(".", 1)[0], "tp:rep"
    if name.startswith(VISION):
        return "-1", "vision", name, vision_rule(name)
    if name.startswith("mtp_"):
        k = _mtp_keep(name) if KEEP else None
        if k:
            return k
        if re.fullmatch(r"mtp_linear\.(trellis|suh|svh|mul1|streams|s_row|out_signs|sign_in)", name):
            return str(MTP_LAYER), "mtp", "mtp_linear", "in"
        if re.fullmatch(r"mtp_norm(_e|_h)?\.weight", name):
            return str(MTP_LAYER), "mtp", name.split(".")[0], "tp:rep"
        m = re.fullmatch(r"mtp_layers\.0\.(.+)", name)
        if not m:
            raise SystemExit(f"unclassified MTP tensor {name}")
        q = m.group(1)
        if q in ("attention_norm.weight", "ffn_norm.weight"):
            return str(MTP_LAYER), "mtp", q.split(".")[0], "tp:rep"
        if q.startswith("attention."):
            blk, part, rule = _dsa(q[len("attention."):])
        else:
            blk, part, rule = _ffn(q, mtp=True)
        return str(MTP_LAYER), ("mtp" if blk != "mtp_expert" else blk), part, rule
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    L, q = int(m.group(1)), m.group(2)
    if L >= len(PATTERN):
        raise SystemExit(f"{name}: sublayer {L} past the pattern")
    ch = PATTERN[L]
    if re.fullmatch(r"(attention|ffn)_connection\.(reader\.read_logit|writer\.write_logit|"
                    r"writer\.discount\.retention_logit)|shortcut_moe_reader\.read_logit", q):
        return str(L), "conn", q.rsplit(".", 1)[0], "tp:rep"
    if q in ("attention_norm.weight", "ffn_norm.weight", "shortcut_moe_pre_norm.weight"):
        return str(L), "norm", q.split(".")[0], "tp:rep"
    if q.startswith("attention."):
        if ch == "M":
            blk, part, rule = _gdp(q[len("attention."):])
        elif ch == "*":
            blk, part, rule = _dsa(q[len("attention."):])
        else:
            raise SystemExit(f"{name}: a mixer tensor under sublayer {L} ({ch!r})")
        return str(L), blk, part, rule
    blk, part, rule = _ffn(q)
    want = "-" if blk == "dense" else ("*M" if blk in ("expert", "router", "latent", "shared") else "")
    if ch not in want:
        raise SystemExit(f"{name}: a {blk} tensor under sublayer {L} ({ch!r}; docs/model.md)")
    return str(L), blk, part, rule


def vision_rule(name):
    """the vision tower's rule (module doc): every layer's linears by output rows (d0), its norms, patch_conv and ln_pre
    rep, pre_mm_projector_norm, the merger and the adapter rank 1 (world 1: all rank 0); every tensor of the tower
    checked by name"""
    if WORLD == 1:
        lo = hi = rep = "tp:own:0"
    else:
        lo, hi, rep = "tp:d0", "tp:own:1", "tp:rep"
    m = re.fullmatch(r"vision_encoder\.transformer\.layers\.(\d+)\.(.+)", name)
    if m:
        if re.fullmatch(r"attention\.w[qkvo]\.weight|feed_forward\.w[123]\.weight", m.group(2)):
            return lo
        if re.fullmatch(r"(attention|ffn)_norm\.weight", m.group(2)):
            return rep
    elif name in ("vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight"):
        return rep
    elif name in ("vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight",
                  "pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight"):
        return hi
    raise SystemExit(f"unclassified vision tensor {name}")


def rng_rule(k, bounds):
    """the uneven split of dim k at these W + 1 bounds (weights.h rng: dim 0; rng<k>: dim k ≥ 1)"""
    return ("rng:" if k == 0 else f"rng{k}:") + ",".join(str(b) for b in bounds)


def block_bounds(n):
    """FITQ: n features (a multiple of 128) cut at 128-blocks, rank r from block ⌊r·nb/W⌋ — W + 1 bounds (an even
    split's when nb is a multiple of W; else the last rank holds the extra blocks)"""
    nb = n // TILE
    return [(r * nb // WORLD) * TILE for r in range(WORLD + 1)]


def fitq_tp(name, lin, shapes):
    """tp of one FITQ part (streams [K/16, N/16, W], s_row [N] F32, out_signs [N/32] U32, sign_in [K/32] U32):
    out = streams d1 + s_row d0 + out_signs d0 (sign_in rep); in = streams d0 + sign_in d0 (s_row, out_signs rep).
    A cut at a 128-block keeps every Hadamard block and sign word whole. A feature count that is 128-blocks but not W
    multiples of them splits unevenly (block_bounds; the routed experts of a pruned layer only)"""
    key, part = name.rsplit(".", 1)
    if lin == "rep":
        return "rep"
    Kt, Nt, _ = shapes[key + ".streams"]
    n = 16 * (Nt if lin == "out" else Kt)
    if n % TILE:
        raise SystemExit(f"{key}: {lin} split of {n} is not 128-blocks")
    dim = {"out": {"streams": 1, "s_row": 0, "out_signs": 0}, "in": {"streams": 0, "sign_in": 0}}[lin].get(part)
    if dim is None:
        return "rep"
    if n % (TILE * WORLD) == 0:
        return f"d{dim}"
    if not re.fullmatch(r"(layers|mtp_layers)\.\d+\.experts\.\d+\.w[12]", key):
        raise SystemExit(f"{key}: {lin} split of {n} is not {WORLD} multiples of {TILE} (uneven only for routed experts)")
    unit = {"streams": 16, "s_row": 1, "out_signs": 32, "sign_in": 32}[part]
    return rng_rule(dim, [b // unit for b in block_bounds(n)])


def format_tp(name, lin, shapes):
    """tp of one EXL3 part for the linear's split, with the 128-feature check of every split part"""
    if FORM == "fitq":
        return fitq_tp(name, lin, shapes)
    key, part = name.rsplit(".", 1)
    if lin == "rep" or part == "mul1":
        return "rep"
    n_in, n_out = shapes[key + ".suh"][0], shapes[key + ".svh"][0]
    n = n_out if lin == "out" else n_in
    if n % (TILE * WORLD):
        raise SystemExit(f"{key}: {lin} split of {n} is not {WORLD} multiples of {TILE}")
    if lin == "out":
        return {"trellis": "d1", "svh": "d0", "suh": "rep"}[part]
    return {"trellis": "d0", "suh": "d0", "svh": "rep"}[part]


def load_form(r):
    """the loader's form of one tensor (module doc)"""
    leaf, dt = r["name"].rsplit(".", 1)[-1], r["dtype"]
    if r["lin"] != "-":
        return FORM
    if r["block"] == "mtp_expert":                         # (KEEP: the MXFP4 experts as stored, Nano's forms)
        return {"weight": "e2m1", "weight_scale": "ue8m0"}[leaf]
    if r["block"] == "mtp_bf16":                           # (P3271: a replaced record as stored)
        if dt != "BF16":
            raise SystemExit(f"{r['name']}: dtype {dt} (BF16)")
        return "bf16"
    if r["name"].rsplit(".", 1)[0] in NVKEYS:              # (the drafter sidecar's NVFP4)
        if NV_LEAF.get(leaf, ("",))[0] != dt:
            raise SystemExit(f"{r['name']}: dtype {dt} (NVFP4 {leaf})")
        return NV_LEAF[leaf][1]
    if dt == "F32":
        return "f32"
    if leaf in ("A_log", "dt_bias", "read_logit", "write_logit", "retention_logit"):
        return "f32<bf16"
    if dt != "BF16":
        raise SystemExit(f"{r['name']}: dtype {dt}")
    return "bf16"


LOAD_ISZ = {"bf16": 2, "f32": 4, "f32<bf16": 4, "e2m1": 1, "ue8m0": 1, "e4m3": 1}


# ---- the model: logical shapes, what is encoded, widths ------------------------------------------------------------
def model_shapes(p):
    """every text tensor of the checkpoint (params.json): name → logical [out, in] / shape (routed experts as their
    logical [out, in], stored MXFP4 [out, in/2] + E8M0 [out, in/32] in the checkpoint)"""
    Hd = p["dim"]
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    qk, vv, nh, hh = g["qk_head_dim"], g["v_head_dim"], g["n_qk_heads"], g["num_householder"]
    ei, lat, ne = m["expert_hidden_dim"], m["expert_latent_dim"], m["num_experts"]
    want = {"tok_embeddings.weight": [p["vocab_size"], Hd], "output.weight": [p["vocab_size"], Hd],
            "norm.weight": [Hd], "wide_residual_readout.read_logit": [3]}

    def dsa(a, dd):
        nd, ih, idd = p["n_heads"] * p["head_dim"], dd["n_heads"], dd["head_dim"]
        return {a + "wq.weight": [nd, Hd], a + "wk.weight": [p["head_dim"], Hd], a + "wv.weight": [p["head_dim"], Hd],
                a + "wo.weight": [Hd, nd], a + "indexer.wq_b.weight": [ih * idd, Hd], a + "indexer.wk.weight": [idd, Hd],
                a + "indexer.weights_proj.weight": [ih, Hd], a + "indexer.k_norm.weight": [idd],
                a + "indexer.k_norm.bias": [idd], a + "indexer.q_input_norm.weight": [Hd],
                a + "indexer.q_input_norm.bias": [Hd]}

    def moe(q, shortcut, li=None):
        hid = HIDDEN.get(str(li), [ei] * ne) if li is not None else [ei] * ne
        w = {q + "gate.weight": [ne, Hd], q + "router_biases": [ne], q + "routed_expert_down_proj.weight": [lat, Hd],
             q + "routed_expert_up_proj.weight": [Hd, lat], q + "routed_expert_norm.weight": [lat],
             q + "shared_experts.w1.weight": [ei, Hd], q + "shared_experts.w2.weight": [Hd, ei]}
        if shortcut:
            w[q + "shortcut_moe_pre_norm.weight"] = [Hd]
            w[q + "shortcut_moe_reader.read_logit"] = [3]
        for e in range(ne):
            x = f"{q}experts.{e}."
            w.update({x + "w1.weight": [hid[e], lat], x + "w2.weight": [lat, hid[e]]})
        return w

    mix = None
    for i, ch in enumerate(p["hybrid_layer_pattern"]):
        x = f"layers.{i}."
        if ch in "M*":
            mix = i
            for n in ("attention_connection.reader.read_logit", "attention_connection.writer.write_logit",
                      "attention_connection.writer.discount.retention_logit"):
                want[x + n] = [3]
            want[x + "attention_norm.weight"] = [Hd]
        if ch == "M":
            a = x + "attention."
            want.update({a + "wq.weight": [nh * qk, Hd], a + "wk.weight": [nh * hh * qk, Hd],
                         a + "wv.weight": [nh * hh * vv, Hd], a + "wo_gate.weight": [nh * vv, Hd],
                         a + "wo.weight": [Hd, nh * vv], a + "w_beta.weight": [nh * hh, Hd],
                         a + "w_decay.weight": [nh, Hd], a + "decay.A_log": [nh], a + "decay.dt_bias": [nh],
                         a + "o_norm.weight": [nh * vv], a + "q_conv1d.weight": [nh * qk, g["conv_kernel_size"]],
                         a + "k_conv1d.weight": [nh * hh * qk, g["conv_kernel_size"]],
                         a + "v_conv1d.weight": [nh * hh * vv, g["conv_kernel_size"]]})
        elif ch == "*":
            want.update(dsa(x + "attention.", d))
        elif ch in "-E":
            f = x if ch == "-" else f"layers.{mix}."
            for n in ("ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                      "ffn_connection.writer.discount.retention_logit"):
                want[f + n] = [3]
            want[f + "ffn_norm.weight"] = [Hd]
            if ch == "-":
                want.update({f + "ffn.ffn.w1.weight": [p["hidden_dim"], Hd], f + "ffn.ffn.w2.weight": [Hd, p["hidden_dim"]]})
            else:
                want.update(moe(f, bool(m.get("shortcut_moe_pos1")), mix))
    mt = p.get("mtp") or {}
    if mt.get("n_layers"):
        q = "mtp_layers.0."
        want.update({"mtp_linear.weight": [Hd, 2 * Hd], "mtp_norm.weight": [Hd], "mtp_norm_e.weight": [Hd],
                     "mtp_norm_h.weight": [Hd], q + "attention_norm.weight": [Hd], q + "ffn_norm.weight": [Hd]})
        want.update(dsa(q + "attention.", mt.get("dsa") or d))
        want.update(moe(q, bool(mt.get("shortcut_moe"))))
    return want


ENC_RE = re.compile(r"((?:layers|mtp_layers)\.\d+\.(?:attention\.(?:wq|wk|wv|wo_gate|wo|indexer\.wq_b)|"
                    r"routed_expert_(?:down|up)_proj|shared_experts\.w[12]|ffn\.ffn\.w[12]|experts\.\d+\.w[12])|"
                    r"mtp_linear|output)\.weight")


def encoded(name):
    """a checkpoint tensor's EXL3 key in the pack (the contract: layout.encoded_of(name, mtp=True, trunk=True)) or None"""
    if KEEP and name.startswith(("mtp_layers.", "mtp_linear.")):
        return None                                        # (the MTP layer as stored)
    m = ENC_RE.fullmatch(name)
    return m.group(1) if m else None


def width_of(key):
    """an EXL3 key's width from W (the pack's params.json quantization_config.widths)"""
    m = re.fullmatch(r"layers\.(\d+)\.experts\.(\d+)\.(w1|w2)", key)
    if m:
        x = W["experts"][m.group(1)]["up" if m.group(3) == "w1" else "down"]
        return float(x[int(m.group(2))] if isinstance(x, list) else x)
    if re.fullmatch(r"mtp_layers\.\d+\.experts\.\d+\.w[12]", key):
        return float(W["mtp_experts"])
    if key not in W["trunk"]:
        raise SystemExit(f"{key}: no width in quantization_config.widths.trunk")
    return float(W["trunk"][key])


def parts_of(key):
    """the rows an encoded linear has in this form (a FITQ head: no out_signs — its output is not rotated)"""
    if FORM != "fitq":
        return PARTS
    return tuple(p for p in FITQ_PARTS if p != "out_signs" or FCODE[key][2] > 1)


def exl3_expect(key, logical):
    """{part: (dims, dtype)} of an EXL3 linear of logical [out, in] (FITQ: of its FITQ rows)"""
    out, inn = logical
    if FORM == "fitq":
        code, b_in, b_out, n, k = FCODE[key]
        if [n, k] != [out, inn]:
            raise SystemExit(f"{key}: FITQ record {n} × {k}, the model's {out} × {inn}")
        x = {"streams": ([inn // 16, out // 16, FITQ_CODES[code][0]], "U32"), "s_row": ([out], "F32"),
             "sign_in": ([inn // 32], "U32")}
        if b_out > 1:
            x["out_signs"] = ([out // 32], "U32")
        return x
    K = width_of(key)
    w16 = round(16 * K)
    if abs(w16 - 16 * K) > 1e-9:
        raise SystemExit(f"{key}: width {K} is not an EXL3 rate")
    return {"trellis": ([inn // 16, out // 16, w16], "I16"), "suh": ([inn], "F16"), "svh": ([out], "F16"),
            "mul1": ([], "I32")}


def file_of(name):
    """the pack file finish.py / quant.py write a tensor to (layout.file_of; output_draft with the head in model-top)"""
    m = re.match(r"layers\.(\d+)\.", name)
    if m:
        return f"model-L{int(m.group(1)):02d}.safetensors"
    if name.startswith(("mtp_layers.", "mtp_linear.", "mtp_norm.", "mtp_norm_e.", "mtp_norm_h.")):
        return "model-mtp.safetensors"
    if name.startswith(("tok_embeddings.", "norm.", "output.", "output_draft.", "wide_residual_readout.")):
        return "model-top.safetensors"
    return "model-vision.safetensors"


KINDS = {"gdp": r"layers\.\d+\.attention\.(wq|wk|wv|wo_gate|wo)", "dsa": r"layers\.\d+\.attention\.(wq|wk|wv|wo)",
         "indexer": r"layers\.\d+\.attention\.indexer\.wq_b", "latent": r"layers\.\d+\.routed_expert_(down|up)_proj",
         "shared": r"layers\.\d+\.shared_experts\.w[12]", "dense": r"layers\.\d+\.ffn\.ffn\.w[12]"}


def plan_widths(plan, p, keys):
    """a widths plan (module doc) → W in the pack's quantization_config.widths form, for these EXL3 keys"""
    if "quantization_config" in plan:
        plan = plan["quantization_config"]["widths"]
    if isinstance(plan.get("experts"), dict) and all(k.isdigit() for k in plan["experts"]):
        return plan                                      # the pack's own widths
    pat, ne = p["hybrid_layer_pattern"], p["moe"]["num_experts"]
    ex = plan["experts"]
    up, dn = (ex["up"], ex["down"]) if isinstance(ex, dict) else (ex, ex)
    moe = sorted({int(m.group(1)) for k in keys for m in [re.fullmatch(r"layers\.(\d+)\.experts\.0\.w1", k)] if m})
    tr = plan.get("trunk", 4)
    out = {"experts": {str(li): {"up": [float(up)] * ne, "down": [float(dn)] * ne} for li in moe},
           "trunk": {}, "mtp_experts": "mxfp4" if plan.get("mtp") == "keep" else
           float(plan.get("mtp_experts", plan.get("mtp", 4)))}
    for k in keys:
        if ".experts." in k:
            continue
        if k == HEAD:
            K = plan.get("head", 6)
        elif k == DRAFT_HEAD:
            K = plan.get("draft_head", 4)
        elif k.startswith("mtp_"):
            K = plan.get("mtp", 4)
        elif re.fullmatch(KINDS["indexer"], k):
            K = plan.get("indexer_wq_b", 6)
        else:
            li = int(k.split(".")[1])
            kind = next(kd for kd in ("latent", "shared", "dense") if re.fullmatch(KINDS[kd], k)) \
                if not k.split(".")[2] == "attention" else ("gdp" if pat[li] == "M" else "dsa")
            K = tr[kind] if isinstance(tr, dict) else tr
        out["trunk"][k] = float(K)
    return out


def hidden_of(src):
    """the routed experts' hidden widths from a dict: {layer: [..]} itself, or one holding "expert_hidden" or
    "quantization_config": {"expert_hidden": …} (a params.json, a plan) → {layer: [..]} ({} when none)"""
    if not isinstance(src, dict):
        raise SystemExit(f"expert_hidden: {type(src).__name__}, not a dict")
    if "quantization_config" in src:
        src = src["quantization_config"] or {}
    if "expert_hidden" in src:
        src = src["expert_hidden"]
    elif not all(str(k).isdigit() for k in src):
        return {}
    return {str(k): [int(x) for x in v] for k, v in (src or {}).items()}


def set_hidden(h):
    """HIDDEN ← h, checked: each listed layer an MoE layer of the pattern, num_experts values, multiples of 128 · world
    in 128 · world … expert_hidden_dim"""
    m = P["moe"]
    ne, ei, q = m["num_experts"], m["expert_hidden_dim"], TILE * (1 if FORM == "fitq" else WORLD)
    for li, v in h.items():
        if not (li.isdigit() and int(li) + 1 < len(PATTERN) and PATTERN[int(li)] in "M*" and PATTERN[int(li) + 1] == "E"):
            raise SystemExit(f"expert_hidden: layer {li} is not an MoE layer's index")
        if len(v) != ne:
            raise SystemExit(f"expert_hidden.{li}: {len(v)} values, not {ne}")
        bad = [x for x in v if x % q or x < q or x > ei]
        if bad:
            raise SystemExit(f"expert_hidden.{li}: {bad[:3]} not multiples of {q} in {q} … {ei}")
    HIDDEN.clear()
    HIDDEN.update(h)


# ---- the pack from the original checkpoint's headers and a widths plan (--synth) ------------------------------------
def synth(headers, params, plan, draft_head=True):
    global KEEP
    qp = plan.get("quantization_config", plan) if isinstance(plan, dict) else {}
    KEEP = qp.get("mtp") == "keep"
    h = json.load(open(headers))
    orig = {}
    for f, hd in h.items():
        for k, v in hd.items():
            if k != "__metadata__":
                orig[k] = (v["dtype"], v["shape"], v["data_offsets"])
    rows, keys = [], set()
    for k, (dt, d, off) in orig.items():
        if k.endswith(".weight_scale") and encoded(k[:-len("_scale")]):
            continue                                       # (a routed expert's E8M0 scales: in its EXL3 linear)
        q = encoded(k)
        if q is None:
            rows.append(dict(name=k, file=file_of(k), offset=-1, nbytes=off[1] - off[0], dtype=dt, dims=d))
        else:
            keys.add(q)
    if draft_head:
        keys.add(DRAFT_HEAD)
    W.clear()
    W.update(plan_widths(plan, params, keys))
    if hidden_of(plan):
        set_hidden(hidden_of(plan))
    logical = model_shapes(params)
    logical[DRAFT_HEAD + ".weight"] = logical[HEAD + ".weight"]
    for q in sorted(keys):
        for part, (d, dt) in exl3_expect(q, logical[q + ".weight"]).items():
            n = f"{q}.{part}"
            rows.append(dict(name=n, file=file_of(n), offset=-1, nbytes=ISZ[dt] * math.prod(d), dtype=dt, dims=d))
    for r in rows:
        r["shape"] = "x".join(map(str, r["dims"])) or "-"
    return rows


# ---- the pack on disk -------------------------------------------------------------------------------------------
def header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def pack_rows(pack, index=None, skip=None):
    """the pack's tensors → (rows, note), following the index (module doc; DeepSeek-V4.1's pack_rows). skip(name): a
    header entry that is no tensor of the model (a FITQ pack's alignment pads, U8, not in its index) — left out"""
    index = index or INDEX
    ip = os.path.join(pack, index)
    wm = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
    files = sorted(set(wm.values())) if wm is not None else \
        sorted(os.path.basename(x) for x in glob.glob(os.path.join(pack, "*.safetensors")))
    rows, seen, over = [], {}, defaultdict(int)
    for f in files:
        hdr, base = header(os.path.join(pack, f))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if skip and skip(k):
                if v["dtype"] != "U8" or (wm is not None and k in wm):
                    raise SystemExit(f"{f}: {k} ({v['dtype']}) is not an alignment pad")
                continue
            if wm is not None:
                if k not in wm:
                    raise SystemExit(f"{f}: {k} is not in {index}")
                if wm[k] != f:
                    over[wm[k]] += 1  # the index reads it from another file
                    continue
            elif k in seen:
                raise SystemExit(f"{k} in both {seen[k]} and {f} (no {index} to choose by)")
            seen[k] = f
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"]))
    for r in rows:
        r["shape"] = "x".join(map(str, r["dims"])) or "-"
    if wm is None:
        return rows, "no index: every *.safetensors"
    miss = [k for k in wm if k not in seen]
    if miss:
        raise SystemExit(f"{len(miss)} index entries not in their shard, e.g. {miss[0]} ({wm[miss[0]]})")
    unread = sorted(os.path.basename(x) for x in glob.glob(os.path.join(pack, "*.safetensors"))
                    if os.path.basename(x) not in set(wm.values()))
    note = "index"
    if over:
        note += " · " + ", ".join(f"{n} tensors from {f}" for f, n in sorted(over.items())) + " (their other copies unread)"
    if unread:
        note += f" · {len(unread)} file(s) not in the index unread ({unread[0]}…)"
    return rows, note


# ---- a FITQ 2.0 pack (module doc "FITQ") ---------------------------------------------------------------------------
def fitq_key(name):
    """a FITQ packed record's name → our key: trunk / head "<key>.weight" → <key>; a routed expert's
    "<…>.experts.<e>.gate_up | down" → ".w1 | .w2" (gate_up = w1: the expert has no gate — clamped ReLU²)"""
    if name.endswith(".weight"):
        return name[:-len(".weight")]
    m = re.fullmatch(r"((?:layers|mtp_layers)\.\d+\.experts\.\d+)\.(gate_up|down)", name)
    if not m:
        raise SystemExit(f"FITQ packed record {name}: no key of ours")
    return m.group(1) + (".w1" if m.group(2) == "gate_up" else ".w2")


# config.json key → the checkpoint's params.json value (the model this engine is built for: a FITQ pack carries only
# Hugging Face's config.json; the table reads its own copy of the checkpoint's params.json, tools/ckpt_params.json)
def _cfg_want(p):
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    return {"hidden_size": p["dim"], "hybrid_layer_pattern": p["hybrid_layer_pattern"], "vocab_size": p["vocab_size"],
            "intermediate_size": p["hidden_dim"], "num_attention_heads": p["n_heads"],
            "num_key_value_heads": p["n_kv_heads"], "head_dim": p["head_dim"], "index_n_heads": d["n_heads"],
            "index_head_dim": d["head_dim"], "index_topk": d["topk"], "linear_num_key_heads": g["n_qk_heads"],
            "linear_num_value_heads": g["n_v_heads"], "linear_key_head_dim": g["qk_head_dim"],
            "linear_value_head_dim": g["v_head_dim"], "linear_conv_kernel_dim": g["conv_kernel_size"],
            "linear_num_householder": g["num_householder"], "linear_decay_lower_bound": g["decay"]["lower_bound"],
            "n_routed_experts": m["num_experts"], "num_experts_per_tok": m["num_experts_per_tok"],
            "moe_intermediate_size": m["expert_hidden_dim"], "moe_latent_size": m["expert_latent_dim"],
            "routed_scaling_factor": m["routed_scale"], "router_bias_space": m["router_bias_space"],
            "max_position_embeddings": p["max_position_embeddings"],
            "activation_tanh_clamp_scale": p["squared_relu_tanh_clamp_scale"], "rms_norm_eps": p["norm_eps"]}


def fitq_config(pack):
    """the pack's config.json → the params this table checks against: the checkpoint's params.json (every field
    config.json also states must agree) with expert_hidden from config.json moe_intermediate_size_per_layer (a pruned
    layer: one width for all its experts)"""
    cfg = json.load(open(os.path.join(pack, "config.json")))
    qc = cfg.get("quantization_config") or {}
    if (qc.get("quant_method"), str(qc.get("version")), qc.get("tile_order")) != ("fitq", "2.0", "input_major"):
        raise SystemExit(f"{pack}: config.json quantization_config {qc} (want fitq 2.0, input_major)")
    p = json.load(open(CKPT_PARAMS))
    for k, v in _cfg_want(p).items():
        if cfg.get(k) != v:
            raise SystemExit(f"{pack}: config.json {k} = {cfg.get(k)!r}, this engine's model {v!r}")
    ne = p["moe"]["num_experts"]
    p = dict(p)
    p["quantization_config"] = {"expert_hidden": {str(li): [int(n)] * ne for li, n in
                                                  (cfg.get("moe_intermediate_size_per_layer") or {}).items()}}
    return p


def fitq_rows(pack):
    """the pack's tensors as table rows → (rows, note): an exact record as stored (its name); a packed record as our
    key's FITQ rows <key>.streams / .s_row / .out_signs (rot_out > 1) and .sign_in = its signs record's bits (a record
    several linears share — a mixer's q / k / v (/ gate), a layer's expert gate_up — gives each its own row of the same
    bytes: each takes its own split). Every header tensor read once at least, every record's parts in the index; the
    codes, units, rotations, tile order checked."""
    man = json.load(open(os.path.join(pack, FITQ_MANIFEST)))
    if (man.get("format"), man.get("version"), man.get("tile_order")) != ("FITQ", 2, "input_major"):
        raise SystemExit(f"{pack}: {FITQ_MANIFEST} {man.get('format')} {man.get('version')} {man.get('tile_order')}")
    T = man["tensors"]
    rows, note = pack_rows(pack, FITQ_INDEX, skip=lambda k: k.startswith("__fitq_"))
    by = {r["name"]: r for r in rows}
    out, used, n = [], set(), defaultdict(int)
    dj = drafter_sidecar(pack, T)
    replaced = set(dj["replaces"]) if dj else set()

    def take(src, name):
        if src not in by:
            raise SystemExit(f"{FITQ_MANIFEST}: {src} is not in {FITQ_INDEX}")
        used.add(src)
        r = dict(by[src])
        r["name"] = name
        out.append(r)
        return r

    for name, rec in T.items():
        kind = rec["kind"]
        n[kind] += 1
        if kind == "exact" and name in replaced:          # (the drafter sidecar holds it as NVFP4: not read)
            used.add(name)
            n["replaced"] += 1
            take(name, name[:-len("weight")] + "bf16")    # (P3271 mtp_mx8: the BF16 record as <key>.bf16 beside
            continue                                       #  the NVFP4 rows — read only for the MXFP8 copy)
        if kind == "exact":
            if rec["parts"] != {"data": name}:
                raise SystemExit(f"{name}: exact record parts {rec['parts']}")
            r = take(name, name)
            if (r["dtype"], list(r["dims"])) != (rec["dtype"], list(rec["shape"])):
                raise SystemExit(f"{name}: header {r['dtype']} {r['dims']}, manifest {rec['dtype']} {rec['shape']}")
        elif kind == "packed":
            key = fitq_key(name)
            code, (N, K) = rec["code"], rec["shape"]
            if code not in FITQ_CODES or rec["unit"] != FITQ_CODES[code][1]:
                raise SystemExit(f"{name}: code {code} unit {rec['unit']!r} (this engine: {FITQ_CODES})")
            b_in, b_out = rec["rot_in"], rec["rot_out"]
            if rec.get("tile_order", "input_major") != "input_major" or b_in != TILE or \
                    b_out != (1 if key == HEAD else TILE):
                raise SystemExit(f"{name}: tile order {rec.get('tile_order')}, rotation in {b_in} / out {b_out} (this "
                                 f"engine: input_major, 128 / 128, the head's output 1)")
            want = {"streams", "s_row"} | ({"out_signs"} if b_out > 1 else set())
            if set(rec["parts"]) != want or not rec.get("sign_in"):
                raise SystemExit(f"{name}: parts {sorted(rec['parts'])}, sign_in {rec.get('sign_in')}")
            if key in FCODE:
                raise SystemExit(f"{name}: a second record of {key}")
            FCODE[key] = (code, b_in, b_out, N, K)
            for part, src in rec["parts"].items():
                take(src, f"{key}.{part}")
            sr = T.get(rec["sign_in"]) or {}
            if sr.get("kind") != "signs" or sr.get("n") != K or sr.get("block") != b_in or list(sr["parts"]) != ["bits"]:
                raise SystemExit(f"{name}: sign_in {rec['sign_in']} {sr}")
            take(sr["parts"]["bits"], f"{key}.sign_in")
        elif kind != "signs":
            raise SystemExit(f"{name}: record kind {kind}")
    unread = sorted(set(by) - used)
    if unread:
        raise SystemExit(f"{len(unread)} tensors of the index no record reads, e.g. {unread[:3]}")
    side = ""
    if dj:
        out += dj["rows"]
        side = f" · drafter sidecar {dj['file']}: {n['replaced']} BF16 MTP linears → NVFP4, + {DRAFT_HEAD} NVFP4"
    rj = ablit_sidecar(pack)
    if rj:
        out += rj["rows"]
        side += f" · ablit sidecar {rj['file']}: {len(R1KEYS)} rank-1 corrections"

    share = sum(1 for r in out if r["name"].endswith(".sign_in")) - n["signs"]
    codes = defaultdict(int)
    for v in FCODE.values():
        codes[v[0]] += 1
    return out, (f"{note} · FITQ 2.0: {n['packed']} packed ({', '.join(f'{k} {c}' for c, k in sorted(codes.items()))}), "
                 f"{n['exact']} exact, {n['signs']} signs records ({share} more uses of shared ones)" + side)


def drafter_sidecar(pack, T):
    """(module doc "Drafter sidecar") drafter.json of a FITQ folder → {file, replaces, rows} (rows: the sidecar's
    tensors, its own file), NVKEYS set; None without drafter.json. Checked: every replaced key an exact BF16 record of
    the manifest, the sidecar's keys exactly <key>.weight / _scale / _scale_2 of the replaced keys and output_draft,
    its header's size drafter.json's bytes"""
    p = os.path.join(pack, DRAFTER_JSON)
    if not os.path.exists(p):
        return None
    dj = json.load(open(p))
    if dj.get("format") != "nvfp4":
        raise SystemExit(f"{p}: format {dj.get('format')} (nvfp4)")
    for k in dj["replaces"]:
        rec = T.get(k) or {}
        if rec.get("kind") != "exact" or rec.get("dtype") != "BF16" or not k.endswith(".weight") or \
                not k.startswith(("mtp_linear.", "mtp_layers.")):
            raise SystemExit(f"{DRAFTER_JSON}: {k} is not an exact BF16 MTP record of the manifest ({rec.get('kind')})")
    if dj["adds"] != [DRAFT_HEAD + ".weight"]:
        raise SystemExit(f"{DRAFTER_JSON}: adds {dj['adds']} ({DRAFT_HEAD}.weight)")
    keys = [k[:-len(".weight")] for k in dj["replaces"] + dj["adds"]]
    want = {f"{k}.{leaf}" for k in keys for leaf in NV_LEAF}
    hdr, base = header(os.path.join(pack, dj["file"]))
    got = {k for k in hdr if k != "__metadata__"}
    if got != want:
        raise SystemExit(f"{dj['file']}: keys {sorted(got ^ want)[:4]} differ from {DRAFTER_JSON}'s")
    end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
    if base + end != dj["bytes"]:
        raise SystemExit(f"{dj['file']}: {base + end} B by its header, {DRAFTER_JSON} {dj['bytes']}")
    NVKEYS.update(keys)
    rows = []
    for k in sorted(got):
        v = hdr[k]
        a, b = v["data_offsets"]
        rows.append(dict(name=k, file=dj["file"], offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                         shape="x".join(map(str, v["shape"])) or "-"))
    return {"file": dj["file"], "replaces": dj["replaces"], "rows": rows}


def ablit_sidecar(pack):
    """(module doc "Ablit sidecar") ablit.json of a FITQ folder → {file, rows}, R1KEYS set; None without ablit.json.
    Checked: every key one of the engine's four sites and a FITQ linear of the pack (FCODE), the sidecar's keys exactly
    <key>.r1_q / .r1_z / .r1_c of them, F32 [N] / [K] / [1] by the record's shape, its size and sha256 ablit.json's"""
    import hashlib
    p = os.path.join(pack, ABLIT_JSON)
    if not os.path.exists(p):
        return None
    rj = json.load(open(p))
    if rj.get("format") != "rank1":
        raise SystemExit(f"{p}: format {rj.get('format')} (rank1)")
    keys = rj["keys"]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{ABLIT_JSON}: a key twice")
    for k in keys:
        if not re.fullmatch(R1_RE, k) or k not in FCODE:
            raise SystemExit(f"{ABLIT_JSON}: {k} is not GDP / DSA wo, latent up or shared w2 of a FITQ record")
    f = os.path.join(pack, rj["file"])
    hdr, base = header(f)
    got = {k for k in hdr if k != "__metadata__"}
    want = {f"{k}.{leaf}" for k in keys for leaf in R1_LEAF}
    if got != want:
        raise SystemExit(f"{rj['file']}: keys {sorted(got ^ want)[:4]} differ from {ABLIT_JSON}'s")
    end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
    if base + end != rj["bytes"] or os.path.getsize(f) != rj["bytes"]:
        raise SystemExit(f"{rj['file']}: {os.path.getsize(f)} B, {ABLIT_JSON} {rj['bytes']}")
    with open(f, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != rj["sha256"]:
            raise SystemExit(f"{rj['file']}: sha256 differs from {ABLIT_JSON}'s")
    rows = []
    for k in keys:
        _, _, _, N, K = FCODE[k]
        for leaf, n in (("r1_q", N), ("r1_z", K), ("r1_c", 1)):
            v = hdr[f"{k}.{leaf}"]
            if v["dtype"] != "F32" or v["shape"] != [n]:
                raise SystemExit(f"{k}.{leaf}: {v['dtype']} {v['shape']}, want F32 [{n}]")
            a, b = v["data_offsets"]
            rows.append(dict(name=f"{k}.{leaf}", file=rj["file"], offset=base + a, nbytes=b - a, dtype="F32", dims=[n],
                             shape=str(n)))
    R1KEYS.update(keys)
    return {"file": rj["file"], "rows": rows}


def table_fitq(pack, world=2):
    """→ (rows placed and checked, per-rank bytes by block, note) of a FITQ 2.0 pack folder"""
    global KEEP
    setup(fitq_config(pack), world, "fitq")
    rows, note = fitq_rows(pack)
    KEEP = any(r["name"] == "mtp_linear.weight" for r in rows)  # (the MTP layer as the checkpoint stores it)
    place(rows)
    return rows, check(rows), note


# ---- rules, checks ------------------------------------------------------------------------------------------------
def place(rows):
    shapes = {r["name"]: r["dims"] for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = r["name"].rsplit(".", 1)[-1] in (FITQ_PARTS if FORM == "fitq" else PARTS)
        if rule.startswith("tp:"):
            if is_part:
                raise SystemExit(f"{r['name']}: an EXL3 part with a plain rule")
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor (as stored where the pack must hold "
                             f"EXL3?)")
        r["load"] = load_form(r)


def local_bytes(r, rk):
    tp, d = r["tp"], r["dims"]
    if tp == "rep":
        return r["nbytes"]
    if re.fullmatch(r"own:\d+", tp):
        if int(tp[4:]) >= WORLD:
            raise SystemExit(f"{r['name']}: {tp} past world {WORLD}")
        return r["nbytes"] if int(tp[4:]) == rk else 0
    m = re.fullmatch(r"d(\d)", tp)
    if m:
        k = int(m.group(1))
        if k >= len(d) or d[k] % WORLD:
            raise SystemExit(f"{r['name']}: {tp} of {d}")
        return r["nbytes"] // WORLD
    if rng_of(r):
        k, b = rng_of(r)
        return r["nbytes"] // d[k] * (b[rk + 1] - b[rk])
    raise SystemExit(f"{r['name']}: rule {tp}")


def rng_of(r):
    """(dim, W + 1 bounds) of an rng / rng<k> rule, checked against the tensor's dim; None for another rule"""
    m = re.fullmatch(r"rng(\d?):([\d,]+)", r["tp"])
    if not m:
        return None
    k, b = int(m.group(1) or 0), [int(x) for x in m.group(2).split(",")]
    if k >= len(r["dims"]) or len(b) != WORLD + 1 or b[0] != 0 or b[-1] != r["dims"][k] or b != sorted(b):
        raise SystemExit(f"{r['name']}: {r['tp']} of {r['dims']}")
    return k, b


def local_shape(r, rk):
    """this rank's shape of a tensor (d<k>: dim k's 1/W; own: [] off its rank)"""
    tp, d = r["tp"], list(r["dims"])
    if tp.startswith("own:"):
        return d if int(tp[4:]) == rk else []
    m = re.fullmatch(r"d(\d)", tp)
    if m:
        d[int(m.group(1))] //= WORLD
    elif rng_of(r):
        k, b = rng_of(r)
        d[k] = b[rk + 1] - b[rk]
    return d


def check(rows):
    """gate 1: every tensor one rule; shape and dtype the model's (params.json, the pack's widths; natives as the
    checkpoint stores them); the parts of a linear agree; every tensor of the model there (an encoded one as its four
    parts); every MoE layer's experts complete. → per-rank bytes by block (stored)"""
    logical = model_shapes(P)
    logical[DRAFT_HEAD + ".weight"] = logical[HEAD + ".weight"]
    enc = {encoded(k) for k in logical} - {None}
    G = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    names = set()
    experts = defaultdict(set)
    for r in rows:
        n = r["name"]
        names.add(n)
        key, _, part = n.rpartition(".")
        if r["lin"] != "-":
            if key not in enc and key != DRAFT_HEAD:
                raise SystemExit(f"{n}: an EXL3 part of {key}, which is not an encoded linear of this model")
            d, dt = exl3_expect(key, logical[key + ".weight"])[part]
            lin[key].add(r["lin"])
            m = re.fullmatch(r"(layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(trellis|streams)", n)
            if m:
                experts[(m.group(1), m.group(2), m.group(4))].add(int(m.group(3)))
        elif r["block"] == "vision":                       # (the tower as stored: its names checked by vision_rule)
            d, dt = r["dims"], "BF16"
        elif r["block"] == "ablit":                       # (ablit sidecar: q [out], z [in], c [1] — fp32)
            o, i_ = logical[key + ".weight"]
            d, dt = {"r1_q": [o], "r1_z": [i_], "r1_c": [1]}[part], "F32"
        elif r["block"] == "mtp_bf16":                     # (P3271: the replaced BF16 record as stored)
            d, dt = logical[key + ".weight"], "BF16"
        elif key in NVKEYS:                                # (drafter sidecar: NVFP4 codes [o, i/2], e4m3 [o, i/16], g [])
            o, i_ = logical[key + ".weight"]
            dt = NV_LEAF[part][0]
            d = {"weight": [o, i_ // 2], "weight_scale": [o, i_ // 16], "weight_scale_2": []}[part]
        elif r["block"] == "mtp_expert":                   # (KEEP: MXFP4 — e2m1 pairs [out, in/2], e8m0 [out, in/32])
            key, leaf = n.rsplit(".", 1)
            o, i_ = logical[key + ".weight"]
            d, dt = [o, i_ // (2 if leaf == "weight" else 32)], "U8"
            if leaf == "weight":
                m = re.fullmatch(r"mtp_layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.weight", n)
                experts[("mtp_layers", m.group(1), m.group(3))].add(int(m.group(2)))
        else:
            if n not in logical or encoded(n):
                raise SystemExit(f"{n}: not a tensor of this model as stored" +
                                 (" (the pack must hold it as EXL3)" if encoded(n) else ""))
            d, dt = logical[n], ("F32" if n.endswith("router_biases") else "BF16")
        if r["dtype"] != dt or list(r["dims"]) != list(d):
            raise SystemExit(f"{n}: {r['dtype']} {r['dims']}, expected {dt} {d}")
        if r["nbytes"] != ISZ[r["dtype"]] * math.prod(r["dims"]):
            raise SystemExit(f"{n}: nbytes ≠ shape × dtype")
        for rk in range(WORLD):
            if r["block"] != "mtp_bf16":                   # (P3271's source rows: on the device only as MXFP8)
                G[r["block"]][rk] += local_bytes(r, rk)
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    miss = []
    for k in logical:
        q = encoded(k)
        if k == DRAFT_HEAD + ".weight":
            q = DRAFT_HEAD
            if not any(f"{q}.{p_}" in names for p_ in PARTS + FITQ_PARTS) or q in NVKEYS:
                continue                                   # (optional: the drafter then has no head of its own;
                                                           #  NVFP4: the sidecar's key set checked in fitq_rows)
        if q is None:
            if k not in names:
                miss.append(k)
            if KEEP and re.fullmatch(r"mtp_layers\.\d+\.experts\.\d+\.w[12]\.weight", k) and k + "_scale" not in names:
                miss.append(k + "_scale")
        else:
            if FORM == "fitq" and q not in FCODE:
                miss.append(f"{q} (no FITQ record)")
                continue
            miss += [f"{q}.{p_}" for p_ in parts_of(q) if f"{q}.{p_}" not in names]
    extra = [n for n in names if n.rpartition(".")[0] in FCODE and n.rpartition(".")[2] not in parts_of(n.rpartition(".")[0])
             and not (n.rpartition(".")[0] in R1KEYS and n.rpartition(".")[2] in R1_LEAF)]   # (the ablit sidecar's rows)
    if extra:
        raise SystemExit(f"{extra[0]}: not a row of its FITQ linear")
    if miss:
        raise SystemExit(f"{len(miss)} tensors of the model missing, e.g. {miss[:3]}")
    ne = P["moe"]["num_experts"]
    for (kind, li, w), es in experts.items():
        if es != set(range(ne)):
            raise SystemExit(f"{kind}.{li}: {w} of {len(es)} experts, not {ne}")
    nv = sum(1 for n in names if re.fullmatch(r"vision_encoder\.transformer\.layers\.\d+\.attention\.wq\.weight", n))
    if nv != P["vision_encoder"]["num_hidden_layers"]:
        raise SystemExit(f"vision: {nv} layers")
    return G


# ---- the memory plan (--mem) --------------------------------------------------------------------------------------
# weight groups (the plan's columns): block names → group; the trunk blocks split by EXL3 / as stored
GROUPS = ("experts", "trunk EXL3", "head 6", "draft head 4", "embed", "MTP", "vision", "natives")


def group_of(r):
    b = r["block"]
    if b == "expert":
        return "experts"
    if b in ("mtp", "mtp_expert"):
        return "MTP"
    if b in ("lm_head", "draft_head", "embed", "vision"):
        return {"lm_head": "head 6", "draft_head": "draft head 4", "embed": "embed", "vision": "vision"}[b]
    return "trunk EXL3" if r["lin"] != "-" else "natives"


def group_bytes(rows):
    G = defaultdict(lambda: [0] * WORLD)
    for r in rows:
        for rk in range(WORLD):
            G[group_of(r)][rk] += local_bytes(r, rk)
    return G


# Per rank beside the weights (estimates from Nano's measured engine unless noted; server/model.py of this folder
# takes its own figures once measured):
USABLE_GIB = 117.0      # A·B idle MemAvailable (the sim's assumption, its bytesmem.py NODE_AVAIL_GIB; C·D 1.56 less)
NANO_ENGINE = 34.1      # Nano server/model.py ENGINE_GIB: rank 0 at a 4096-row chunk, weights included (measured S3)
NANO_WEIGHTS = 30.65    # Nano rank 0 weights as loaded (results/runs/2026-12-18-m5n-build/s1-table.log)
NANO_CHUNK = 1.1        # Nano CHUNK_GIB per 4096 rows above 4096
H_RATIO = 5632 / 3072   # Flash / Nano hidden: the row buffers' scale (upper bound: every non-weight part scaled)
GRAPHS_GIB = 0.32 * 52 / 40 + 0.04   # Nano's step graphs 20 → 128 0.32 GiB (s4.md) + draft graphs 0.04 (mem.md), × blocks
RANK0_GIB, DIP_GIB = 1.0, 0.5        # Nano RANK0_GIB (measured), common DIP_GIB
FLOOR_ADMIT, FLOOR_HARD = 3.0, 2.0   # server.memory_floor_gib / memory_hard_floor_gib


def kv_token_bytes(p):
    """a token's cache bytes on one rank: (12 DSA layers + the MTP layer) × (528 B FP8 KV row + 132 B indexer key),
    half the positions a rank (the position split; MTP KV FP8 as Nano)"""
    nd = p["hybrid_layer_pattern"].count("*") + (p.get("mtp") or {}).get("n_layers", 0)
    return nd * (528 + 132) / WORLD


def slot_bytes(p):
    """a slot's GDP state on one rank (made at start): per GDP layer the state fp32 [heads/W, 64, 128] + the conv history
    3 taps × the rank's q / k / v channels bf16, and 16 verify records of (heads·4 + heads·64·3·4 + heads·128·3·4 +
    channels·2) B — Nano's kernels/gdp gdp_state_bytes / gdp_rec_bytes at Flash's sizes"""
    g = p["gdp"]
    hr = g["n_qk_heads"] // WORLD
    ch = (g["n_qk_heads"] * g["qk_head_dim"] * (1 + g["num_householder"]) +
          g["n_v_heads"] * g["v_head_dim"] * g["num_householder"]) // WORLD
    state = hr * g["v_head_dim"] * g["qk_head_dim"] * 4 + (g["conv_kernel_size"] - 1) * ch * 2
    rec = hr * 4 + hr * g["v_head_dim"] * 3 * 4 + hr * g["qk_head_dim"] * 3 * 4 + ch * 2
    return p["hybrid_layer_pattern"].count("M") * (state + 16 * rec)


def mem(headers, params, rows_spec, ctx, slots, chunk, hidden=None):
    GiB = 2 ** 30
    eng_lo = NANO_ENGINE - NANO_WEIGHTS + max(0, chunk - 4096) * NANO_CHUNK / 4096
    eng_hi = eng_lo * H_RATIO
    tok, slot = kv_token_bytes(params), slot_bytes(params)
    kv = ctx * tok / GiB
    print(f"[mem] TP{WORLD} · KV {tok:.0f} B a token a rank → {ctx:,} tokens {kv:.2f} GiB · GDP state {slot / 2**20:.1f} MiB a "
          f"slot a rank · engine (non-weight, chunk {chunk}) {eng_lo:.2f}–{eng_hi:.2f} GiB (Nano measured / × hidden "
          f"ratio; the plan uses the high end) · graphs {GRAPHS_GIB:.2f} · rank 0 server {RANK0_GIB} · dip {DIP_GIB} · "
          f"usable {USABLE_GIB} GiB · floors {FLOOR_ADMIT} / {FLOOR_HARD}")
    hdr = (f"{'experts':>7} {'trunk':>5} | " + " ".join(f"{g:>12}" for g in GROUPS) +
           f" | {'weights':>8} {'+engine':>8} {'+slots':>7} {'+KV':>6} {'+rest':>6} | {'left':>6} {'2M fits':>7} "
           f"{'max slots':>9} {'max KV tok':>10}")
    print(hdr)
    out = []
    for spec in rows_spec.split(","):
        eb, tb = (float(x) for x in spec.split(":"))
        lo = max(k for k in GRID if k <= eb)
        hi = min(k for k in GRID if k >= eb)
        fr = 0.0 if hi == lo else (eb - lo) / (hi - lo)
        Gs = []
        for K in (lo, hi):
            rs = synth(headers, params, {"experts": K, "trunk": tb, "expert_hidden": hidden or HIDDEN}, draft_head=True)
            place(rs)
            Gs.append(group_bytes(rs))
        G = {g: [(1 - fr) * Gs[0][g][rk] + fr * Gs[1][g][rk] for rk in range(WORLD)] for g in GROUPS}
        r = {}
        for rk in range(WORLD):
            w = sum(G[g][rk] for g in GROUPS) / GiB
            rest = GRAPHS_GIB + (RANK0_GIB if rk == 0 else 0.0) + DIP_GIB
            left = USABLE_GIB - w - eng_hi - slots * slot / GiB - kv - rest
            ms = int((USABLE_GIB - w - eng_hi - kv - rest - FLOOR_ADMIT) // (slot / GiB))
            mk = int((USABLE_GIB - w - eng_hi - slots * slot / GiB - rest - FLOOR_ADMIT) * GiB // tok)
            r[rk] = dict(w=w, left=left, fits=left >= FLOOR_ADMIT, ms=ms, mk=mk)
        rk = 0 if r[0]["left"] <= r[WORLD - 1]["left"] else WORLD - 1     # the binding rank (the pool is equal on all)
        x = r[rk]
        print(f"{eb:>7.2f} {tb:>5.1f} | " + " ".join(f"{G[g][rk] / GiB:>12.2f}" for g in GROUPS) +
              f" | {x['w']:>8.2f} {x['w'] + eng_hi:>8.2f} {x['w'] + eng_hi + slots * slot / GiB:>7.2f} "
              f"{x['w'] + eng_hi + slots * slot / GiB + kv:>6.2f} "
              f"{x['w'] + eng_hi + slots * slot / GiB + kv + GRAPHS_GIB + RANK0_GIB * (rk == 0) + DIP_GIB:>6.2f} | "
              f"{x['left']:>6.2f} {('yes' if x['fits'] else 'no'):>7} {x['ms']:>9} {x['mk']:>10,}"
              + ("" if rk == 0 else f"  (rank {rk})"))
        out.append((eb, tb, G, r))
    print(f"[mem] the binding rank shown (rank 0: its server; the tower split by layers); {slots} slots; 'left' = usable − all, must stay ≥ the admission "
          f"floor {FLOOR_ADMIT} (the post-load check needs ≥ {FLOOR_HARD} after graphs / rank 0 / dip, already taken)")
    return out


# ---- library entries (main; tools/test_pack_cpu.py) ----------------------------------------------------------------
def setup(params, world=2, form="exl3"):
    global WORLD, PATTERN, MTP_LAYER, KEEP, FORM
    WORLD = world
    KEEP = False
    FORM = form
    FCODE.clear()
    NVKEYS.clear()
    R1KEYS.clear()
    P.clear()
    P.update(params)
    PATTERN = P["hybrid_layer_pattern"]
    MTP_LAYER = len(PATTERN)
    if P["gdp"]["n_qk_heads"] % WORLD or P["moe"]["expert_hidden_dim"] % (TILE * WORLD) or \
            P["vocab_size"] % (TILE * WORLD):
        raise SystemExit(f"world {WORLD}: heads / expert hidden / vocabulary do not split")
    set_hidden(hidden_of(P))


def table_pack(pack, params=None, world=2):
    """→ (rows placed and checked, per-rank bytes by block, note) of a pack folder (params: its params.json unless given)"""
    setup(params or json.load(open(os.path.join(pack, "params.json"))), world)
    qc = P.get("quantization_config") or {}
    if "widths" not in qc:
        raise SystemExit(f"{pack}: no quantization_config.widths in params.json (not an EXL3 pack)")
    W.clear()
    W.update(qc["widths"])
    global KEEP
    KEEP = qc.get("mtp") == "keep"
    rows, note = pack_rows(pack)
    place(rows)
    return rows, check(rows), note


def table_synth(headers, params, plan, world=2, draft_head=True):
    setup(params, world)
    rows = synth(headers, P, plan, draft_head)
    place(rows)
    return rows, check(rows)


# ---- main -------------------------------------------------------------------------------------------------------
def write(rows, out):
    rows.sort(key=lambda r: (r["file"], r["offset"], r["name"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")


def summary(G):
    tot = [sum(v[k] for v in G.values()) for k in range(WORLD)]
    return (f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB: " +
            " · ".join(f"{k} " + ("/".join(f"{x / 2**30:.3f}" for x in v) if len(set(v)) > 1 else f"{v[0] / 2**30:.3f}")
                       for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if any(v)))


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    def opt(k, default=None):
        if k not in args:
            return default
        i = args.index(k)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    world = int(opt("--world", 2))
    rows_spec = opt("--rows", "3.0:4,3.3:4,3.6:4,3.0:5,3.3:5,3.6:5")
    ctx = int(opt("--ctx", 2097152))
    slots = int(opt("--slots", 16))
    chunk = int(opt("--chunk", 8192))
    hidden_p = opt("--hidden")
    mode = next((m for m in ("--synth", "--mem") if m in args), None)
    if mode:
        args.remove(mode)
    if mode == "--synth":
        headers, params_p, plan_p, out = args
    elif mode == "--mem":
        headers, params_p = args
    else:
        pack, out = args
        params_p = None
    if mode == "--mem":
        setup(json.load(open(params_p)), world)
        if hidden_p:
            set_hidden(hidden_of(json.load(open(hidden_p))))
            n = sum(sum(v) for v in HIDDEN.values())
            print(f"[mem] expert hidden from {os.path.basename(hidden_p)}: {len(HIDDEN)} layers listed, their mean N_e "
                  f"{n / max(1, sum(len(v) for v in HIDDEN.values())):.0f}")
        mem(headers, P, rows_spec, ctx, slots, chunk)
        return 0
    if mode == "--synth":
        rows, G = table_synth(headers, json.load(open(params_p)), json.load(open(plan_p)), world)
        what = f"synthetic pack ({os.path.basename(plan_p)}; offsets -1)"
    elif os.path.exists(os.path.join(pack, FITQ_MANIFEST)):
        rows, G, note = table_fitq(pack, world=world)
        what = f"FITQ pack ({note})"
    else:
        rows, G, note = table_pack(pack, world=world)
        what = f"pack ({note})"
    write(rows, out)
    print(f"[table] TP{WORLD} {what} · {len(rows)} tensors → {out}")
    print(f"[table] per rank {summary(G)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

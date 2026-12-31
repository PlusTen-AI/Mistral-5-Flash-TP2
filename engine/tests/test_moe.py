#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h: the routing, the EXL3 latent experts, the latent RMSNorm) on synthetic layers of the
pack's shapes, one GPU, no checkpoint: 512 experts × (w1 [1536 → N_e], w2 [N_e → 1536]), random trellis words at a
width a matrix, random fp16 suh / svh (svh1 large: the act's clamp runs), random router logits / bias.
  layer B (the checks 1–3, --time): a "4·5" layer as the sim's expert budgets make them — experts 5 … 511 at K 4 or 5 at
    random, experts 0 … 4 one of each width K 2.5 / 3 / 3.5 / 4 / 5 on w1 and on w2 — with each expert's own hidden N_e
    (multiples of 256: experts 0 … 7 at 256 / 512 / 768 / 7168 / 1280 / 6912 / 3584 / 2304 — one 128-block a rank, odd
    and even numbers of them, the widest; the rest from --hidden or drawn from 256 … 7168), whole, both TP2 ranks' slices
    cut as the tensor table cuts them (w1 trellis d1 + svh d0, w2 trellis d0 + suh d0; suh1 / svh2 whole) and packed on
    this GPU (the all-reduce as an fp32 add)
  layer A (the check 0): K 2.5 / 3 / 3.5 / 4 / 5 mixed at random, every expert 7168, rank 0's slices
Each check decides one thing; exit 1 on any failure:
  0. old path: layer A through this build == through kernels/moe as it was at db6f78f (one hidden width, 7168; staged by
     --prep-old: its kernels/moe, fmt_exl3.cuh, moe_common, core headers, built as a second extension in namespace
     m5f_old) — experts fp32 and bf16 out at dec M 128 and prompt chunk 8192, bitwise
  4. route: ids == the fork's routing in torch (m5f.py Model.route: keys l + bias in logit space, NaN → +inf, the packed
     key's order, ties → the lower id; tie and NaN rows included) — exact; w bitwise == a plain reference kernel (same
     σ / div.full / 16-slot tree arithmetic, tests/bind/moe_k.cu); w vs torch's accurate σ ≤ 4e-6 relative
  1. experts (layer B): a. W' as the kernels decode it (every width K 2.5 … 5, w1 and w2, both ranks) == an independent
     torch decode of the stored slice (the exllamav3 mul1 ring, ported below from HY4 tools/ref/exl3_ref.py) — bitwise
     b. (dec M 128) the up operand of every member == fp16(H128(z · suh1) · 2^-3.5) in torch — bitwise; the plan: every
     pair once, experts ascending, pairs ascending inside, items of ≤ 16 (prompt chunk 8192: ≤ 64)
     c. ranks 0 + 1 (prompt chunk 8192: rows 0 … 3 and a row of each of experts 0 … 4, so every width) vs an fp64
     reference of the whole unsplit expert from the stored words (rotated basis: xh, g = H(xh W1')·2^-3.5·svh1,
     h = ReLU(16 tanh(g/16))², xd = fp16(H(h·suh2)·2^-3.5), d = H(xd W2')·2^-3.5·svh2, Σ w·d): rel L2 a row ≤ 1e-3 (the
     TP split rule, the layouts, the act, the weight after w2)
     d. the combine: out fp32 == the fma chain over the slots of w · y (the kernels' own y, fp64-emulated fma) — bitwise
  2. dec vs prompt kind: dec M 128 == rows 0 … 127 of the prompt chunk 8192 (fp32) — bitwise; bf16 out == bf16(fp32 out)
  3. rows alone / other batches (poisoned scratch before each): dec row 5, dec rows 3000 … 3003, prompt kind row 8191
     alone, prompt kind rows 7000 … 7299 (one member range vs 8192's ten) == the same rows of 8192 — bitwise
  5. latent RMSNorm1536: vs torch's vLLM form bf16(bf16(x·s)·w) ≥ 99 % equal, the rest within |w|·ulp(bf16(x·s)) +
     ulp(out) — the first rounding's 1 ulp (our Σx² order) carried by w, then the second (the one-rounding form's
     agreement printed beside it)
  --time (information, no pass/fail): experts µs (CUDA graph replay, L2 flushed before each; rank 0) at dec M 4 / 16
  (c1 / c4 verify rows: 1 + 3 drafts) and prompt chunk 8192 — layer B's widths K at 7168 through the old path and this
  build, and layer B itself (its N_e) — vs the byte floor of the distinct experts' bytes (237 GB/s) and the prompt
  chunk's FLOP floor (103 TFLOPS)
  --stages <json> (information): layers of the pack ({layer: {hidden, up, down, count}}: N_e, K of w1 / w2, routed counts
  an expert), rank 0, routing drawn from the counts (Plackett–Luce through the kernels' route) — prompt chunk 8192 µs by
  stage (moe_test_stages: plan | + rot | + up | + down | + combine; the grids over empty ranges) and the plan's item fill;
  with --win instead: P2985 moe_pf_win off vs on — out fp32 / bf16 bitwise (a check) and µs of each
  with --ab <arms> instead (a comma list; an arm p+q switches p and q together): each arm off vs on, the other patches at
  their defaults — out fp32 / bf16 bitwise at prompt chunks of 300 (one member range) and 8192 rows, µs at 8192 with
  each arm's stage split
  Mac, in the dev export (tools/export.sh mistral-5-flash <out> --dev): python3 engine/tests/test_moe.py --prep-old
      (git show of db6f78f from the plus tree the export comes from — --plus <tree> if it is not the export's git tree)
  tools/agent.sh <name> python3 engine/tests/test_moe.py --build      (compile both extensions, no GPU lock)
  tools/agent.sh <name> --gpu python3 engine/tests/test_moe.py [--time] [--hidden <json>]  (--no-old: without the
      check 0; --hidden: a JSON list of 512 N_e — or {"<layer>": [512]}, its first layer — for layer B's experts 8 …)"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))  # the export's root (engine/, scratch/ …)
STAGE = os.path.join(TREE, "scratch", "moe_old")

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--build", action="store_true", help="build the extensions only (no GPU work)")
ap.add_argument("--seed", type=int, default=1219)
ap.add_argument("--time", action="store_true", help="also experts µs vs the floors (information)")
ap.add_argument("--prep-old", action="store_true", help="Mac: stage kernels/moe at --old-rev into scratch/moe_old")
ap.add_argument("--old-rev", default="db6f78f", help="--prep-old: the plus commit of the old path")
ap.add_argument("--hidden", default="", help="layer B's N_e: a JSON list of 512 (experts 0 … 7 stay the edge widths)")
ap.add_argument("--plus", default="", help="--prep-old: the plus tree (default: the git tree this export is under)")
ap.add_argument("--no-old", action="store_true", help="skip the check 0 (no staged old path needed)")
ap.add_argument("--stages", default="", help="a JSON {layer: {hidden, up, down, count}} (the pack's N_e and widths, "
                "routed counts a expert): prompt chunk µs by stage and the plan's item fill (information)")
ap.add_argument("--win", action="store_true", help="with --stages: P2985 moe_pf_win off vs on instead of the stage "
                "table — prompt chunk 8192 out (fp32 and bf16) bitwise, µs of each")
ap.add_argument("--ab", default="", help="with --stages: as --win for these patches (a comma list of arms; an arm "
                "p+q switches p and q together; off vs on, the others at their defaults) — out bitwise at prompt chunks "
                "of 300 (one member range) and 8192 rows, µs at 8192 with each arm's stage split")
a = ap.parse_args()
if a.ab:
    a.win = True
ABPS = a.ab.split(",") if a.ab else ["moe_pf_win"]


def patch_arm(X, arm, on):  # an --ab arm: one patch or several joined by +
    for nm_ in arm.split("+"):
        X.patch(nm_, on)

# ---- Mac: kernels/moe at the old revision, staged (test_exl3d.py --prep's form) ----------------------------------------
WRAP = """// moe_old_wrap.cu (test_moe.py --prep-old) — kernels/moe as it was at {rev}, beside this build: moe_old::* in
// namespace m5f_old (its staged includes are relative: nothing of the current tree but system / CUDA headers)
#undef PLUS_NS
#define PLUS_NS m5f_old
#include "kernels/moe/moe.cu"

namespace moe_old {{
namespace o = m5f_old;
const char* rev() {{ return "{rev}"; }}
void* experts_new(const int* k1, const int* k2) {{ return o::moe_alloc(k1, k2); }}
void experts_free(void* E) {{ o::moe_free(static_cast<o::MoeExperts*>(E)); }}
void expert_put(void* E, int e, const int16_t* t1, const int16_t* t2, cudaStream_t s) {{
  o::moe_pack_expert(static_cast<o::MoeExperts*>(E), e, t1, t2, s);
}}
void vectors(void* E, const void* suh1, const void* svh1, const void* suh2, const void* svh2) {{
  o::moe_set_vectors(static_cast<o::MoeExperts*>(E), static_cast<const half*>(suh1), static_cast<const half*>(svh1),
                     static_cast<const half*>(suh2), static_cast<const half*>(svh2));
}}
void* scratch_new(int rows) {{ return o::moe_scratch(rows); }}
void scratch_free(void* S) {{ o::moe_scratch_free(static_cast<o::MoeScratch*>(S)); }}
void experts(void* E, void* S, const void* z, const int* ids, const float* w, int M, bool dec, bool f32, void* out,
             cudaStream_t s) {{
  const auto* e_ = static_cast<const o::MoeExperts*>(E);
  auto* s_ = static_cast<o::MoeScratch*>(S);
  const auto* z_ = static_cast<const o::bf16*>(z);
  if (f32)
    o::moe_experts_f32(e_, s_, z_, o::kMoeLatent, ids, w, M, dec, static_cast<float*>(out), o::kMoeLatent, s);
  else
    o::moe_experts(e_, s_, z_, o::kMoeLatent, ids, w, M, dec, static_cast<o::bf16*>(out), o::kMoeLatent, s);
}}
}}  // namespace moe_old
"""
OLD_FILES = {  # staged path (as under engine/src) → the path in the plus tree
    "kernels/moe/moe.cu": "models/mistral-5-flash/engine/src/kernels/moe/moe.cu",
    "kernels/moe/moe.h": "models/mistral-5-flash/engine/src/kernels/moe/moe.h",
    "model/consts.h": "models/mistral-5-flash/engine/src/model/consts.h",
    "core/common.h": "common/engine/src/core/common.h",
    "core/log.h": "common/engine/src/core/log.h",
    "kernels/expert/fmt_exl3.cuh": "common/engine/src/kernels/expert/fmt_exl3.cuh",
    "kernels/moe_common/plan.cuh": "common/engine/src/kernels/moe_common/plan.cuh",
    "kernels/moe_common/route.cuh": "common/engine/src/kernels/moe_common/route.cuh",
    "kernels/moe_common/sync.cuh": "common/engine/src/kernels/moe_common/sync.cuh",
}


def prep_old():
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if not plus:
        raise SystemExit("[moe] --prep-old: not under a git tree — pass --plus <plus tree>")
    files = {}
    for st, src in OLD_FILES.items():
        r = subprocess.run(["git", "-C", plus, "show", f"{a.old_rev}:{src}"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"[moe] git show {a.old_rev}:{src}: {r.stderr.strip()}")
        files[st] = r.stdout
    files["moe_old_wrap.cu"] = WRAP.format(rev=a.old_rev)

    def rel(path, inc):  # a staged file's include → relative to its own folder (searched first); others untouched
        return "../" * path.count("/") + inc if inc in files else None

    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    for path, text in files.items():
        text = re.sub(r'(#include |__has_include\()"([^"]+)"',
                      lambda mt: mt.group(1) + '"' + (rel(path, mt.group(2)) or mt.group(2)) + '"', text)
        os.makedirs(os.path.join(STAGE, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(STAGE, path), "w") as f:
            f.write(text)
    left = sorted({inc for t in files.values() for inc in re.findall(r'#include "([^"]+)"', t)
                   if not inc.startswith(".") and inc not in files and inc != "kernels/moe/moe.cu"})
    print(f"[moe] staged kernels/moe at {a.old_rev} (+ its library and core headers) → {os.path.relpath(STAGE, TREE)} "
          f"({len(files)} files; includes left to the tree: {left or 'none'})")


if a.prep_old:
    prep_old()
    sys.exit(0)

# ---- node -------------------------------------------------------------------------------------------------------------
import torch  # noqa: E402

sys.path.insert(0, HERE)
import ext  # noqa: E402

t0 = time.time()
try:
    m = ext.load("moe", ["src/kernels/moe/moe.cu", "tests/bind/moe_k.cu", "src/model/patches.cc"], log=a.log)
    m.patch("moe_y_bf16", False)  # (P4845 off: this file checks the base's fp32 y; test_moe_fitq.py --ybf its bf16 form)
    O = None
    if not a.no_old:
        wrap = os.path.join(STAGE, "moe_old_wrap.cu")
        if not os.path.isfile(wrap):
            raise SystemExit("[moe] scratch/moe_old missing: on the Mac, python3 engine/tests/test_moe.py --prep-old "
                             "(or --no-old)")
        O = ext.load("moe_old", [os.path.relpath(wrap, ext.ROOT)], log=a.log)
except Exception:
    print("".join(open(a.log).readlines()[-80:]), flush=True)
    raise
print(f"[moe] built in {time.time() - t0:.0f} s{'' if O is None else ' (+ the old path at ' + O.rev() + ')'}",
      flush=True)
if a.build:
    sys.exit(0)

torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
L, HID, NI, E, K = 1536, 7168, 3584, 512, 10
TN = NI // 16          # a rank's hidden tiles at N_e 7168 (224)
EDGE = (256, 512, 768, 7168, 1280, 6912, 3584, 2304)  # layer B's experts 0 … 7: N_e (n_e 128 … 3584 a rank)
KHAD = 0.088388347648  # 2^-3.5 as the kernels write it (an fp32 tensor × this = × fl32(2^-3.5), the kernels' constant)
N = 8192
WIDTHS = (5, 6, 7, 8, 10)  # 2·K: K 2.5, 3, 3.5, 4, 5
fails = []


def ok(cond, what):
    print(f"[moe] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails.append(what.split(":")[0])


def bits_eq(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    v = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    return bool(torch.equal(x.contiguous().view(v), y.contiguous().view(v)))


# ---- an independent EXL3 decode (HY4 tools/ref/exl3_ref.py, itself after exllamav3 dev @ 2d79ab5, MIT, Copyright (c)
# 2025 Turboderp: quant/codebook.cuh, quant/exl3_dq.cuh, quant/frac.cu) --------------------------------------------------
def _f16(bits):
    return torch.tensor([bits], dtype=torch.int16).view(torch.float16).float().item()


K_INV, K_BIAS = _f16(0x1EEE), _f16(-0x36CF)  # 0xc931 as int16


def mul1_lut():
    """the 65536 mul1 values: h = 1024 + bytesum(s · 0x83DCD12D mod 2^32), v = fp16(h·k_inv + k_bias) (fp32 exact)"""
    s = torch.arange(65536, dtype=torch.int64)
    x = (s * 0x83DCD12D) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    return (h.float() * K_INV + K_BIAS).to(torch.float16)


def tile_perm():
    """ring position p → row-major element r·16 + c of the 16×16 tile (tensor_core_perm)"""
    perm = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        for j in range(8):
            perm[t * 8 + j] = rows[j % 4] * 16 + (c0 if j < 4 else c0 + 8)
    return torch.tensor(perm, dtype=torch.int64)


LUT, PERM = mul1_lut().to(dev), tile_perm().to(dev)


def tile_k(w16):  # int16 words a tile → K (16 K; half-integer K 2.5 / 3.5: 40 / 56)
    if w16 % 16 == 0:
        return w16 // 16
    assert w16 % 16 == 8, w16
    return w16 // 16 + 0.5


def ring_ends(Kb):  # end bit of ring position p's window (half-integer K: positions alternate KA, KA + 1 bits)
    p = torch.arange(256, dtype=torch.int64, device=dev)
    if Kb == int(Kb):
        return (p + 1) * int(Kb)
    ka = int(Kb)
    return (p // 2) * (2 * ka + 1) + torch.where(p % 2 == 0, ka, 2 * ka + 1)


def tile_states(u32, Kb):  # [T, 8K] uint32 (int64) → the 256 16-bit states, MSB-first ring
    nw, nb = int(8 * Kb), int(256 * Kb)
    b0 = (ring_ends(Kb) - 16) % nb
    i0, off = b0 // 32, b0 % 32
    cat = (u32[:, i0] << 32) | u32[:, (i0 + 1) % nw]
    return (cat >> (48 - off)) & 0xFFFF


def wprime_t(tr):
    """trellis int16 [in/16, out/16, 16 K] → W' fp16 [in, out] (bit-exact)"""
    kt, nt, w16 = tr.shape
    Kb = tile_k(w16)
    u16 = tr.reshape(kt * nt, w16).to(torch.int64) & 0xFFFF
    out = torch.empty(kt * nt, 256, dtype=torch.float16, device=dev)
    for c0 in range(0, kt * nt, 1 << 15):
        u = u16[c0:c0 + (1 << 15)]
        u32 = u[:, 0::2] | (u[:, 1::2] << 16)
        tile = torch.empty(u.shape[0], 256, dtype=torch.float16, device=dev)
        tile[:, PERM] = LUT[tile_states(u32, Kb)]
        out[c0:c0 + (1 << 15)] = tile
    return out.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def fwht(x):
    """unnormalized WHT over 128-blocks of the last dim, in x's dtype, ascending strides, (lo + hi, lo − hi) — fwht128's
    operations"""
    sh = x.shape
    x = x.reshape(-1, sh[-1] // 128, 128)
    s = 1
    while s < 128:
        x = x.view(*x.shape[:-1], 128 // (2 * s), 2, s)
        lo, hi = x[..., 0, :], x[..., 1, :]
        x = torch.stack((lo + hi, lo - hi), dim=-2).reshape(*x.shape[:-3], 128)
        s *= 2
    return x.reshape(sh)


def rotate_in(x, suh):  # the fp16 MMA operand fp16(H128(fp32(x) · fp32(suh)) · 2^-3.5)
    return (fwht(x.float() * suh.float()) * KHAD).to(torch.float16)


def fma32(a, b, c):  # fl32(a·b + c), one rounding (fp64 holds a·b exactly)
    return (a.double() * b.double() + c.double()).float()


# ---- inputs, layers -----------------------------------------------------------------------------------------------------
gen = torch.Generator(device=dev).manual_seed(a.seed)
cg = torch.Generator().manual_seed(a.seed)


def rnd_i16(*shape):
    return torch.randint(0, 65536, shape, dtype=torch.int32, device=dev, generator=gen).to(torch.int16)


def rnd_sv(rows, n, lo, hi):  # ±U(lo, hi) as fp16
    s = torch.randint(0, 2, (rows, n), device=dev, generator=gen).float() * 2 - 1
    return (s * (lo + (hi - lo) * torch.rand(rows, n, device=dev, generator=gen))).half().contiguous()


def widths(choices, first=None):  # 512 widths (2·K) drawn from choices; experts 0 … len(first) − 1 = first
    k = torch.tensor(choices, dtype=torch.int32)[torch.randint(0, len(choices), (E,), generator=cg)]
    if first is not None:
        k[:len(first)] = torch.tensor(first, dtype=torch.int32)
    return k.contiguous()


def put(X, k1, k2, t1, t2, v, nh=None):  # a layer on one extension (X: this build or the old one) → its handle
    h = X.experts_new(k1, k2) if X is O else X.experts_new(k1, k2, torch.empty(0, dtype=torch.int32) if nh is None
                                                                else nh)
    for e in range(E):
        X.expert_put(h, e, t1(e), t2(e))
    X.experts_vectors(h, *v)
    return h


def wstr(k):
    return "/".join(f"{w / 2:g}:{int((k == w).sum())}" for w in WIDTHS if int((k == w).sum()))


Z = torch.randn(N, L, device=dev, generator=gen).bfloat16()
LG = (torch.randn(N, E, device=dev, generator=gen) * 2).contiguous()
BIAS = (torch.rand(E, device=dev, generator=gen) * 0.2 - 0.1).contiguous()
SC = m.scratch_new(N)


# ---- 4. route -----------------------------------------------------------------------------------------------------------
def route_torch(lg, bias):
    """m5f.py Model.route (the fork's _sigmoid_bias_topk_kernel, BIAS_ON_LOGITS) in torch"""
    low = (511 - torch.arange(E, device=dev)).long()
    keys = lg + bias
    keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys).contiguous()
    bits = keys.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long()
    top = (ordered * (1 << 32) + low).topk(K, dim=-1).values
    ids = (511 - (top & 0x7FFFFFFF)).int()
    ws = torch.sigmoid(lg.gather(1, ids.long()))
    return ids, ws / ws.sum(-1, keepdim=True) * 3.16


LGt, bt = LG.clone(), BIAS.clone()
for k in range(8):  # ties: experts 2k, 2k + 1 with equal bias and (rows 0 … 255) equal logits → the lower id first
    bt[2 * k + 1] = bt[2 * k]
    v = 6.0 + 0.25 * k + 0.001 * torch.arange(256, device=dev)
    LGt[:256, 2 * k] = v
    LGt[:256, 2 * k + 1] = v
LGt[300, 77] = float("nan")                                       # NaN → +inf: picked first
LGt[301, 5], LGt[301, 400] = float("nan"), float("nan")           # two: the lower id first
ids_k, w_k = m.route(LGt, bt)
ids_r, w_r = m.route_ref(LGt, bt)
ids_t, w_t = route_torch(LGt, bt)
fin = ~torch.isnan(w_t).any(1)
rel = float(((w_k - w_t).abs() / w_t.abs())[fin].max())
ok(torch.equal(ids_k, ids_t) and torch.equal(ids_k, ids_r) and bits_eq(w_k, w_r) and rel <= 4e-6,
   f"route: ids == the fork's routing in torch ({int((ids_k != ids_t).any(1).sum())}/{N} rows differ) and == the plain "
   f"kernel; w bitwise == the plain kernel ({int((w_k.view(torch.int32) != w_r.view(torch.int32)).sum())} differ), vs "
   f"torch σ max rel {rel:.1e}; row 0 {ids_k[0].tolist()}, row 300 {ids_k[300, :2].tolist()}, row 301 "
   f"{ids_k[301, :3].tolist()}")
del LGt, bt, ids_k, w_k, ids_r, w_r, ids_t, w_t
IDS, W = m.route(LG, BIAS)

# ---- 0. old path: layer A (K 2.5 … 5, all 7168, rank 0) through this build == through the old revision's -------------
if O is not None:
    t1 = time.time()
    k1a, k2a = widths(WIDTHS, WIDTHS), widths(WIDTHS, WIDTHS[::-1])
    T1a = [rnd_i16(L // 16, TN, 8 * int(k1a[e])) for e in range(E)]  # rank 0's slices as stored
    T2a = [rnd_i16(TN, L // 16, 8 * int(k2a[e])) for e in range(E)]
    VA = (rnd_sv(E, L, 0.01, 0.03), rnd_sv(E, NI, 4.0, 20.0), rnd_sv(E, NI, 0.01, 0.03), rnd_sv(E, L, 0.5, 1.5))
    HA = put(m, k1a, k2a, lambda e: T1a[e], lambda e: T2a[e], VA)
    HAo = put(O, k1a, k2a, lambda e: T1a[e], lambda e: T2a[e], VA)
    SCo = O.scratch_new(N)
    res = {}
    for M, dec in ((128, True), (N, False)):
        z_, i_, w_ = Z[:M].contiguous(), IDS[:M].contiguous(), W[:M].contiguous()
        for f32 in (True, False):
            res[f"{'dec' if dec else 'prompt'} {M} {'fp32' if f32 else 'bf16'}"] = bits_eq(
                m.experts(HA, SC, z_, i_, w_, dec, f32), O.experts(HAo, SCo, z_, i_, w_, dec, f32))
    ok(all(res.values()), f"0 old path: layer A (widths K:count {wstr(k1a)} w1, {wstr(k2a)} w2; every expert 7168; "
       f"rank 0) through this build == through kernels/moe at {O.rev()}: {res} ({time.time() - t1:.0f} s)")
    O.scratch_free(SCo)
    m.experts_free(HA), O.experts_free(HAo)
    del T1a, T2a, VA
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

# ---- layer B: the 4·5 layer with each expert's own hidden, whole, both ranks --------------------------------------------
t1 = time.time()
k1, k2 = widths((8, 10), WIDTHS), widths((8, 10), WIDTHS[::-1])
if a.hidden:
    hj = json.load(open(a.hidden))
    hj = hj[sorted(hj, key=int)[0]] if isinstance(hj, dict) else hj
    NB = torch.tensor(hj, dtype=torch.int32)
else:
    NB = (torch.randint(1, HID // 256 + 1, (E,), generator=cg) * 256).int()
NB[:len(EDGE)] = torch.tensor(EDGE, dtype=torch.int32)
assert NB.numel() == E and bool(((NB % 256 == 0) & (NB >= 256) & (NB <= HID)).all()), "N_e: multiples of 256, 256 … 7168"
NR = (NB // 2).contiguous()                      # n_e: a rank's hidden
T1 = [rnd_i16(L // 16, int(NB[e]) // 16, 8 * int(k1[e])) for e in range(E)]  # whole w1 trellis [96, N_e/16, 16 K]
T2 = [rnd_i16(int(NB[e]) // 16, L // 16, 8 * int(k2[e])) for e in range(E)]  # whole w2 trellis [N_e/16, 96, 16 K]
SUH1, SVH2 = rnd_sv(E, L, 0.01, 0.03), rnd_sv(E, L, 0.5, 1.5)
SVH1 = [rnd_sv(1, int(NB[e]), 4.0, 20.0)[0] for e in range(E)]  # [N_e] each
SUH2 = [rnd_sv(1, int(NB[e]), 0.01, 0.03)[0] for e in range(E)]


def rank_cut(e, r):  # expert e's rank-r slices as the tensor table cuts them: (w1 trellis, w2 trellis, svh1, suh2)
    tn, n = int(NB[e]) // 32, int(NB[e]) // 2
    return (T1[e][:, tn * r:tn * (r + 1)].contiguous(), T2[e][tn * r:tn * (r + 1)].contiguous(),
            SVH1[e][n * r:n * (r + 1)], SUH2[e][n * r:n * (r + 1)])


HE = [put(m, k1, k2, lambda e, r=r: rank_cut(e, r)[0], lambda e, r=r: rank_cut(e, r)[1],
          (SUH1, torch.cat([rank_cut(e, r)[2] for e in range(E)]), torch.cat([rank_cut(e, r)[3] for e in range(E)]),
           SVH2), NR)
      for r in range(2)]
torch.cuda.synchronize()
print(f"[moe] layer B: widths K:count {wstr(k1)} w1, {wstr(k2)} w2 · N_e mean {float(NB.float().mean()):.0f} (min "
      f"{int(NB.min())}, max {int(NB.max())}; {int((NB // 256 % 2 == 1).sum())} experts with a half CTA) · "
      f"{m.experts_bytes(HE[0]) / 2**30:.2f} GiB a rank · scratch {N} rows {m.scratch_bytes(N) / 2**30:.2f} GiB, 128 rows "
      f"{m.scratch_bytes(128) / 2**20:.1f} MiB ({time.time() - t1:.0f} s)", flush=True)

# ---- prompt chunk 8192, both ranks; 1d combine and the plan on rank 0's scratch -----------------------------------------
t1 = time.time()
PF = []
for r in range(2):
    PF.append(m.experts(HE[r], SC, Z, IDS, W, False, True))
    if r == 0:
        info, mem, items, _, Y0 = m.view(SC, N)
torch.cuda.synchronize()
print(f"[moe] prompt chunk {N} rows, both ranks ({time.time() - t1:.1f} s)", flush=True)


def plan_ok(info, mem, items, ids, R):
    p = mem.long()
    e = ids.flatten().long()[p]
    n = ids.numel()
    perm = bool(torch.equal(torch.sort(p).values, torch.arange(n, device=dev)))
    key = e * n + p
    order = bool((key[1:] > key[:-1]).all())
    it = items.long()
    ends = it[:, 1] + it[:, 2]
    cover = bool(it[0, 1] == 0 and ends[-1] == n and torch.equal(it[1:, 1], ends[:-1]) and (it[:, 2] <= R).all() and
                 (it[:, 2] > 0).all())
    exp = torch.repeat_interleave(it[:, 0], it[:, 2])
    same = bool(torch.equal(exp, e))
    return perm and order and cover and same and int(info[2]) == n and int(info[0]) == it.shape[0]


acc = torch.zeros(N, L, device=dev)
y3 = Y0.view(N, K, L)
for k in range(K):
    acc = fma32(W[:, k:k + 1], y3[:, k], acc)
ok(bits_eq(acc, PF[0]) and plan_ok(info, mem, items, IDS, 64),
   f"1d combine: out == fma chain of w · y in slot order ({int((acc != PF[0]).sum())} differ); prompt plan: {int(info[0])} "
   f"items ≤ 64, every pair once, experts / pairs ascending: {plan_ok(info, mem, items, IDS, 64)}")
del acc, y3, Y0

# ---- 1a. W' ---------------------------------------------------------------------------------------------------------------
bad = []
for down, ks in ((False, k1), (True, k2)):
    for w in WIDTHS:
        e = int((ks == w).nonzero()[0])
        for r in range(2):
            if not bits_eq(m.wprime(HE[r], e, down), wprime_t(rank_cut(e, r)[1 if down else 0])):
                bad.append(f"{'w2' if down else 'w1'} K {w / 2} N_e {int(NB[e])} rank {r}")
ne_w = [[int(NB[int((ks == w).nonzero()[0])]) for w in WIDTHS] for ks in (k1, k2)]
ok(not bad, f"1a W': the kernels' decode == the torch decode, w1 / w2 × K 2.5 … 5 (N_e {ne_w[0]} / {ne_w[1]}) × both "
   f"ranks (differ: {bad or 'none'})")

# ---- 1b + 2. dec M 128 (rank 0) -----------------------------------------------------------------------------------------
m.poison(SC)
D128 = m.experts(HE[0], SC, Z[:128].contiguous(), IDS[:128].contiguous(), W[:128].contiguous(), True, True)
info, mem, items, xh, _ = m.view(SC, 128)
p = mem.long()
xr = rotate_in(Z[:128][p // K], SUH1[IDS[:128].flatten().long()[p]])
ok(bits_eq(xh, xr) and plan_ok(info, mem, items, IDS[:128], 16),
   f"1b up operand (dec 128 rows, {int(info[2])} members) == fp16(H128(z · suh1) · 2^-3.5) "
   f"({int((xh.view(torch.int16) != xr.view(torch.int16)).sum()) if xh.shape == xr.shape else 'shape'} differ); dec "
   f"plan: {int(info[0])} items ≤ 16, every pair once, experts / pairs ascending: {plan_ok(info, mem, items, IDS[:128], 16)}")
D16 = m.experts(HE[0], SC, Z[:128].contiguous(), IDS[:128].contiguous(), W[:128].contiguous(), True, False)
ok(bits_eq(D128, PF[0][:128]) and bits_eq(D16, D128.bfloat16()),
   f"2 dec M 128 == rows 0 … 127 of the prompt chunk 8192 ({int((D128 != PF[0][:128]).sum())} differ); bf16 out == "
   f"bf16(fp32 out): {bits_eq(D16, D128.bfloat16())}")

# ---- 1c. ranks 0 + 1 vs the whole expert in fp64 ------------------------------------------------------------------------
t1 = time.time()
rows = sorted({0, 1, 2, 3} | {int((IDS == e).any(1).nonzero()[0]) for e in range(len(EDGE))})  # every K, edge N_e
RI = torch.tensor(rows, device=dev)
ids_c = IDS[RI]
ref = torch.zeros(len(rows), L, dtype=torch.float64, device=dev)
for e in torch.unique(ids_c).tolist():
    tt, kk = (ids_c == e).nonzero(as_tuple=True)
    W1f, W2f = wprime_t(T1[e]).double(), wprime_t(T2[e]).double()              # [1536, N_e], [N_e, 1536]
    g = fwht(rotate_in(Z[RI[tt]], SUH1[e]).double() @ W1f) * KHAD * SVH1[e].double()
    hh = torch.relu(16.0 * torch.tanh(g / 16.0)) ** 2
    xd = rotate_in(hh.float(), SUH2[e])                       # h held fp32, as the kernels hold it
    d = fwht(xd.double() @ W2f) * KHAD * SVH2[e].double()
    ref.index_add_(0, tt, W[RI[tt], kk].double()[:, None] * d)
got = PF[0][RI].double() + PF[1][RI].double()
rel = ((got - ref).norm(dim=1) / ref.norm(dim=1))
kw = sorted({int(k1[e]) for e in ids_c.flatten().tolist()} | {int(k2[e]) for e in ids_c.flatten().tolist()})
nw = sorted({int(NB[e]) for e in ids_c.flatten().tolist()})
ok(float(rel.max()) <= 1e-3,
   f"1c ranks 0 + 1 vs the whole expert in fp64 (rows {rows}, {len(torch.unique(ids_c))} experts, widths K "
   f"{[w / 2 for w in kw]}, N_e {nw}): rel L2 max {float(rel.max()):.1e}, median {float(rel.median()):.1e} "
   f"(max |ref| {float(ref.abs().max()):.1f}; {time.time() - t1:.0f} s)")
del ref, got


# ---- 3. rows alone / other batches ----------------------------------------------------------------------------------------
def sub(r0, r1, dec):
    m.poison(SC)
    return m.experts(HE[0], SC, Z[r0:r1].contiguous(), IDS[r0:r1].contiguous(), W[r0:r1].contiguous(), dec, True)


res = {f"{r0}…{r1 - 1} {'dec' if dec else 'prompt'}": bits_eq(sub(r0, r1, dec), PF[0][r0:r1])
       for r0, r1, dec in ((5, 6, True), (3000, 3004, True), (8191, 8192, False), (7000, 7300, False))}
ok(all(res.values()), f"3 rows alone / in other batches == the same rows of 8192 (poisoned scratch each): {res}")

# ---- 5. latent norm -------------------------------------------------------------------------------------------------------
RR = (torch.randn(4096, L, device=dev, generator=gen) * (torch.rand(4096, 1, device=dev, generator=gen) * 50 + 0.1))
RR = RR.bfloat16()
NW = (1 + 0.1 * torch.randn(L, device=dev, generator=gen)).bfloat16()
out = m.latent_norm(RR, NW)
x = RR.float()
s_ = torch.rsqrt((x * x).sum(-1, keepdim=True) / L + 1e-5)
tn = ((x * s_).bfloat16().float() * NW.float()).bfloat16()
t1r = (x * s_ * NW.float()).bfloat16()
du = (out.view(torch.int16).int() - tn.view(torch.int16).int()).abs()
eq = float((du == 0).float().mean())
eq1 = float((out.view(torch.int16) == t1r.view(torch.int16)).float().mean())
# the bound of the form, in values: the first rounding bf16(x·s) may land one bf16 ulp apart (Σx² order and rsqrt are
# ours: a fixed tree, not torch's), carried through × w, plus the second rounding — |out − ref| ≤ |w|·ulp(bf16(x·s)) +
# ulp(ref) (in ulps of the output that is 1, or 2 where × w moves the exponent)
def ulp(v):  # one bf16 ulp of each value (normal range)
    return torch.ldexp(torch.ones_like(v), torch.frexp(v)[1] - 8)
st = (x * s_).bfloat16().float()
bnd = NW.float().abs() * ulp(st) + ulp(tn.float())
over = int(((out.float() - tn.float()).abs() > bnd * (1 + 2 ** -10)).sum())
ok(eq >= 0.99 and over == 0, f"5 latent norm vs bf16(bf16(x·s)·w): {100 * eq:.3f} % equal, max {int(du.max())} ulp "
   f"({int((du == 2).sum())} values at 2; beyond |w|·ulp(bf16(x·s)) + ulp(out): {over}; the one-rounding form: "
   f"{100 * eq1:.2f} % equal)")

# ---- --time ---------------------------------------------------------------------------------------------------------------
if a.time:
    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)  # 256 MiB, read-only
    fsink = torch.empty((), dtype=torch.int32, device=dev)

    def timed(fn, n=15):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for _ in range(n):
            torch.amax(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts) * 1e3

    def qw(k2_, n):  # words of a rank's packed matrix at width k2_, hidden n
        return 96 * (n // 16) * 4 * int(k2_)

    # layer B's widths K at 7168 (rank 0's slices, random words): through the old path and this build
    t1 = time.time()
    TF1 = [rnd_i16(L // 16, TN, 8 * int(k1[e])) for e in range(E)]
    TF2 = [rnd_i16(TN, L // 16, 8 * int(k2[e])) for e in range(E)]
    VF = (SUH1, rnd_sv(E, NI, 4.0, 20.0), rnd_sv(E, NI, 0.01, 0.03), SVH2)
    arms = [("7168 new", m, put(m, k1, k2, lambda e: TF1[e], lambda e: TF2[e], VF), SC, torch.full((E,), NI))]
    if O is not None:
        arms.insert(0, ("7168 old", O, put(O, k1, k2, lambda e: TF1[e], lambda e: TF2[e], VF), O.scratch_new(N),
                        torch.full((E,), NI)))
    arms.append(("N_e new", m, HE[0], SC, NR))
    del TF1, TF2, VF
    torch.cuda.synchronize()
    print(f"[moe] time: layers at 7168 built ({time.time() - t1:.0f} s)", flush=True)
    for M, dec in ((4, True), (16, True), (N, False)):
        z_, i_, w_ = Z[:M].contiguous(), IDS[:M].contiguous(), W[:M].contiguous()
        es = torch.unique(i_).tolist()
        line = []
        for name, X, h, sc, nr in arms:
            us = timed(lambda: X.experts(h, sc, z_, i_, w_, dec, False), 15 if dec else 5)
            b = sum((qw(k1[e], int(nr[e])) + qw(k2[e], int(nr[e]))) * 4 + (L + int(nr[e])) * 2 * 2 for e in es)
            fl = b / 237e9 * 1e6
            ff = sum(2 * 2 * L * int(nr[e]) for e in i_.flatten().tolist()) / 103e12 * 1e6
            line.append(f"{name} {us:.1f} µs (byte floor {fl:.1f}, {us / fl:.2f}× · FLOP floor {ff:.1f}, {us / ff:.2f}×)")
        print(f"[moe] time {'dec' if dec else 'prompt'} M {M} ({len(es)} experts): " + " | ".join(line), flush=True)
    for name, X, h, sc, nr in arms:
        if h is not HE[0]:
            X.experts_free(h)
        if X is O and sc is not SC:
            O.scratch_free(sc)

# ---- --stages: prompt chunk 8192 µs by stage, real layer shapes ----------------------------------------------------------
# A layer of the pack (rank 0): its N_e and K of each expert's w1 / w2 (random words); routing drawn from its routed
# counts (Plackett–Luce: keys log p_e + Gumbel noise, top 10 distinct — the kernels' own route). Stages as cumulative
# launch sets (moe_test_stages): plan | + rot | + up | + down | + combine; the grids alone (empty ranges); combine alone.
if a.stages:
    for h in HE:
        m.experts_free(h)
    HE = []
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    js = json.load(open(a.stages))

    def timed_s(fn, n=7):
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            fn()
        torch.cuda.current_stream().wait_stream(s_)
        with torch.cuda.graph(g):
            fn()
        flush_ = torch.ones(64 << 20, dtype=torch.int32, device=dev)
        sink_ = torch.empty((), dtype=torch.int32, device=dev)
        ts = []
        for _ in range(n):
            torch.amax(flush_, dim=0, out=sink_)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        del g
        timed_s.spread = (min(ts) * 1e3, max(ts) * 1e3)
        return statistics.median(ts) * 1e3

    for lk in sorted(js, key=int):
        t1 = time.time()
        Lj = js[lk]
        nb = torch.tensor(Lj["hidden"], dtype=torch.int32)
        nr = (nb // 2).contiguous()
        k1s = torch.tensor([int(round(2 * x)) for x in Lj["up"]], dtype=torch.int32)
        k2s = torch.tensor([int(round(2 * x)) for x in Lj["down"]], dtype=torch.int32)
        S1 = [rnd_i16(L // 16, int(nr[e]) // 16, 8 * int(k1s[e])) for e in range(E)]
        S2 = [rnd_i16(int(nr[e]) // 16, L // 16, 8 * int(k2s[e])) for e in range(E)]
        VS = (rnd_sv(E, L, 0.01, 0.03), torch.cat([rnd_sv(1, int(nr[e]), 4.0, 20.0)[0] for e in range(E)]),
              torch.cat([rnd_sv(1, int(nr[e]), 0.01, 0.03)[0] for e in range(E)]), rnd_sv(E, L, 0.5, 1.5))
        hl = put(m, k1s, k2s, lambda e: S1[e], lambda e: S2[e], VS, nr)
        del S1, S2
        cnt = torch.tensor(Lj["count"], dtype=torch.float64)
        pe = (cnt / cnt.sum()).to(dev)
        u = torch.rand(N, E, device=dev, generator=gen, dtype=torch.float64).clamp_(1e-12, 1 - 1e-12)
        lgs = (torch.log(pe + 1e-12)[None] - torch.log(-torch.log(u))).float().contiguous()
        ids_s, w_s = m.route(lgs, torch.zeros(E, device=dev))
        del u, lgs
        m.experts(hl, SC, Z, ids_s, w_s, False, False)
        info, mem, items, _, _ = m.view(SC, N)
        it = items.long().cpu()
        c_e = torch.bincount(ids_s.flatten().long(), minlength=E).cpu()
        exp = cnt / cnt.sum() * N * K
        P_ = N * K
        ni = it.shape[0]
        fill64 = P_ / (64 * ni)
        fill16 = P_ / (16 * int(((it[:, 2] + 15) // 16).sum()))
        nre = nr.long()[it[:, 0]]
        up_cta = int(((nre + 255) // 256).sum())
        flop = sum(4 * L * int(nr[e]) * int(c_e[e]) for e in range(E))
        nrng = -(-P_ // 8192)
        mi = min(P_, P_ // 64 + min(P_, E))
        ncb = -(-int(nr.max()) // 256)
        print(f"[moe] stages L{lk}: N_e mean {float(nb.float().mean()):.0f} (n_e a rank {float(nr.float().mean()):.0f}), "
              f"K w1 {float(k1s.float().mean()) / 2:.2f} / w2 {float(k2s.float().mean()) / 2:.2f}; routing: experts used "
              f"{int((c_e > 0).sum())}, count max {int(c_e.max())} (expected {float(exp.max()):.0f}), cv {float(c_e.double().std() / c_e.double().mean()):.2f} "
              f"(expected {float(exp.std() / exp.mean()):.2f}), < 64: {int((c_e < 64).sum())} ({int((exp < 64).sum())}); plan: {ni} "
              f"items, fill {100 * fill64:.1f} % of 64 rows, {100 * fill16:.1f} % at 16-row MMA tiles; up CTAs live {up_cta} + "
              f"down {6 * ni} vs grids {nrng} ranges × ({ncb} + 6) × {mi} = {nrng * (ncb + 6) * mi}; FLOP {flop / 1e12:.3f} T "
              f"(floor {flop / 103e12 * 1e6:.0f} µs at 103 TFLOPS) ({time.time() - t1:.0f} s)", flush=True)
        if a.win:
            for ABP in ABPS:
                patch_arm(m, ABP, False)
                for Mr in ((300, N) if a.ab else (N,)):
                    z_, i_, w_ = Z[:Mr].contiguous(), ids_s[:Mr].contiguous(), w_s[:Mr].contiguous()
                    outs = {}
                    for on in (False, True):
                        patch_arm(m, ABP, on)
                        for f32 in (True, False):
                            m.poison(SC)
                            outs[(on, f32)] = m.experts(hl, SC, z_, i_, w_, False, f32)
                    patch_arm(m, ABP, False)
                    eqf, eqb = bits_eq(outs[(False, True)], outs[(True, True)]), bits_eq(outs[(False, False)], outs[(True, False)])
                    ok(eqf and eqb, f"{ABP} L{lk}: prompt chunk {Mr} out with {ABP} == without it: fp32 {eqf} "
                       f"({int((outs[(False, True)] != outs[(True, True)]).sum())} differ), bf16 {eqb}")
                    del outs
                tw = {}
                for on in (False, True):
                    patch_arm(m, ABP, on)
                    tw[on] = (timed_s(lambda: m.experts(hl, SC, Z, ids_s, w_s, False, False)),) + timed_s.spread
                    if a.ab:  # stage split of each arm (moe_test_stages: plan | + rot | + up | + down)
                        st_ = {}
                        for mk in (1, 3, 7, 15):
                            m.stages(mk)
                            st_[mk] = timed_s(lambda: m.experts(hl, SC, Z, ids_s, w_s, False, False))
                        m.stages(31)
                        print(f"[moe] {ABP} L{lk} {'on' if on else 'off'} stages µs: rot {st_[3] - st_[1]:.0f}, up {st_[7] - st_[3]:.0f}, "
                              f"down {st_[15] - st_[7]:.0f}, comb {tw[on][0] - st_[15]:.0f}", flush=True)
                patch_arm(m, ABP, False)
                ff = flop / 103e12 * 1e6
                print(f"[moe] {ABP} L{lk} µs (prompt chunk {N}, bf16 out; median of 7 [min–max]): off {tw[False][0]:.0f} "
                      f"[{tw[False][1]:.0f}–{tw[False][2]:.0f}] → on {tw[True][0]:.0f} [{tw[True][1]:.0f}–{tw[True][2]:.0f}] "
                      f"({tw[True][0] - tw[False][0]:+.0f}; FLOP floor {ff:.0f} at 103 TFLOPS: off {tw[False][0] / ff:.2f}×, "
                      f"on {tw[True][0] / ff:.2f}×)", flush=True)
            m.experts_free(hl)
            del VS, ids_s, w_s
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            continue
        res = {}
        for nm_, mk in (("plan", 1), ("+rot", 3), ("+up", 7), ("+down", 15), ("+comb (all)", 31), ("plan+grids", 33),
                        ("plan+comb", 17)):
            m.stages(mk)
            res[nm_] = timed_s(lambda: m.experts(hl, SC, Z, ids_s, w_s, False, False))
        m.stages(31)
        print(f"[moe] stages L{lk} µs: " + " | ".join(f"{k} {v:.0f}" for k, v in res.items()) +
              f" → plan {res['plan']:.0f}, rot {res['+rot'] - res['plan']:.0f}, up {res['+up'] - res['+rot']:.0f}, down "
              f"{res['+down'] - res['+up']:.0f}, comb {res['+comb (all)'] - res['+down']:.0f}, empty grids "
              f"{res['plan+grids'] - res['plan']:.0f}; all {res['+comb (all)']:.0f} = {res['+comb (all)'] / (flop / 103e12 * 1e6):.2f}× "
              f"the FLOP floor", flush=True)
        m.experts_free(hl)
        del VS, ids_s, w_s
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

m.scratch_free(SC)
for h in HE:
    m.experts_free(h)
print(f"[moe] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)

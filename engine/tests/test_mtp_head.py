#!/usr/bin/env python3
"""test_mtp_head.py — P3257 mtp_lrsel and P3258 mtp_lrcomp (P3241's draft head shortlist, kernels/mtp) on one GPU:
  K  kernels at the engine's shapes (tests/bind/mtp_head.cpp: the factor's files — lr_b, lr_a.r0 / r1 — as bf16 Lins,
     two random NVFP4 head halves; g rows random), B 1 2 4 8, both ranks:
       lr_topsel on a cluster == one CTA: the list (ids and order) and the −inf row, bit for bit — also on synthetic
       scores with heavy ties (values on a 0.5 grid, a constant row, ±0.0) at n 131,072 / 4,096
       P3244: lr_expand of both ranks' (list, lr_rerank cv) == the two ranks' −inf rows with lr_rerank's logits side by
       side (what the old row gather leaves), bit for bit
     µs a call (rank 0, B 1 / 4): lrb, lra, lr_topsel (one CTA / cluster, ± the fill), lr_rerank (row / compact),
     lr_expand, and the head's P3241 calls old / P3243 / P3243 + P3244 (the gather not included)
  D  the drafter on the pack's MTP layer + drafter sidecar with the factor (tests/bind/mtp_test.cpp: both TP2 ranks on
     one GPU, eager), random prompt rows: rounds of 3 drafts at T 0.7 with P3257 + P3258 off, then on — drafts, q
     probabilities and every draft logit row bitwise the same, ranks the same, core/spec's q rows = the logit rows
  python3 engine/tests/test_mtp_head.py --lr /work/lr256 [--model /models] [--table /work/cache/table.tsv] [--build]
Exit 1 on any failure."""
import argparse
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--lr", default="/work/lr256")
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--build", action="store_true", help="compile both bindings only (no GPU work)")
ap.add_argument("--skip-d", action="store_true")
a = ap.parse_args()
KS = ["src/kernels/mtp/mtp_k.cu", "src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]
DS = None  # the drafter binding: every engine source (ext.engine_sources — what the engine links)
bad = []


def say(name, ok, msg):
    print(f"[mtph] {'ok  ' if ok else 'FAIL'} {name}: {msg}", flush=True)
    if not ok:
        bad.append(name)


def bits(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


def load(fam, src):
    log = f"/tmp/build-{fam}.log"
    t0 = time.time()
    try:
        m = ext.load(fam, src, log=log, ldflags=ext.ENGINE_LDFLAGS if fam == "mtp_test" else ())
    except Exception:
        print("".join(open(log).readlines()[-60:]), flush=True)
        raise
    print(f"[mtph] {fam} built in {time.time() - t0:.0f} s", flush=True)
    return m


HK = load("mtp_head", KS)
if not a.skip_d:
    MD = load("mtp_test", ext.engine_sources())
if a.build:
    sys.exit(0)

# ---- K: kernels -------------------------------------------------------------------------------------------------------
VH, H, K = 131072, 5632, 1024
rd = lambda f: torch.from_numpy(__import__("numpy").fromfile(os.path.join(a.lr, f), dtype="uint16").astype("int16"))
lrb = rd("lr_b.bin").view(torch.bfloat16)
R = lrb.numel() // H
lrb = lrb.view(R, H)
lra = [rd(f"lr_a.r{r}.bin").view(torch.bfloat16).view(VH, R) for r in range(2)]
gen = torch.Generator().manual_seed(29)
codes = [torch.randint(0, 256, (VH, H // 2), dtype=torch.uint8, generator=gen) for _ in range(2)]
scales = [torch.randint(0x30, 0x41, (VH, H // 16), dtype=torch.uint8, generator=gen) for _ in range(2)]
HK.setup(lrb, lra[0], lra[1], codes, scales, [0.00137, 0.00211], 8)
del codes, scales
print(f"[mtph] factor rank {R}, heads ready", flush=True)

torch.manual_seed(3)
for B in (1, 2, 4, 8):
    x = (torch.randn(B, H, device="cuda") * 1.5).bfloat16()
    parts_old, parts_new = [], []
    for r in range(2):
        li0, lh0, sc = HK.head(x, r, False, False)
        li1, lh1, _ = HK.head(x, r, True, False)
        li2, cv2, _ = HK.head(x, r, True, True)
        torch.cuda.synchronize()
        fin = int(torch.isfinite(lh0).sum())
        say(f"K topsel B{B} r{r}", bits(li0, li1) and bits(lh0, lh1) and bits(li0, li2) and fin == B * K,
            f"cluster == one CTA: list (order) {'same' if bits(li0, li1) else 'DIFFER'}, row "
            f"{'same' if bits(lh0, lh1) else 'DIFFER'}, P3258's list {'same' if bits(li0, li2) else 'DIFFER'}; "
            f"{fin} finite logits")
        parts_old.append(lh0)
        parts_new.append((li2, cv2))
    lf_old = torch.cat(parts_old, 1)
    ci = torch.stack([p[0] for p in parts_new], 1)
    cv = torch.stack([p[1] for p in parts_new], 1)
    lf_new = HK.expand(ci, cv)
    torch.cuda.synchronize()
    say(f"K expand B{B}", bits(lf_old, lf_new), "lr_expand(both ranks' lists + logits) == the gathered −inf rows")

# synthetic scores: ties at the K-th value (0.5 grid), a constant row, ±0.0, a short row
sy = torch.randn(4, VH, device="cuda")
sy[0] = torch.round(sy[0] * 2) / 2
sy[1] = 1.0
sy[2] = torch.where(sy[2] > 0, torch.zeros_like(sy[2]), -torch.zeros_like(sy[2]))
sy[2, ::7] = 3.0
for name, s_, k_ in (("ties", sy, K), ("short", torch.round(torch.randn(3, 4096, device="cuda") * 4) / 4, 1000),
                     ("k1", torch.randn(2, VH, device="cuda"), 1)):
    a0, h0 = HK.topsel(s_, k_, False)
    a1, h1 = HK.topsel(s_, k_, True)
    torch.cuda.synchronize()
    say(f"K topsel {name}", bits(a0, a1) and bits(h0, h1), f"rows {s_.shape[0]} × {s_.shape[1]}, K {k_}: "
        f"list {'same' if bits(a0, a1) else 'DIFFER'}, row {'same' if bits(h0, h1) else 'DIFFER'}")

for B in (1, 4):
    x = (torch.randn(B, H, device="cuda") * 1.5).bfloat16()
    HK.head(x, 0, False, False)
    ci = torch.randint(0, VH, (B, 2, K), device="cuda", dtype=torch.int32)
    HK.bench_in(x, ci, torch.randn(B, 2, K, device="cuda"))
    us = {w: HK.bench(w, B, 200) for w in ("lrb", "lra", "ts", "ts_cl", "ts_cl0", "rerank", "rerank_c", "expand",
                                             "old", "cl", "comp")}
    print(f"[mtph] us B{B}: " + " · ".join(f"{k} {v:.1f}" for k, v in us.items()), flush=True)
HK.close()

# ---- D: the drafter, off vs on ------------------------------------------------------------------------------------------
if not a.skip_d:
    if not os.path.exists(a.table):
        os.makedirs(os.path.dirname(a.table), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/tensor_table.py"), a.model, a.table, "--world", "2"],
                       check=True, stdout=subprocess.DEVNULL)
    os.environ["M5F_DRAFT_LR"] = a.lr  # (read at upload: P3241's factor)
    t0 = time.time()
    MD.setup(a.model, a.table, 1, 4096)
    print(f"[mtph] drafter ranks ready in {time.time() - t0:.0f} s", flush=True)
    T, NR = 40, 6
    g2 = torch.Generator().manual_seed(5)
    hp = (torch.randn(T, H, generator=g2) * 1.2).bfloat16().cuda().contiguous()
    gh = (torch.randn(NR, H, generator=g2) * 1.2).bfloat16().cuda().contiguous()
    nxt = torch.randint(1000, 200000, (T,), generator=g2).tolist()[:-1] + [-1]
    gen_ = torch.randint(1000, 200000, (NR,), generator=g2).tolist()
    res = []
    for on in (False, True):
        MD.patch("mtp_lrsel", on)
        MD.patch("mtp_lrcomp", on)
        res.append(MD.rounds(hp, nxt, gen_, gh, NR, 1, 3, 0.7, 11))
    o, n = res
    same = o["drafts0"] == n["drafts0"] and o["qp0"] == n["qp0"] and bits(o["logits"], n["logits"])
    fin = int(torch.isfinite(o["logits"]).sum(-1).float().mean())
    say("D drafts", same and o["ranks_same"] and n["ranks_same"] and o["qs_ok"] and n["qs_ok"],
        f"{NR} rounds × 3 drafts T 0.7: off {o['drafts0']} · on {'the same' if same else n['drafts0']}; logit rows "
        f"{'bitwise the same' if bits(o['logits'], n['logits']) else 'DIFFER'} ({fin} finite a row: the shortlist); "
        f"ranks same {o['ranks_same']} / {n['ranks_same']}, q rows {o['qs_ok']} / {n['qs_ok']}")
    MD.close()

print("PASS mtp_head" if not bad else "FAIL mtp_head: " + ", ".join(bad), flush=True)
sys.exit(1 if bad else 0)

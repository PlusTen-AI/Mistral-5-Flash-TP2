#!/usr/bin/env python3
"""test_pers.py — P814 pers_sel / P815 pers_pom (common kernels/persist at Flash's DSA shapes: kernels/persist/
dsa_pers.cu) against the ops they replace, on both ranks (TP2 over the pair's RDMA, no checkpoint; tests/bind/pers.cpp):
  XX_TREE=<t> tools/tp2.sh pers python3 engine/tests/test_pers.py
  bits  sel: idxsel's dense select (k_sel0, + the k_mergew tree past 8192 local keys) → the lists' all-gather →
        merge_final  vs  the worker (Comm::ar_rows → dsa_psel): idx [M][2048] and cnt [M] equal, on each rank —
        B 1 / 2 / 4, M 1 … 32, positions with dense rows, the 2048 edge, local keys 1K … 16K, score ties (half the
        row one value, every entry one value, ±0)
        pom: the partials' all-gather (part ‖ lse) → dsa_merge (k_merge)  vs  the worker (dsa_pom): O bf16 equal —
        M 1 / 4 / 8 / 16 / 31, lse with −inf on one or both ranks
  time  µs a call back-to-back: sel reference (and its select / gather / merge alone) vs the worker, @8192 (B 1 · M 1 /
        4 / 8, B 4 · M 4 / 16) and @32K (B 1 · M 1); pom reference (gather / merge alone) vs the worker, M 1 / 4 / 8 / 16
Exit 1 when a bits check fails (either rank)."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29667)
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--reps", type=int, default=9)
a = ap.parse_args()
os.environ.setdefault(ext.nm.env("RDMA_TIMEOUT_S"), "30")
m = ext.load("pers", ["src/core/comm.cc", "src/kernels/comm/rdma_ar.cu", "src/model/patches.cc", "src/core/stage.cc",
                      "src/kernels/dsa/dsa.cu", "src/kernels/persist/dsa_pers.cu", "tests/bind/pers_k.cu"],
             log=f"/tmp/pers_build{a.rank}.log", ldflags=["-lnccl", "-libverbs"])
R0, RK = a.rank == 0, a.rank
m.init(a.rank, a.head_ip, a.port)
for p in ("rdma_ar", "rdma_gather", "ar_pdl", "ar_bf_post", "ar_host_seq", "ar_plan", "rdma_ce"):  # (served defaults)
    m.set_patch(p, True)
dev = "cuda"
bad = []
TOP, LD, NH, DD = 2048, 2048, 32, 256


def say(*x):
    if R0:
        print(*x, flush=True)


def row_local(p, rank):  # idxsel row_local<DsaRule> (kPool 1, kPage 256, kDense, two ranks)
    U = 0 if p < 0 else p + 1
    if U <= TOP:
        return 0
    P, rem = U >> 8, U & 255
    return 256 * ((P - rank + 1) // 2 if P > rank else 0) + (rem if P % 2 == rank else 0)


def seqs_of(spec):  # [(pos0, n), …] → seqs int32 [B][4] (slot, pos0, row0, n), M, max_pos
    rows, out = 0, []
    for b, (p0, n) in enumerate(spec):
        out.append([b, p0, rows, n])
        rows += n
    return torch.tensor(out, dtype=torch.int32, device=dev), rows, max(p0 + n - 1 for p0, n in spec)


def scores(M, ldl, seed, mode):
    g = torch.Generator(device=dev).manual_seed(seed)
    L = torch.randn((M, ldl), generator=g, device=dev) * 3.0
    if mode == "ties":  # half of each row one value (ties broken by the token)
        msk = torch.rand((M, ldl), generator=g, device=dev) < 0.5
        L[msk] = 0.75
    elif mode == "flat":
        L.fill_(1.25)
    elif mode == "zeros":  # ±0 (one order key), the rest small
        L = torch.round(L)
        L[L == 0] = 0.0
        L[torch.rand((M, ldl), generator=g, device=dev) < 0.2] = -0.0
    else:  # some exact duplicates
        src = torch.randint(0, ldl, (M, ldl // 8), generator=g, device=dev)
        dst = torch.randint(0, ldl, (M, ldl // 8), generator=g, device=dev)
        L.scatter_(1, dst, torch.gather(L, 1, src))
    return L.contiguous()


def sel_case(spec, mode, seed):
    seqs, M, mp = seqs_of(spec)
    ldl = (max(1, row_local(mp, RK)) + 63) // 64 * 64
    L = scores(M, ldl, 1000 * seed + 17 * RK + 1, mode)
    out = []
    for worker in (False, True):
        idx = torch.full((M, LD), 12345, dtype=torch.int32, device=dev)
        cnt = torch.full((M,), -7, dtype=torch.int32, device=dev)
        ok = m.sel(L, seqs, mp, idx, cnt, worker)
        torch.cuda.synchronize()
        if not ok:
            bad.append(f"rank {RK} sel {spec} {mode}: not fused")
        out.append((idx, cnt))
    (i0, c0), (i1, c1) = out
    same = torch.equal(i0, i1) and torch.equal(c0, c1)
    if not same:
        r = (i0 != i1).any(1).nonzero().flatten().tolist()
        bad.append(f"rank {RK} sel {spec} {mode}: rows {r[:8]} differ (cnt {c0.tolist()} vs {c1.tolist()})")
    say(f"[pers] bits sel {str(spec):34s} {mode:6s} M {M:2d} local ≤ {row_local(mp, RK):5d} · cnt {c0.tolist()[:4]}"
        f"{'…' if M > 4 else ''}: {'same' if same else 'DIFFER'}")


SEL = [([(8191, 1)], "dup"), ([(100, 1)], "dup"), ([(2045, 4)], "dup"), ([(4093, 8)], "dup"),
       ([(9000, 2), (16500, 3)], "dup"), ([(3000, 1), (8191, 1), (12000, 1), (20000, 1)], "dup"),
       ([(8000, 4), (500, 4), (14000, 4), (6000, 4)], "dup"), ([(32000, 1)], "dup"), ([(8100, 7)] * 4, "dup"),
       ([(8191, 1)], "ties"), ([(8191, 1)], "flat"), ([(5000, 2)], "zeros"), ([(12287, 2), (24000, 2)], "ties"),
       ([(8100, 8)] * 4, "dup")]
for n, (spec, mode) in enumerate(SEL):
    sel_case(spec, mode, n + 1)


def pom_case(M, seed):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 17 * RK + 5)
    part = (torch.randn((M, NH * DD), generator=g, device=dev) * 0.5).contiguous()
    lse = (torch.rand((M, NH), generator=g, device=dev) * 10 - 5).contiguous()
    gs = torch.Generator(device=dev).manual_seed(1000 * seed + 9)  # (shared: heads empty on both ranks)
    both = torch.rand((M, NH), generator=gs, device=dev) < 0.05
    one = torch.rand((M, NH), generator=g, device=dev) < 0.1
    e = both | one
    lse[e] = float("-inf")
    part.view(M, NH, DD)[e] = 0.0
    out = []
    for worker in (False, True):
        o = torch.full((M, NH * DD), 3.0, dtype=torch.bfloat16, device=dev)
        ok = m.pom(part, lse, o, worker)
        torch.cuda.synchronize()
        if not ok:
            bad.append(f"rank {RK} pom M {M}: not fused")
        out.append(o)
    same = torch.equal(out[0].view(torch.int16), out[1].view(torch.int16))
    if not same:
        bad.append(f"rank {RK} pom M {M}: differ")
    say(f"[pers] bits pom M {M:2d}: {'same' if same else 'DIFFER'}")


for n, M in enumerate((1, 4, 8, 16, 31)):
    pom_case(M, n + 1)

# ---- time
it, rp = a.iters, a.reps
for spec, tag in (([(8191, 1)], "B1 M1 @8K"), ([(8188, 4)], "B1 M4 @8K"), ([(8184, 8)], "B1 M8 @8K"),
                  ([(8191, 1)] * 4, "B4 M4 @8K"), ([(8188, 4)] * 4, "B4 M16 @8K"), ([(32000, 1)], "B1 M1 @32K")):
    seqs, M, mp = seqs_of(spec)
    ldl = (max(1, row_local(mp, RK)) + 63) // 64 * 64
    L = scores(M, ldl, 77 + RK, "dup")
    idx = torch.zeros((M, LD), dtype=torch.int32, device=dev)
    cnt = torch.zeros((M,), dtype=torch.int32, device=dev)
    t = [m.time_sel(L, seqs, mp, idx, cnt, w, it, rp) for w in (0, 1, 2, 3, 4)]
    say(f"[pers] time sel {tag:10s}: reference {t[0][0]:6.2f} µs (min {t[0][1]:.2f}; select {t[2][0]:.2f} · gather "
        f"{t[3][0]:.2f} · merge {t[4][0]:.2f}) · worker {t[1][0]:6.2f} (min {t[1][1]:.2f})")
for M in (1, 4, 8, 16):
    part = torch.zeros((M, NH * DD), dtype=torch.float32, device=dev)
    lse = torch.zeros((M, NH), dtype=torch.float32, device=dev)
    o = torch.zeros((M, NH * DD), dtype=torch.bfloat16, device=dev)
    t = [m.time_pom(part, lse, o, w, it, rp) for w in (0, 1, 2, 3)]
    say(f"[pers] time pom M {M:2d}: reference {t[0][0]:6.2f} µs (min {t[0][1]:.2f}; gather {t[2][0]:.2f} · merge "
        f"{t[3][0]:.2f}) · worker {t[1][0]:6.2f} (min {t[1][1]:.2f})")
m.close()
for b in bad:
    print(f"[pers] FAIL {b}", flush=True)
n = len(SEL) + 5
if R0 or bad:
    print(f"{'PASS' if not bad else 'FAIL'} test_pers rank {RK}: {n} bit cases, {len(bad)} failures", flush=True)
sys.exit(1 if bad else 0)

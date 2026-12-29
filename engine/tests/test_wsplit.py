#!/usr/bin/env python3
"""test_wsplit.py — P4860 dsa_wsplit's arithmetic on one GPU (synthetic FITQ fq5 linears at Flash's DSA shapes, the
common binding tests/bind/fitqd_k.cu with Flash's FitqModel switches: pdl, dk, pf8n; prompt chunks A8 from xh):
  bits    decode kind (M 1 … 32): the q | k | v group with wq whole == with wq's column half r (each r) == with both halves
          (the split layout's every-column call); wo whole == its half r == both halves as one fitq_linear_n (and as
          two calls); prompt kind (A8, M 2048 / 8192): q | k | v whole == q0 | q1 | k | v, wo whole == wo0 ‖ wo1
  ms      decode, weights cold (copies cycled past L2), M 1 / 4 / 16: the group and wo whole vs a half (what a rank
          reads with P4860 on); prompt chunk M 8192: whole vs the split layout's calls (cache warm)
The halves are wq / wo's streams [K/16][N/16][W] cut at a 128-column boundary (load.cc fitq_split_cols' layout).
  node, dev container:  python3 engine/tests/test_wsplit.py"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

CV, W, UNIT = 0x8A, 40, 0.033017490059137344  # fq5


def mk(K, N, si):
    st = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device="cuda")
    sr = torch.rand(N, device="cuda") * 0.02 + 0.005
    so = (torch.randint(0, 2, (N,), device="cuda") * 2 - 1).half()
    return [st, sr, si, so]


def halves(L, cut):
    st, sr, si, so = L
    c = cut // 16
    return ([st[:, :c].contiguous(), sr[:cut].contiguous(), si, so[:cut].contiguous()],
            [st[:, c:].contiguous(), sr[cut:].contiguous(), si, so[cut:].contiguous()])


def lin_n(X, Ls, x, kind):
    y = X.linear_n([l[0] for l in Ls], [l[1] for l in Ls], [l[2] for l in Ls], [l[3] for l in Ls], CV, UNIT, 128,
                   [x] * len(Ls), kind, False)
    if not y:  # (not taken: the engine's fallback, the members' own calls)
        y = [X.linear(*l, CV, UNIT, 128, x, 1, None, kind, True, 0) for l in Ls]
    return y


def main():
    X = ext.load("fitqd", ["tests/bind/fitqd_k.cu"])
    X.init()
    X.set_a8_xr(False)
    X.dcache(480 << 20)
    X.set_dk(True)
    X.force(0)
    X.set_pf8n(True)
    torch.manual_seed(7)
    bad = []
    si_a = (torch.randint(0, 2, (5632,), device="cuda") * 2 - 1).half()
    si_o = (torch.randint(0, 2, (8192,), device="cuda") * 2 - 1).half()
    q, k, v = mk(5632, 8192, si_a), mk(5632, 256, si_a), mk(5632, 256, si_a)
    o = mk(8192, 5632, si_o)
    qh, oh = halves(q, 4096), halves(o, 2816)
    eq = lambda a, b: torch.equal(a.cpu(), b.cpu())  # noqa: E731
    # ---- bits, decode kind (A16)
    X.set_model(True, False)
    n = 0
    for M in (1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 20, 24, 28, 32):
        xa = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
        xo = (torch.randn(M, 8192, device="cuda") * 2).bfloat16()
        yq, yk, yv = lin_n(X, [q, k, v], xa, 0)
        for r in (0, 1):
            a, b2, c = lin_n(X, [qh[r], k, v], xa, 0)
            n += 1
            if not (eq(a, yq[:, 4096 * r:4096 * (r + 1)]) and eq(b2, yk) and eq(c, yv)):
                bad.append(f"decode M {M}: q | k | v with q half {r} != whole")
        a0, a1, b2, c = lin_n(X, [qh[0], qh[1], k, v], xa, 0)
        n += 1
        if not (eq(torch.cat([a0, a1], 1), yq) and eq(b2, yk) and eq(c, yv)):
            bad.append(f"decode M {M}: q0 | q1 | k | v != whole")
        yo = X.linear(*o, CV, UNIT, 128, xo, 1, None, 0, True, 0)
        for r in (0, 1):
            h = X.linear(*oh[r], CV, UNIT, 128, xo, 1, None, 0, True, 0)
            n += 1
            if not eq(h, yo[:, 2816 * r:2816 * (r + 1)]):
                bad.append(f"decode M {M}: wo half {r} != whole")
        h0, h1 = lin_n(X, [oh[0], oh[1]], xo, 0)
        n += 1
        if not eq(torch.cat([h0, h1], 1), yo):
            bad.append(f"decode M {M}: wo0 ‖ wo1 (one set) != whole")
    print(f"bits decode: {n} comparisons, {len(bad)} differ", flush=True)
    # ---- bits + ms, prompt kind (A8 from xh, P1410)
    X.set_model(True, True)
    for M in (2048, 8192):
        xa = (torch.randn(M, 5632, device="cuda") * 2).bfloat16()
        xo = (torch.randn(M, 8192, device="cuda") * 2).bfloat16()
        X.dcache_clear()
        yq, yk, yv = lin_n(X, [q, k, v], xa, 1)
        a0, a1, b2, c = lin_n(X, [qh[0], qh[1], k, v], xa, 1)
        if not (eq(torch.cat([a0, a1], 1), yq) and eq(b2, yk) and eq(c, yv)):
            bad.append(f"prompt M {M}: q0 | q1 | k | v != whole")
        yo = X.linear(*o, CV, UNIT, 128, xo, 1, None, 1, True, 0)
        h0, h1 = lin_n(X, [oh[0], oh[1]], xo, 1)
        if not eq(torch.cat([h0, h1], 1), yo):
            bad.append(f"prompt M {M}: wo0 ‖ wo1 != whole")
        it = max(3, int(40 * 2048 / M))
        args = lambda Ls: ([l[0] for l in Ls], [l[1] for l in Ls], [l[2] for l in Ls], [l[3] for l in Ls])  # noqa: E731
        t = [X.bench_n(*args([q, k, v]), 3, CV, UNIT, 128, xa, True, 1, it),
             X.bench_n(*args([qh[0], qh[1], k, v]), 4, CV, UNIT, 128, xa, True, 1, it),
             X.bench(*o, CV, UNIT, 128, xo, 1, 1, it),
             X.bench_n(*args([oh[0], oh[1]]), 2, CV, UNIT, 128, xo, True, 1, it)]
        print(f"prompt M {M}: q|k|v whole {t[0]:.4f} → q0|q1|k|v {t[1]:.4f} ms · wo whole {t[2]:.4f} → wo0‖wo1 "
              f"{t[3]:.4f} ms", flush=True)
    X.set_model(True, False)
    # ---- ms, decode, cold weights
    def cold(Ls, n_, M, K):
        gb = sum(l[0].numel() * 4 + l[1].numel() * 4 for l in Ls)
        G = max(2, math.ceil(1.0e9 / gb))
        cp = [[t.clone() if i != 2 else t for i, t in enumerate(l)] for _ in range(G) for l in Ls]
        x = torch.randn(M, K, device="cuda").bfloat16()
        r = X.bench_n([c[0] for c in cp], [c[1] for c in cp], [c[2] for c in cp], [c[3] for c in cp], n_, CV, UNIT,
                      128, x, n_ > 1, 0, max(40, 2 * G))
        del cp
        torch.cuda.empty_cache()
        return r * 1e3, gb / 237e9 * 1e6
    for M in (1, 4, 16):
        rows = []
        for nm, Ls, K in (("q|k|v whole", [q, k, v], 5632), ("q half|k|v", [qh[0], k, v], 5632),
                          ("wo whole", [o], 8192), ("wo half", [oh[0]], 8192)):
            us, fl = cold(Ls, len(Ls), M, K)
            rows.append(f"{nm} {us:6.1f} µs ({us / fl:.2f}× of {fl:5.1f})")
        print(f"decode cold M {M:2d}: " + " · ".join(rows), flush=True)
    print("PASS" if not bad else "FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

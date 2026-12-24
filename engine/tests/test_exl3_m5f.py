#!/usr/bin/env python3
"""test_exl3_m5f.py — the common EXL3 dense library (kernels/exl3, built by tests/bind/exl3d_k.cu) at Mistral 5 Flash's
TP2 shapes, before the pack exists (synthetic trellis words, fixed seeds; one GPU). The library's own test
(test_exl3d.py) holds its kernels bitwise against HY4's and exl3_ref (W' / xh) at Ergo's and DeepSeek-V4.1's shapes;
this one asks only what those do not cover — Flash's shapes (in 1280 / 1536 / 3584 / 5632 / 8192 / 11264, out up to the
131,072-row head half) at the pack's integer widths, in the forms the model calls (layer.cc / mtp.cc):
  a. the shape takes a K split (exl3_split) and every call runs
  b. y (fp32) vs fp64 of the same math at dec M 1 / 8 / 32 and prefill M 300: xh = the library's rotation, W' = its
     reconstruct (both held bitwise to exl3_ref by test_exl3d.py), |Δ| ≤ 2^-20 · Σ|xh·W'| through the output transform
     (test_exl3d.py's rule)
  c. batch invariance, bitwise: dec rows of M 1 and M 8 == those rows of M 32; prefill: P1304's shapes give the dec
     bits, P1308's (in and out ≥ 3072) rows of M 300 == the same rows of M 64 + M 236 calls (the prefill rule)
  d. the model's output windows, bitwise == the contiguous call: GDP q / k / v / z into Y (row 15,360 at 0 / 2560 /
     10240 / 14080), DSA q / k / v into QKV (8704 at 0 / 8192 / 8448), the shared w2 partial into SF (7168 at 0)
  e. exl3_linear_n (P1320, dec kind ≤ 64 rows): the GDP four and the DSA three as one call == their single calls, bitwise
Switches: the model's patches.def defaults (P1300–P1324 as kernels/exl3/exl3.cu sets them).
  python3 engine/tests/test_exl3_m5f.py [--bits 4,5] [--shapes <name,…>]      (node, dev container; ~3–5 min)"""
import argparse
import os
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bits", default="4,5", help="trunk widths to run (the head / indexer shapes run at 6 as well)")
ap.add_argument("--shapes", default="", help="a subset of the names below")
a = ap.parse_args()

# name → (in, out, extra widths) — one TP2 rank (model/load.h, layer.h)
SHAPES = {
    "gdp.wq": (5632, 2560, ()), "gdp.wk": (5632, 7680, ()), "gdp.wv": (5632, 3840, ()), "gdp.wz": (5632, 1280, ()),
    "gdp.wo": (1280, 5632, ()), "dsa.wq": (5632, 8192, ()), "dsa.wk": (5632, 256, ()), "dsa.wv": (5632, 256, ()),
    "dsa.wo": (8192, 5632, ()), "idx.wq_b": (5632, 1024, (6,)), "lat.down": (5632, 1536, ()), "lat.up": (1536, 5632, ()),
    "sh.w1": (5632, 3584, ()), "sh.w2": (3584, 5632, ()), "dense.w1": (5632, 11264, ()), "dense.w2": (11264, 5632, ()),
    "mtp.lin": (5632, 5632, ()), "head": (5632, 131072, (6,)),
}
names = [n for n in (a.shapes.split(",") if a.shapes else SHAPES) if n]
BITS = [int(b) for b in a.bits.split(",") if b]
DEC, PF = 0, 1
HAD = 0.088388347648
dev = "cuda"
FAIL = []

LOG = os.path.join(ext.CACHE, "exl3d-build.log")
try:
    X = ext.load("exl3d", ["tests/bind/exl3d_k.cu"], log=LOG)
except Exception:
    print(open(LOG).read()[-8000:])
    raise
torch.backends.cuda.matmul.allow_tf32 = False
# the model's switches (kernels/exl3/exl3.cu at patches.def's defaults): pdl nocl deep fin pf pair epi w2 pf2 mid mid_fr
# mid_pair mid_tk dk pf3 dk2 dkn dkt pfa
X.set_model([True, True, True, True, True, False, False, True, True, True, True, False, True,
             True, True, True, True, True, True])
X.init()


def gen(tag, k, n, bits):
    g = torch.Generator(device=dev).manual_seed(zlib.crc32(tag.encode()))
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g, device=dev)
    suh = (torch.randn(k, generator=g, device=dev) * 0.5).half()
    svh = (torch.randn(n, generator=g, device=dev) * 0.05).half()
    return tr.to(torch.int16).contiguous(), suh, svh


def same(t1, t2):
    return t1.shape == t2.shape and t1.dtype == t2.dtype and torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))


def check(ok, what):
    if not ok:
        FAIL.append(what)
    return "ok" if ok else "DIFF"


def fwht128(y):  # the unnormalized 128-point Walsh–Hadamard on the last dim's 128-blocks (exl3_ref's order)
    n, s = 128, 1
    shape = y.shape
    y = y.reshape(-1, shape[-1] // n, n)
    while s < n:
        y = y.view(*y.shape[:-1], n // (2 * s), 2, s)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2).reshape(*y.shape[:-3], n)
        s *= 2
    return y.reshape(shape)


gx = torch.Generator(device=dev).manual_seed(19)
XS = {k: torch.randn(300, k, generator=gx, device=dev).bfloat16() for k in sorted({v[0] for v in SHAPES.values()})}

for nm in names:
    k, n, extra = SHAPES[nm]
    for bits in BITS + list(extra):
        tag = f"{nm} K{bits} {k}→{n}"
        W = gen(tag, k, n, bits)
        x = XS[k]
        try:
            S = X.split(k, n)
        except Exception as e:  # (a) qlog::fail of a shape without a split
            print(f"[m5f-exl3] {tag}: no K split ({e})")
            FAIL.append(f"{tag} split")
            continue
        lines = [f"S {S}"]
        cols = min(n, 8192)  # the reference's columns (the head: its first 8192)
        wp = X.reconstruct(W[0][:, :cols // 16].contiguous(), W[1], W[2][:cols].contiguous(), 0)
        ys = {}
        for kind, M in ((DEC, 1), (DEC, 8), (DEC, 32), (PF, 300)):
            xs = x[:M]
            y = X.linear(*W, xs, kind, 0, True, None, 0, 0)
            ys[(kind, M)] = y
            xh = X.rotate(*W, xs)
            ref = fwht128(xh.double() @ wp.double()) * HAD * W[2][:cols].double()
            A = (xh.double().abs() @ wp.double().abs()).view(M, cols // 128, 128).sum(-1, keepdim=True)
            bnd = 2.0 ** -20 * (HAD * W[2][:cols].double().abs() * A.expand(M, cols // 128, 128).reshape(M, cols)
                                + ref.abs())
            q = ((y[:, :cols].double() - ref).abs() / bnd).max().item()
            lines.append(f"{'dec' if kind == DEC else 'pf'} M {M} bound use {q:.3f} "
                         f"{check(q <= 1, f'{tag} error {kind} M {M}')}")
            del A, bnd, ref, xh
        # c. batch invariance
        inv = same(ys[(DEC, 1)], ys[(DEC, 32)][:1]) and same(ys[(DEC, 8)], ys[(DEC, 32)][:8])
        lines.append(f"dec rows ⊂ M 32 {check(inv, f'{tag} dec invariance')}")
        if k >= 3072 and n >= 3072:  # P1308: the prefill rule — rows independent of the call's other rows
            y64 = X.linear(*W, x[:64], PF, 0, True, None, 0, 0)
            y236 = X.linear(*W, x[64:300], PF, 0, True, None, 0, 0)
            ok = same(torch.cat([y64, y236]), ys[(PF, 300)])
            lines.append(f"pf 64 + 236 == 300 {check(ok, f'{tag} pf invariance')}")
        else:  # P1304's tiles: the dec chain's bits
            yd = X.linear(*W, x[:300], DEC, 0, True, None, 0, 0)
            lines.append(f"pf == dec bits {check(same(yd, ys[(PF, 300)]), f'{tag} pf vs dec')}")
        print(f"[m5f-exl3] {tag}: " + " · ".join(lines))
        del wp, ys
        torch.cuda.empty_cache()

# d. the model's output windows (bf16 out, the dec kind at M 8 and the prefill kind at M 300)
WIN = {"Y": (15360, [("gdp.wq", 0), ("gdp.wk", 2560), ("gdp.wv", 10240), ("gdp.wz", 14080)]),
       "QKV": (8704, [("dsa.wq", 0), ("dsa.wk", 8192), ("dsa.wv", 8448)]), "SF": (7168, [("sh.w2", 0)])}
for buf, (ld, mem) in WIN.items():
    res = []
    for nm, off in mem:
        k, n, _ = SHAPES[nm]
        W = gen(f"win {nm}", k, n, BITS[0])
        for kind, M in ((DEC, 8), (PF, 300)):
            ref = X.linear(*W, XS[k][:M], kind, 1, True, None, 0, 0)
            y = X.linear(*W, XS[k][:M], kind, 1, True, None, ld, off)
            res.append(check(same(y[:, off:off + n].contiguous(), ref), f"window {buf} {nm} kind {kind}"))
    print(f"[m5f-exl3] window {buf} (row {ld}): {' '.join(res)}")

# e. exl3_linear_n: the GDP four and the DSA three as one call (dec kind, M 1 / 6 / 16 / 24 / 64)
for grp in (("gdp.wq", "gdp.wk", "gdp.wv", "gdp.wz"), ("dsa.wq", "dsa.wk", "dsa.wv")):
    Ws = [gen(f"n {nm}", *SHAPES[nm][:2], BITS[0]) for nm in grp]
    res = []
    for M in (1, 6, 16, 24, 64):
        x = XS[5632][:M]
        refs = [X.linear(*w, x, DEC, 1, True, None, 0, 0) for w in Ws]
        outs = [torch.full((M, SHAPES[nm][1]), -1e30, device=dev).bfloat16() for nm in grp]
        wsb = X.ws_bytes_n([list(w) for w in Ws], M) + 256
        ws = torch.full((wsb,), 0xFF, dtype=torch.uint8, device=dev)
        took = X.into_n([list(w) for w in Ws], [x] * len(grp), outs, ws)
        res.append(check(took and all(same(o, r) for o, r in zip(outs, refs)), f"linear_n {grp[0]} M {M}")
                   if took else f"M {M} not taken")
    print(f"[m5f-exl3] exl3_linear_n {'+'.join(grp)}: {' '.join(res)}")

print(f"[m5f-exl3] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
sys.exit(1 if FAIL else 0)

#!/usr/bin/env python3
"""test_moe_fitq.py — kernels/moe's FITQ 2.0 experts (moe.h kMoeFq3p5, moe_set_fitq) on a synthetic layer, one GPU, no
checkpoint: 512 experts × (w1 [1536 → N_e], w2 [N_e → 1536]) fq3p5 with random stream words (any words are tiles),
random s_row (fp32), the pack's unit, random signs; widths N_e multiples of 128 — experts 0 … 7 at 256 / 6272 / 384 /
7168 / 3328 / 640 / 5248 / 6528 (the pack's uneven layers, one / odd / even numbers of 128-blocks a rank), the rest
drawn from 256 … 7168 — cut for TP2 as the tensor table cuts them (rank 0 ⌊blocks / 2⌋, rank 1 the rest; w1 streams
rng1, s_row / out_signs rng; w2 streams rng, sign_in rng) and packed on this GPU (the all-reduce as an fp32 add).
Checks (each decides one thing; exit 1 on a failure):
  a. q − c as the kernels decode it (moe_wprime) == an independent decode (fitq2.py decode_q) of the rank slices —
     experts 0 … 7, w1 and w2, both ranks — bitwise
  c. ranks 0 + 1 (prompt chunk 4096) vs an fp64 reference of the whole expert (rotated basis: xh = fp16(H(z·σ_in1)
     ·2^-3.5), g = H(xh Q1 · f1)·2^-3.5·σ_out1, h = ReLU(16 tanh(g/16))², xd = fp16(H(h·σ_in2)·2^-3.5),
     d = H(xd Q2 · f2)·2^-3.5·σ_out2, Σ w·d; f = fl(s_row·unit), Q = q − c): rel L2 a row ≤ 1e-3
  2. dec M 128 == rows 0 … 127 of the prompt chunk (fp32), bitwise; one row alone (dec) == its row of the chunk
  A8 (moe_fitq_a8 on, a scratch made with it): 2. over every row of the chunk (dec calls of 128 rows, both ranks)
     bitwise, and c.'s reference: rel L2 a row (reported; the
     arithmetic itself is test_fitqd.py's bit check of the same quant8 / chain / epilogue order)
  --time (information): experts µs a call (cudaEvent loop, rank 0) at dec M 4 / 16 and prompt chunk 4096 vs the byte
     floor of the distinct experts' bytes (237 GB/s) and the FLOP floor (103 TFLOPS)
  --pf-stages R (information): a prompt chunk of R rows, µs by stage (plan + rot / up / down / combine), A16 and A8;
     --skew routes it from skewed expert weights (the pack's count spread), --ab 'name=0|1,…;…' times A8 patch arms
     and checks each arm's chunk output bitwise == the defaults' (tests/prof_moe_fq8.py: the same with k_fq8's phase
     cycles)
  --ybf (P4845 moe_y_bf16, the official y dtype and finalize): with it off, each call's fp32 y (moe_view) is the down's
     d; with it on (a scratch made with it on: bf16 y) — y == bf16(d) and the chunk out == a host reference of
     FlashInfer's deterministic finalize on bf16(d) (slot 0 an fp32 multiply, then fp32 fma in slot order, one bf16
     rounding; fp32 out: unrounded), bitwise — prompt chunks 2,048 and 8,192 rows (A16 k_fpf, A8 k_fqr), decode M 1 … 32
     (A16 k_gemm_dec_fq + k_comb, + P4936 comb_tail; A8 k_a8), and batch invariance: every dec M's rows == the chunk's,
     the 8,192 chunk's first 2,048 rows == the 2,048 chunk (the checks above run with P4845 off: the base's fp32 y)
  node, dev container:  python3 engine/tests/test_moe_fitq.py --fitq2 <dir with fitq2.py> [--time] [--ybf]"""
import argparse
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fitq2", required=True)
ap.add_argument("--time", action="store_true")
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--pf-stages", type=int, default=0, help="(information) a prompt chunk of this many rows, A16 and A8: "
                "µs a call with the launches cut after the plan + rot / + up / + down / + combine (moe_test_stages)")
ap.add_argument("--skew", action="store_true", help="--pf-stages: routing drawn from skewed expert weights (lognormal "
                "σ 0.8: counts cv ≈ 0.9, as the pack's layers 14 / 60 measured 0.75 / 1.04) instead of uniform")
ap.add_argument("--ab", default="", help="--pf-stages: A8 arms 'name=0|1,…;…' (the patches an arm turns away from their "
                "defaults, put back after it; the defaults' arm first): µs a call each, every arm's chunk output (fp32) "
                "bitwise == the defaults' arm (a check)")
ap.add_argument("--no-a16", action="store_true", help="--pf-stages: the A8 arms only")
ap.add_argument("--ybf", action="store_true", help="P4845 moe_y_bf16's bit checks (docstring)")
a = ap.parse_args()
sys.path.insert(0, a.fitq2)
import fitq2 as F2  # noqa: E402

E, L, TK, N = 512, 1536, 10, 4096
FQ, W, C, UNIT = 0x87, 28, 21.0, 0.14546477794647217
dev = "cuda"
gen = torch.Generator(device=dev).manual_seed(1224)
cg = torch.Generator().manual_seed(1224)
m = ext.load("moe", ["src/kernels/moe/moe.cu", "tests/bind/moe_k.cu", "src/model/patches.cc"], log=a.log)
m.patch("moe_y_bf16", False)  # (the checks a … A8 2. and the stages: the base's fp32 y; --ybf switches P4845)
bad = []


def ok(cond, what):
    print(f"[moe-fitq] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        bad.append(what)


def sgn(n):
    return (torch.randint(0, 2, (n,), generator=cg) * 2 - 1).half().to(dev)


EDGE = [256, 6272, 384, 7168, 3328, 640, 5248, 6528]
NB = torch.cat([torch.tensor(EDGE), torch.randint(2, 57, (E - len(EDGE),), generator=cg) * 128]).int()
NR0 = (NB // 128 // 2) * 128             # rank 0: ⌊blocks / 2⌋
NR = [NR0, NB - NR0]
ST1 = [torch.randint(-2**31, 2**31 - 1, (L // 16, int(NB[e]) // 16, W), dtype=torch.int32, generator=cg).to(dev)
       for e in range(E)]
ST2 = [torch.randint(-2**31, 2**31 - 1, (int(NB[e]) // 16, L // 16, W), dtype=torch.int32, generator=cg).to(dev)
       for e in range(E)]
SR1 = [(torch.rand(int(NB[e]), generator=cg) * 0.3 + 0.1).float().to(dev) for e in range(E)]   # g large: the clamp runs
SR2 = (torch.rand(E, L, generator=cg) * 0.002 + 0.001).float().to(dev)
SO1 = [sgn(int(NB[e])) for e in range(E)]
SI2 = [sgn(int(NB[e])) for e in range(E)]
SI1 = sgn(L).repeat(E, 1).contiguous()   # the layer's one gate_up sign_in, a row an expert
SO2 = torch.stack([sgn(L) for _ in range(E)]).contiguous()
U = torch.full((E,), UNIT, dtype=torch.float32)


def cut(e, r):  # expert e's rank-r slices: (w1 streams, w2 streams, s_row1, sout1, sin2)
    a0 = 0 if r == 0 else int(NR0[e])
    a1 = a0 + int(NR[r][e])
    return (ST1[e][:, a0 // 16:a1 // 16].contiguous(), ST2[e][a0 // 16:a1 // 16].contiguous(), SR1[e][a0:a1],
            SO1[e][a0:a1], SI2[e][a0:a1])


k = torch.full((E,), FQ, dtype=torch.int32)
HE = []
for r in range(2):
    h = m.experts_new(k, k, NR[r].contiguous())
    cs = [cut(e, r) for e in range(E)]
    for e in range(E):
        m.expert_put(h, e, cs[e][0].view(torch.int16), cs[e][1].view(torch.int16))
    m.experts_fitq(h, SI1, torch.cat([c[2] for c in cs]), U, torch.cat([c[3] for c in cs]), torch.cat([c[4] for c in cs]),
                   SR2, U, SO2)
    HE.append(h)
torch.cuda.synchronize()
print(f"[moe-fitq] layer: N_e mean {float(NB.float().mean()):.0f} · {m.experts_bytes(HE[0]) / 2**30:.2f} GiB rank 0",
      flush=True)


def qc(st, Kt, Nt):  # stored streams [Kt][Nt][28] → q − c [16 Kt, 16 Nt] fp32 (row k, column n)
    q = F2.decode_q(st.cpu().to(torch.int64).reshape(-1, W) & 0xFFFFFFFF, "fq3p5")
    return q.reshape(Kt, Nt, 16, 16).permute(0, 3, 1, 2).reshape(16 * Kt, 16 * Nt).float() - C


# ---- a. q − c
ea = []
for r in range(2):
    for e in range(8):
        s1, s2 = cut(e, r)[:2]
        n = int(NR[r][e])
        for down, st, Kt, Nt in ((False, s1, L // 16, n // 16), (True, s2, n // 16, L // 16)):
            got = m.wprime(HE[r], e, down).float().cpu()
            if not torch.equal(got, qc(st, Kt, Nt)):
                ea.append(f"r{r} e{e} {'w2' if down else 'w1'}")
ok(not ea, f"a. q − c == decode_q − c, experts 0 … 7 w1 / w2 both ranks {ea if ea else ''}")

# ---- routing: experts 0 … 7 in the first rows (every edge width), the rest random
Z = torch.randn(N, L, device=dev, generator=gen).bfloat16()
IDS = torch.stack([torch.randperm(E, generator=cg)[:TK] for _ in range(N)]).int()
IDS[:8, 0] = torch.arange(8, dtype=torch.int32)
IDS = IDS.to(dev).contiguous()
WT = (torch.rand(N, TK, device=dev, generator=gen) * 0.3 + 0.05).contiguous()
PF = [m.experts(HE[r], m.scratch_new(N), Z, IDS, WT, False, True) for r in range(2)]
OUT = PF[0] + PF[1]


def hmat():
    h = torch.tensor([[(-1) ** bin(i & j).count("1") for j in range(128)] for i in range(128)], dtype=torch.float64)
    return h / math.sqrt(128)


H = hmat().to(dev)


def had(x):  # H128 per 128-block of the last dim (fp64)
    s = x.shape
    return (x.reshape(-1, s[-1] // 128, 128) @ H).reshape(s)


def ref_row(t):
    z = Z[t].double()
    xh = had(z * SI1[0].double()).float().half().double()   # fp16 operand (fp64 butterflies: a reference, not bits)
    out = torch.zeros(L, dtype=torch.float64, device=dev)
    for j in range(TK):
        e = int(IDS[t, j])
        n = int(NB[e])
        f1 = (SR1[e] * torch.tensor(UNIT, device=dev)).double()
        f2 = (SR2[e] * torch.tensor(UNIT, device=dev)).double()
        g = had((xh @ qc(ST1[e], L // 16, n // 16).double().to(dev)) * f1) * SO1[e].double()
        hh = torch.clamp(16 * torch.tanh(g / 16), min=0) ** 2
        xd = had(hh * SI2[e].double()).float().half().double()
        d = had((xd @ qc(ST2[e], n // 16, L // 16).double().to(dev)) * f2) * SO2[e].double()
        out += float(WT[t, j]) * d
    return out


rows = list(range(8))
REF = {t: ref_row(t) for t in rows}
rel = [float((OUT[t].double() - REF[t]).norm() / REF[t].norm()) for t in rows]
ok(max(rel) <= 1e-3, f"c. ranks 0 + 1 vs fp64 reference, rows 0 … 7 (experts 0 … 7 among them): rel L2 max {max(rel):.2e}")

# ---- 2. dec vs prompt chunk, one row alone
sc = m.scratch_new(N)
d128 = m.experts(HE[0], sc, Z[:128].contiguous(), IDS[:128].contiguous(), WT[:128].contiguous(), True, True)
ok(torch.equal(d128, PF[0][:128]), "2. dec M 128 == rows 0 … 127 of the prompt chunk (fp32), bitwise")
d1 = m.experts(HE[1], sc, Z[5:6].contiguous(), IDS[5:6].contiguous(), WT[5:6].contiguous(), True, True)
ok(torch.equal(d1, PF[1][5:6]), "2. dec row 5 alone (rank 1) == its row of the prompt chunk, bitwise")

m.fitq_a8(True)
sc8 = m.scratch_new(N)
P8 = [m.experts(HE[r], sc8, Z, IDS, WT, False, True) for r in range(2)]
O8 = P8[0] + P8[1]
rel8 = [float((O8[t].double() - REF[t]).norm() / REF[t].norm()) for t in rows]
d8 = [torch.cat([m.experts(HE[r], sc8, Z[i:i + 128].contiguous(), IDS[i:i + 128].contiguous(),
                           WT[i:i + 128].contiguous(), True, True) for i in range(0, N, 128)]) for r in range(2)]
ok(torch.equal(d8[0], P8[0]) and torch.equal(d8[1], P8[1]), f"A8 2. dec M 128 over every row (both ranks) == the "
   f"prompt chunk (fp32), bitwise · rel L2 vs the fp64 A16 reference rows 0 … 7: max {max(rel8):.2e}, median "
   f"{sorted(rel8)[len(rel8) // 2]:.2e}")
m.fitq_a8(False)


def timed(sc_, a8_):
    m.fitq_a8(a8_)
    for M, dec in ((4, True), (16, True), (N, False)):
        z, ids, w = Z[:M].contiguous(), IDS[:M].contiguous(), WT[:M].contiguous()
        for _ in range(3):
            m.experts(HE[0], sc_, z, ids, w, dec, False)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        it = 20 if dec else 3
        ev[0].record()
        for _ in range(it):
            m.experts(HE[0], sc_, z, ids, w, dec, False)
        ev[1].record()
        torch.cuda.synchronize()
        us = ev[0].elapsed_time(ev[1]) / it * 1e3
        used = torch.unique(ids.flatten().long()).cpu()
        nr = NR[0][used].double()
        by = float(((L / 16) * (nr / 16) * W * 4 * 2).sum() + (nr * 4 + L * 4).sum())
        fl = by / 237e9 * 1e6 if dec else 2 * 2 * L * float(NR[0][ids.flatten().long().cpu()].double().sum()) / 103e12 * 1e6
        print(f"[moe-fitq] time {'A8 ' if a8_ else 'A16'} M {M:5d} {'dec' if dec else 'prompt'}: {us:9.1f} µs  floor "
              f"{fl / (2 if a8_ and not dec else 1):9.1f} µs ({us / fl * (2 if a8_ and not dec else 1):.2f}×)", flush=True)
    m.fitq_a8(False)


if a.time:
    timed(sc, False)
    timed(sc8, True)


def staged(R):
    """a prompt chunk of R rows (uniform random routing, or --skew), A16 then A8 (--ab: A8 arms): µs a call for the
    stage masks 3 (plan + rot), 7 (+ up), 15 (+ down), 31 (+ combine) — each stage's share by difference"""
    z = torch.randn(R, L, device=dev, generator=gen).bfloat16()
    if a.skew:
        pe = torch.exp(torch.randn(E, generator=cg, dtype=torch.float64) * 0.8)
        pe = (pe / pe.sum()).to(dev)
        u = torch.rand(R, E, device=dev, generator=gen, dtype=torch.float64).clamp_(1e-12, 1 - 1e-12)
        ids = torch.topk(torch.log(pe)[None] - torch.log(-torch.log(u)), TK, dim=1).indices.int().contiguous()
        del u
    else:
        ids = torch.stack([torch.randperm(E, generator=cg)[:TK] for _ in range(R)]).int().to(dev).contiguous()
    w = (torch.rand(R, TK, device=dev, generator=gen) * 0.3 + 0.05).contiguous()
    c_e = torch.bincount(ids.flatten().long(), minlength=E).cpu()
    print(f"[moe-fitq] stages routing {'skew' if a.skew else 'uniform'}: count mean {float(c_e.double().mean()):.0f}, "
          f"max {int(c_e.max())}, cv {float(c_e.double().std() / c_e.double().mean()):.2f}, < 64: {int((c_e < 64).sum())}",
          flush=True)
    arms = [(False, "")] if not a.no_a16 else []
    arms += [(True, x) for x in ([""] + [y for y in a.ab.split(";") if y] if a.ab else [""])]
    ref = None
    for a8_, arm in arms:
        m.fitq_a8(a8_)
        sets = [(kv.split("=")[0], kv.split("=")[1] == "1") for kv in arm.split(",") if kv]
        for nm_, on in sets:
            m.patch(nm_, on)
        s_ = m.scratch_new(R)
        res = []
        for mask in (3, 7, 15, 31):
            m.stages(mask)
            for _ in range(2):
                m.experts(HE[0], s_, z, ids, w, False, False)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            ev[0].record()
            for _ in range(3):
                m.experts(HE[0], s_, z, ids, w, False, False)
            ev[1].record()
            torch.cuda.synchronize()
            res.append(ev[0].elapsed_time(ev[1]) / 3 * 1e3)
        m.stages(31)
        d = [res[0]] + [res[i] - res[i - 1] for i in range(1, 4)]
        print(f"[moe-fitq] stages {'A8 ' if a8_ else 'A16'}{' [' + arm + ']' if arm else ''} M {R} prompt: total "
              f"{res[3]:9.1f} µs · plan + rot {d[0]:.1f} · up {d[1]:.1f} · down {d[2]:.1f} · combine {d[3]:.1f}", flush=True)
        if os.environ.get("M5F_MOE_PROF"):  # (the profiling build, tests/prof_moe_fq8.py: one call's phase sums)
            m.stages(256 | 31)
            m.experts(HE[0], s_, z, ids, w, False, False)
            m.stages(256 | 31)
            m.stages(31)
        if a8_ and a.ab:
            o = m.experts(HE[0], s_, z, ids, w, False, True)
            if ref is None:
                ref = o
            else:
                dif = (o.double() - ref.double()).norm(dim=1) / ref.double().norm(dim=1).clamp_min(1e-30)
                ok(torch.equal(o, ref), f"--ab [{arm}] M {R} {'skew' if a.skew else 'uniform'}: chunk out (fp32) == the "
                   f"defaults' arm, bitwise ({int((o != ref).sum())} differ; rel L2 a row vs the defaults' max "
                   f"{float(dif.max()):.2e}, median {float(dif.median()):.2e})")
        for nm_, on in sets:
            m.patch(nm_, not on)
        m.scratch_free(s_)
    m.fitq_a8(False)


if a.pf_stages:
    staged(a.pf_stages)


def rn32(x, e):
    """fl32 of the exact value x + e (x fp64, e its exact remainder): x's fp32 rounding, unless x lies on a midpoint of
    two fp32 neighbours and e ≠ 0 — then the side e points to (round to nearest of the exact value, not of x)"""
    r = x.float()
    rd = r.double()
    inf = torch.full_like(r, float("inf"))
    o = torch.where(rd > x, torch.nextafter(r, -inf), torch.nextafter(r, inf)).double()
    tie = (x == (rd + o) * 0.5) & (e != 0)
    return torch.where(tie, torch.where(e > 0, torch.maximum(rd, o), torch.minimum(rd, o)).float(), r)


def fma32(a, b, c):
    """__fmaf_rn(a, b, c) on the host: a·b exact in fp64 (a fp32 × b bf16: 32 bits), then the exact sum by TwoSum"""
    p = a.double() * b.double()
    c = c.double()
    s_ = p + c
    bb = s_ - p
    e = (p - (s_ - bb)) + (c - bb)
    return rn32(s_, e)


def official(y32, ids, w):
    """FlashInfer 0.7.6.post1 blackwell/moe_finalize.py moe_unpermute on y = bf16(d): slot 0 mul.rn.f32, later slots
    fma.rn.f32 in slot order (a masked slot skipped; a masked slot 0 leaves +0) → the fp32 sum (bf16 out: one rounding)"""
    R = ids.shape[0]
    out = torch.empty(R, L, dtype=torch.float32, device=dev)
    for r0 in range(0, R, 1024):
        r1 = min(R, r0 + 1024)
        yb = y32[r0 * TK:r1 * TK].view(r1 - r0, TK, L).bfloat16().float()
        acc = torch.zeros(r1 - r0, L, dtype=torch.float32, device=dev)
        for k in range(TK):
            ok_ = ((ids[r0:r1, k] >= 0) & (ids[r0:r1, k] < E))[:, None]
            wk = w[r0:r1, k:k + 1].expand(-1, L)
            v = (wk.double() * yb[:, k].double()).float() if k == 0 else fma32(wk, yb[:, k], acc)
            acc = torch.where(ok_, v, acc)
        out[r0:r1] = acc
    return out


def ybf_checks():
    def data(R, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        c = torch.Generator().manual_seed(seed)
        z = torch.randn(R, L, device=dev, generator=g).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=c)[:TK] for _ in range(R)]).int().to(dev).contiguous()
        w = (torch.rand(R, TK, device=dev, generator=g) * 0.3 + 0.05).contiguous()
        return z, ids, w

    z8, i8, w8 = data(8192, 1231)
    res = {}
    for a8_ in (False, True):
        m.fitq_a8(a8_)
        tag = "A8" if a8_ else "A16"
        # off: fp32 y = d, the reference's input (a scratch made with P4845 off)
        m.patch("moe_y_bf16", False)
        s0 = m.scratch_new(8192)
        ref = {}
        for R in (2048, 8192):
            z, ids, w = z8[:R].contiguous(), i8[:R].contiguous(), w8[:R].contiguous()
            m.experts(HE[0], s0, z, ids, w, False, True)
            y = m.view(s0, R)[4]
            assert y.dtype == torch.float32
            ref[R] = (y.bfloat16(), official(y, ids, w))
            del y
        m.scratch_free(s0)
        # on: a scratch made with P4845 on (bf16 y)
        m.patch("moe_y_bf16", True)
        s1 = m.scratch_new(8192)
        on = {}
        for R in (2048, 8192):
            z, ids, w = z8[:R].contiguous(), i8[:R].contiguous(), w8[:R].contiguous()
            o32 = m.experts(HE[0], s1, z, ids, w, False, True)
            yv = m.view(s1, R)[4]
            o16 = m.experts(HE[0], s1, z, ids, w, False, False)
            yb, rf = ref[R]
            res[f"{tag} chunk {R}: y == bf16(d)"] = yv.dtype == torch.bfloat16 and torch.equal(yv.view(torch.int16),
                                                                                             yb.view(torch.int16))
            res[f"{tag} chunk {R}: out fp32 == reference"] = torch.equal(o32.view(torch.int32), rf.view(torch.int32))
            res[f"{tag} chunk {R}: out bf16 == bf16(reference)"] = torch.equal(o16.view(torch.int16),
                                                                               rf.bfloat16().view(torch.int16))
            print(f"[moe-fitq] ybf {tag} chunk {R}: out fp32 vs reference "
                  f"{int((o32.view(torch.int32) != rf.view(torch.int32)).sum())} differ", flush=True)
            on[R] = (o32, o16)
            del yv
        res[f"{tag} chunk 8192 rows 0 … 2047 == chunk 2048"] = (torch.equal(on[8192][1][:2048], on[2048][1]) and
                                                                 torch.equal(on[8192][0][:2048], on[2048][0]))
        # dec M 1 … 32 (A16: k_comb, then P4936 comb_tail) == the chunk's rows and the reference's
        arms = [("k_comb", False)] + ([("comb_tail", True)] if not a8_ else [])
        for nm_, cd in arms:
            m.patch("moe_comb_down", cd)
            bad_m = []
            for M in range(1, 33):
                z, ids, w = z8[:M].contiguous(), i8[:M].contiguous(), w8[:M].contiguous()
                o16 = m.experts(HE[0], s1, z, ids, w, True, False)
                o32 = m.experts(HE[0], s1, z, ids, w, True, True)
                if not (torch.equal(o16, on[2048][1][:M]) and torch.equal(o32.view(torch.int32),
                                                                         ref[2048][1][:M].view(torch.int32))):
                    bad_m.append(M)
            res[f"{tag} dec M 1 … 32 ({nm_}) == chunk rows == reference{' ' + str(bad_m) if bad_m else ''}"] = not bad_m
            m.patch("moe_comb_down", False)
        m.scratch_free(s1)
        del on, ref
    m.fitq_a8(False)
    m.patch("moe_y_bf16", False)
    for k_, v in res.items():
        ok(v, f"ybf {k_}")


if a.ybf:
    ybf_checks()
print("[moe-fitq] PASS" if not bad else f"[moe-fitq] FAIL {bad}")
sys.exit(1 if bad else 0)

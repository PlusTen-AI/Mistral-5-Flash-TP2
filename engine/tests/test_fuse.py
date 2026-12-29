#!/usr/bin/env python3
"""test_fuse.py — round 3 item B (fewer launches in the verify step): P4900 moe_route_plan and P4901 moe_router_pair
against their base calls, bit for bit, and what the verify step's small kernels cost inside a CUDA graph — one GPU, no
checkpoint (random inputs at the model's shapes; tests/bind/fuse.cpp: launch-only calls, so Python loops of them are
captured as one graph each).
  bits
    A1  k_route (its body now route_row) == the reference kernel tests/bind/moe_k.cu (ids, w) — random rows, tie rows,
        a NaN row, ±0 rows; M 1 … 128
    A2  moe_route_plan (logits whole) == moe_route + moe_experts' plan (plan_count + plan_place: stages 1): ids, w,
        info, members, items — M 1 … 128, also rows crowding a few experts (items of ≤ 16 split)
    A3  the halves (P4901): moe_route_h and moe_route_plan(lo, hi) == the whole-buffer forms on the concatenation
    A4  the router pair (P4901): lin_forward_f32_pair's two outputs == two lin_forward_f32 calls (halves of a 512 × 5632
        bf16 router with the whole router's K split and the 12-bit copy, as model/load.cc makes them), M 9 … 64
    A5  the combine in the down (P4902): moe_experts' partial with the patch on (twice: the counters reset) == off
        (k_comb) — a layer of random EXL3 K 4 experts at n_e 128 a rank, routed rows (plain and crowded, a left-out
        slot), M 1 … 128
  us (graph µs a call: R calls captured back to back, the graph replayed; median of 3)
    noop             one empty launch (plain / PDL entry): what a removed launch is worth at most
    route+plan       k_route → plan_count → plan_place  vs  k_route_plan                    M 1 / 4 / 16 / 28
    router > 8 rows  2 Lins + 2 copies + k_route  vs  pair + k_route_h  vs  pair + k_route_plan (+ the old plan on the
                     old side) — 8 weight copies cycled (cold, as the step's 36 layers)       M 12 / 16 / 28
    down + combine   the down GEMM + k_comb  vs  the down with the combine in its CTAs (stages 8 | 16)  M 1 / 4 / 16 / 28
    headroom         latent norm, relu2c 3584, DSA kv_store / qnorm / kstore / query, select @8K (score + sel0),
                     merge (both ranks' lists), attn @8K (k_dec + fold), merge_parts          M 1 / 4
  python3 engine/tests/test_fuse.py [--build]     (dev container, one GPU)"""
import functools
import os
import statistics
import sys
import time

import torch

print = functools.partial(print, flush=True)  # noqa: A001
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

T0 = time.time()
SRC = ["tests/bind/fuse_k.cu", "tests/bind/moe_k.cu", "src/kernels/moe/moe.cu",
       "src/kernels/dsa/dsa.cu", "src/kernels/glue/glue.cu", "src/kernels/linear/linear.cu", "src/core/weights.cc",
       "src/core/stage.cc", "src/model/patches.cc"]
F = ext.load("fuse", SRC, log=os.environ.get("FUSE_BUILD_LOG", "/tmp/build-fuse.log"))
print(f"[fuse] built ({time.time() - T0:.0f} s)")
if "--build" in sys.argv:
    sys.exit(0)

dev = "cuda"
torch.manual_seed(0)
FAIL = []
E, TK, LAT, H = 512, 10, 1536, 5632
EMPTY = torch.empty(0, device=dev)


def res(name, ok, msg):
    print(f"[fuse] {'ok  ' if ok else 'FAIL'} {name}: {msg}")
    if not ok:
        FAIL.append(name)


def same(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


def gus(fn, R=50, iters=20):
    """graph µs a call of fn (one call's launches on the current stream): R calls captured, the graph replayed"""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(R):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / (iters * R))
    del g
    return statistics.median(ts)


def once(fn):  # gus's fns take the call index; a plain call takes none
    return lambda i=0: fn(i)


# ======================================================================================================================
# routing: logits with ties, NaN, ±0
# ======================================================================================================================
def logits(M, crowd=False):
    lg = torch.randn(M, E, device=dev) * 2
    if crowd:  # three quarters of the rows on experts 0 … 11 (counts past 16: several items an expert)
        lg[: 3 * M // 4, :12] += 8
    if M > 3:
        lg[1, :20] = 3.0          # 20 equal keys at the top (bias 0 there): the lower ids
        lg[2, 7] = float("nan")   # NaN → +inf: first
        lg[3] = 0.0
        lg[3, ::3] = -0.0         # ±0 keys
    return lg.contiguous()


def check_route():
    bias_r = (torch.randn(E, device=dev) * 0.5).contiguous()
    bias_r[:20] = 0
    bias_z = torch.zeros(E, device=dev)
    worst = []
    for bias, bn in ((bias_r, "bias"), (bias_z, "bias 0")):
        for M in (1, 2, 3, 4, 5, 7, 8, 12, 16, 28, 64, 128):
            lg = logits(M)
            i0, w0 = torch.empty(M, TK, dtype=torch.int32, device=dev), torch.empty(M, TK, device=dev)
            i1, w1 = torch.empty_like(i0), torch.empty_like(w0)
            F.route(lg, E, bias, M, i0, w0)
            F.route_ref(lg, bias, M, i1, w1)
            if not (same(i0, i1) and same(w0, w1)):
                worst.append(f"{bn} M {M}")
    res("A1 k_route == reference", not worst, "24 cases bitwise" if not worst else "DIFFER: " + ", ".join(worst))


def check_plan(he, hs):
    bias = (torch.randn(E, device=dev) * 0.5).contiguous()
    bad, n = [], 0
    for crowd in (False, True):
        for M in (1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 28, 64, 128):
            lg = logits(M, crowd)
            lo, hi = lg[:, :256].contiguous(), lg[:, 256:].contiguous()
            z = torch.zeros(M, LAT, dtype=torch.bfloat16, device=dev)
            part = torch.empty(M, LAT, dtype=torch.bfloat16, device=dev)
            # base: k_route, then the experts' plan (stages 1: the plan launches alone)
            i0, w0 = torch.empty(M, TK, dtype=torch.int32, device=dev), torch.empty(M, TK, device=dev)
            F.route(lg, E, bias, M, i0, w0)
            F.stages(1)
            F.experts(he, hs, z, i0, w0, M, part, False)
            F.stages(31)
            v0 = F.plan_view(hs, M)
            forms = []
            for tag, a, b, ld in (("whole", lg, EMPTY, E), ("halves", lo, hi, 256)):
                i1, w1 = torch.full_like(i0, -7), torch.full_like(w0, -7.0)
                F.route_plan(a, b, ld, bias, M, i1, w1, hs)
                v1 = F.plan_view(hs, M)
                forms.append((tag, i1, w1, v1))
            i2, w2 = torch.full_like(i0, -7), torch.full_like(w0, -7.0)
            F.route_h(lo, hi, 256, bias, M, i2, w2)
            forms.append(("route_h", i2, w2, None))
            for tag, i1, w1, v1 in forms:
                n += 1
                ok = same(i0, i1) and same(w0, w1)
                if v1 is not None:
                    ok = ok and torch.equal(v0[0], v1[0]) and same(v0[1], v1[1]) and same(v0[2], v1[2])
                if not ok:
                    bad.append(f"{tag} M {M}{' crowd' if crowd else ''}")
            if crowd and M == 128:
                print(f"[fuse]   (M 128 crowded: {int(v0[0][0])} items, {int(v0[0][1])} experts, {int(v0[0][2])} pairs)")
    res("A2/A3 route_plan / route_h == route + plan", not bad,
        f"{n} forms bitwise (ids, w, info, members, items)" if not bad else "DIFFER: " + ", ".join(bad))


# ======================================================================================================================
# the router's halves
# ======================================================================================================================
def router_lins(copies):
    W = (torch.randn(E, H) * 0.02).to(torch.bfloat16)
    wb = W.view(torch.uint8).view(E, 2 * H)
    whole = F.lin_make(wb.contiguous(), H, 0, 1)
    split = F.lin_info(whole)[2]
    hs = []
    for _ in range(copies):
        h0 = F.lin_make(wb[:256].contiguous(), H, split, 1)
        h1 = F.lin_make(wb[256:].contiguous(), H, split, 1)
        F.lin_set_dec12(h0, True), F.lin_set_dec12(h1, True)
        hs.append((h0, h1))
    print(f"[fuse]   router: whole {F.lin_info(whole)}, half {F.lin_info(hs[0][0])} (n, k, split, npad, bf16, 12-bit)")
    return hs


def check_pair(hs):
    x = (torch.randn(64, H, device=dev)).to(torch.bfloat16).contiguous()
    bad = []
    h0, h1 = hs[0]
    for M in (9, 12, 16, 20, 24, 28, 32, 48, 64):
        a0, a1 = torch.full((M, 256), -1.0, device=dev), torch.full((M, 256), -1.0, device=dev)
        b0, b1 = torch.full_like(a0, -2.0), torch.full_like(a1, -2.0)
        F.lin_f32(h0, x, a0, M), F.lin_f32(h1, x, a1, M)
        F.lin_pair(h0, h1, x, b0, b1, M)
        if not (same(a0, b0) and same(a1, b1)):
            bad.append(f"M {M}")
    res("A4 router pair == two Lins", not bad, "M 9 … 64 bitwise" if not bad else "DIFFER: " + ", ".join(bad))


# ======================================================================================================================
# graph µs
# ======================================================================================================================
def time_noop():
    a = gus(lambda i=0: F.noop(False))
    b = gus(lambda i=0: F.noop(True))
    print(f"[us] noop: plain {a:.2f} · PDL {b:.2f} µs a launch")
    return a, b


def time_route_plan(he, hs):
    bias = (torch.randn(E, device=dev) * 0.5).contiguous()
    for M in (1, 4, 16, 28):
        lg = logits(M)
        z = torch.zeros(M, LAT, dtype=torch.bfloat16, device=dev)
        part = torch.empty(M, LAT, dtype=torch.bfloat16, device=dev)
        ids, w = torch.empty(M, TK, dtype=torch.int32, device=dev), torch.empty(M, TK, device=dev)
        F.stages(1)

        def old(i=0):
            F.route(lg, E, bias, M, ids, w)
            F.experts(he, hs, z, ids, w, M, part, False)

        def new(i=0):
            F.route_plan(lg, EMPTY, E, bias, M, ids, w, hs)

        def rt(i=0):
            F.route(lg, E, bias, M, ids, w)

        to, tn, tr = gus(old), gus(new), gus(rt)
        F.stages(31)
        print(f"[us] route+plan M {M}: k_route {tr:.2f} · route → count → place {to:.2f} → k_route_plan {tn:.2f} "
              f"(−{to - tn:.2f} µs a MoE layer)")


def time_router(hs, he, sc):
    bias = (torch.randn(E, device=dev) * 0.5).contiguous()
    nc = len(hs)
    for M in (12, 16, 28):
        x = torch.randn(M, H, device=dev).to(torch.bfloat16).contiguous()
        t0, t1 = torch.empty(M, 256, device=dev), torch.empty(M, 256, device=dev)
        RL = torch.empty(M, E, device=dev)
        ids, w = torch.empty(M, TK, dtype=torch.int32, device=dev), torch.empty(M, TK, device=dev)
        z = torch.zeros(M, LAT, dtype=torch.bfloat16, device=dev)
        part = torch.empty(M, LAT, dtype=torch.bfloat16, device=dev)
        rh = RL[:, 256:]

        def old(i=0):
            h0, h1 = hs[i % nc]
            F.lin_f32(h0, x, t0, M), F.lin_f32(h1, x, t1, M)
            F.copy2d(RL, E * 4, t0, 1024, 1024, M), F.copy2d(rh, E * 4, t1, 1024, 1024, M)
            F.route(RL, E, bias, M, ids, w)

        def new(i=0):
            h0, h1 = hs[i % nc]
            F.lin_pair(h0, h1, x, t0, t1, M)
            F.route_h(t0, t1, 256, bias, M, ids, w)

        def old_pl(i=0):
            old(i)
            F.experts(he, sc, z, ids, w, M, part, False)

        def new_pl(i=0):
            h0, h1 = hs[i % nc]
            F.lin_pair(h0, h1, x, t0, t1, M)
            F.route_plan(t0, t1, 256, bias, M, ids, w, sc)

        F.stages(1)
        to, tn, tp0, tp1 = gus(old), gus(new), gus(old_pl), gus(new_pl)
        F.stages(31)
        print(f"[us] router > 8 rows M {M}: 2 Lins + 2 copies + route {to:.2f} → pair + route_h {tn:.2f} (−{to - tn:.2f}) "
              f"· with the plan {tp0:.2f} → pair + route_plan {tp1:.2f} (−{tp0 - tp1:.2f} µs a MoE layer)")


def time_headroom(noop):
    # DSA: one slot, 8192 tokens of context on both ranks' caches (the position split, ranks on this GPU)
    NR, CAP, CTX = 2, 16384, 8192 + 64
    LOC = CAP // NR
    kv = [torch.zeros(LOC, 528, dtype=torch.uint8, device=dev) for _ in range(NR)]
    keys = [torch.zeros(LOC // 64, 8448, dtype=torch.uint8, device=dev) for _ in range(NR)]
    lw = (1 + 0.1 * torch.randn(128, device=dev)).to(torch.bfloat16)
    lb = (0.1 * torch.randn(128, device=dev)).to(torch.bfloat16)
    k = torch.randn(CTX, 256, device=dev).to(torch.bfloat16)
    v = torch.randn(CTX, 256, device=dev).to(torch.bfloat16)
    ik = (torch.randn(CTX, 128, device=dev) * 2).to(torch.bfloat16)
    sl = torch.zeros(CTX, dtype=torch.int32, device=dev)
    ps = torch.arange(CTX, dtype=torch.int32, device=dev)
    for r in range(NR):
        F.kv_store(k, v, sl, ps, kv[r], LOC, r, NR, CTX)
        F.kstore(ik, lw, lb, sl, ps, keys[r], LOC // 64, r, NR, CTX)
    torch.cuda.synchronize()
    qw = (1 + 0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
    qb = (0.1 * torch.randn(H, device=dev)).to(torch.bfloat16)
    nw = (1 + 0.1 * torch.randn(LAT, device=dev)).to(torch.bfloat16)
    rows = []
    for M in (1, 4):
        P0 = 8192
        seqs = torch.tensor([[0, P0, 0, M]], dtype=torch.int32, device=dev)
        mp = P0 + M - 1
        slot = torch.zeros(M, dtype=torch.int32, device=dev)
        pos = torch.arange(P0, P0 + M, dtype=torch.int32, device=dev)
        x = torch.randn(M, H, device=dev).to(torch.bfloat16)
        y = torch.empty_like(x)
        kk, vv, ikk = k[P0:P0 + M].contiguous(), v[P0:P0 + M].contiguous(), ik[P0:P0 + M].contiguous()
        iq = (torch.randn(M, 1024, device=dev) * 2).to(torch.bfloat16)
        hw = (torch.randn(M, 8, device=dev) * 4).to(torch.bfloat16)
        q8 = torch.empty(M, 8, 128, dtype=torch.uint8, device=dev)
        wq = torch.empty(M, 8, device=dev)
        F.query(iq, hw, q8, wq, M)
        ws = torch.empty(F.sel_ws_bytes(M, mp, NR), dtype=torch.uint8, device=dev)
        cand = torch.empty(NR, M, 2048, 2, dtype=torch.int32, device=dev)
        for r in range(NR):
            F.select(q8, wq, seqs, M, mp, keys[r], LOC // 64, r, NR, ws, cand[r])
        idx = torch.empty(M, 2048, dtype=torch.int32, device=dev)
        cnt = torch.empty(M, dtype=torch.int32, device=dev)
        F.merge(cand, NR, seqs, M, idx, cnt)
        q = torch.randn(M, 8192, device=dev).to(torch.bfloat16)
        aws = torch.empty(F.attn_ws_bytes(), dtype=torch.uint8, device=dev)
        part = [torch.empty(M, 8192, device=dev) for _ in range(NR)]
        lse = [torch.empty(M, 32, device=dev) for _ in range(NR)]
        for r in range(NR):
            F.attn(q, idx, cnt, slot, kv[r], LOC, r, NR, aws, part[r], lse[r], M)
        o = torch.empty(M, 8192, dtype=torch.bfloat16, device=dev)
        lat = torch.randn(M, 7168, device=dev).to(torch.bfloat16)
        lo_ = torch.empty(M, LAT, dtype=torch.bfloat16, device=dev)
        hrel = torch.randn(M, 3584, device=dev).to(torch.bfloat16)
        torch.cuda.synchronize()
        print(f"[fuse]   DSA M {M} @{P0}: list counts {cnt.tolist()} (this rank's of 2048)")
        ops = [
            ("latent norm", 1, lambda i=0: F.latent_norm(lat, nw, lo_, M)),
            ("relu2c 3584", 1, lambda i=0: F.relu2c(hrel, hrel, 3584, M)),
            ("dsa.kv", 1, lambda i=0: F.kv_store(kk, vv, slot, pos, kv[0], LOC, 0, NR, M)),
            ("dsa.qn", 1, lambda i=0: F.qnorm(x, qw, qb, y, M)),
            ("dsa.kstore", 1, lambda i=0: F.kstore(ikk, lw, lb, slot, pos, keys[0], LOC // 64, 0, NR, M)),
            ("dsa.query", 1, lambda i=0: F.query(iq, hw, q8, wq, M)),
            ("dsa.sel", 2, lambda i=0: F.select(q8, wq, seqs, M, mp, keys[0], LOC // 64, 0, NR, ws, cand[0])),
            ("dsa.merge", 1, lambda i=0: F.merge(cand, NR, seqs, M, idx, cnt)),
            ("dsa.attn", 2, lambda i=0: F.attn(q, idx, cnt, slot, kv[0], LOC, 0, NR, aws, part[0], lse[0], M)),
            ("dsa.omerge", 1, lambda i=0: F.merge_parts(part[0], lse[0], part[1], lse[1], o, M)),
        ]
        for name, nk, fn in ops:
            t = gus(fn)
            rows.append((name, M, t, nk))
    pl = noop[0]
    print(f"[us] headroom (graph µs a call; launches; above {pl:.2f} µs a plain no-op launch):")
    for name, M, t, nk in rows:
        print(f"[us]   {name:<12} M {M}: {t:6.2f} µs · {nk} launch{'es' if nk > 1 else ''} · above the no-op "
              f"{t - nk * pl:6.2f}")


def comb_layer():
    k2 = torch.full((E,), 8, dtype=torch.int32)
    nh = torch.full((E,), 128, dtype=torch.int32)
    he = F.experts_new(k2, k2, nh)
    for e in range(E):
        t1 = torch.randint(-32768, 32767, (96, 8, 64), dtype=torch.int16, device=dev)
        t2 = torch.randint(-32768, 32767, (8, 96, 64), dtype=torch.int16, device=dev)
        F.expert_put(he, e, t1, t2)

    def sv(*shape):
        x = torch.empty(*shape).uniform_(0.5, 1.5)
        return (x * torch.sign(torch.randn(*shape))).half()

    F.experts_vectors(he, sv(E, LAT), sv(E * 128), sv(E * 128), sv(E, LAT))
    torch.cuda.synchronize()
    return he


def routed(M, crowd, bias):
    lg = logits(M, crowd)
    ids, w = torch.empty(M, TK, dtype=torch.int32, device=dev), torch.empty(M, TK, device=dev)
    F.route(lg, E, bias, M, ids, w)
    if M >= 4:
        ids[0, 3] = -1  # a left-out slot (no output for it: 9 slots in that row's sum)
    return ids, w


def check_comb(he, hs):
    bias = (torch.randn(E, device=dev) * 0.5).contiguous()
    bad, n = [], 0
    for crowd in (False, True):
        for M in (1, 2, 3, 4, 8, 16, 28, 64, 128):
            ids, w = routed(M, crowd, bias)
            z = (torch.randn(M, LAT, device=dev) * 2).to(torch.bfloat16)
            p0 = torch.full((M, LAT), 7.0, device=dev).to(torch.bfloat16)
            p1, p2 = p0.clone(), p0.clone()
            F.patch_set("moe_comb_down", False)
            F.experts(he, hs, z, ids, w, M, p0, False)
            F.patch_set("moe_comb_down", True)
            F.experts(he, hs, z, ids, w, M, p1, False)
            F.experts(he, hs, z, ids, w, M, p2, False)
            F.patch_set("moe_comb_down", False)
            n += 1
            fin = bool(torch.isfinite(p0.float()).all())
            if not (same(p0.view(torch.int16), p1.view(torch.int16)) and same(p0.view(torch.int16), p2.view(torch.int16))):
                bad.append(f"M {M}{' crowd' if crowd else ''}")
            if M == 16 and not crowd:
                print(f"[fuse]   (comb M 16: partial |max| {float(p0.float().abs().max()):.3g}, finite {fin})")
    res("A5 combine in the down == k_comb", not bad, f"{n} calls × 2 bitwise" if not bad else "DIFFER: " + ", ".join(bad))


def time_comb(he, hs):
    bias = (torch.randn(E, device=dev) * 0.5).contiguous()
    for M in (1, 4, 16, 28):
        ids, w = routed(M, False, bias)
        z = (torch.randn(M, LAT, device=dev) * 2).to(torch.bfloat16)
        part = torch.empty(M, LAT, dtype=torch.bfloat16, device=dev)
        F.experts(he, hs, z, ids, w, M, part, False)  # (the plan and the down's operand rows, stages 31)
        F.stages(24)
        F.patch_set("moe_comb_down", False)
        to = gus(lambda i=0: F.experts(he, hs, z, ids, w, M, part, False))
        F.patch_set("moe_comb_down", True)
        tn = gus(lambda i=0: F.experts(he, hs, z, ids, w, M, part, False))
        F.patch_set("moe_comb_down", False)
        F.stages(31)
        print(f"[us] down + combine M {M}: down + k_comb {to:.2f} → the combine in the down {tn:.2f} "
              f"(−{to - tn:.2f} µs a MoE layer; down at n_e 128)")


def main():
    # a layer of 512 experts at n_e 128 (one 128-block a rank: the plan's launches only — stages 1 — read nothing else)
    k2 = torch.full((E,), 8, dtype=torch.int32)
    nh = torch.full((E,), 128, dtype=torch.int32)
    he = F.experts_new(k2, k2, nh)
    hs = F.scratch_new(128)
    check_route()
    check_plan(he, hs)
    rl = router_lins(8)
    check_pair(rl)
    hc = comb_layer()
    check_comb(hc, hs)
    noop = time_noop()
    time_route_plan(he, hs)
    time_router(rl, he, hs)
    time_comb(hc, hs)
    time_headroom(noop)
    F.lin_free_all()
    F.scratch_free(hs)
    F.experts_free(he)
    F.experts_free(hc)
    print(f"[fuse] {'PASS' if not FAIL else 'FAIL'} bits{'' if not FAIL else ': ' + ', '.join(FAIL)} "
          f"({time.time() - T0:.0f} s)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

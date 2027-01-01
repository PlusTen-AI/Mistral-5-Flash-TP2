#!/usr/bin/env python3
"""test_dsa.py — kernels/dsa (the DSA mixer core: indexer, top-2048, FP8 rows, sparse MQA, TP2 merge) against the fork's
own arithmetic, one GPU, random inputs of the model's shapes (no checkpoint). The reference is Mistral's Triton code
(fork_dsa.py, verbatim) where the fork has a kernel, and float64 torch of the fork's formula where it has none (the
DeepGEMM logits, the exact softmax).

  A  writers, bit for bit vs the fork's Triton kernels: the 528-byte KV rows (_write_fp8_rows_kernel), the 132-byte
     index keys (_fused_indexer_k_norm_cache_kernel; ours in MMA byte order), the q8 / head weights
     (_fused_indexer_q_quant_scale_kernel); 4096 tokens with edge rows (all zero, amax 448·2^k exactly, tiny, huge).
     The query LayerNorm₅₆₃₂ vs float64: ≤ one bf16 ulp of its terms (the order is free; torch's shown).
  Shapes: Mistral 5 Flash — 32 query heads × 256 (k_dec / k_pf: two 16-head groups a CTA; k_pfr: a launch a 16-head
  half), 8 indexer heads × 128 (weights scale 128^-½ · 8^-½), hidden 5632.
  B  one context per slot (4 slots, 2 ranks, position split, the longest 131,076 tokens) and four steps:
       dec4   decode / verify M 4 (one sequence at 128K)
       dec16  M 16 (4 sequences: 128K, 70K, 3K, 500 — the last two dense)
       pf8k   prefill chunk of 8192 rows from position 0 (front rows dense, then top 2048 of ≤ 8K)
       pf128k prefill chunk of 1024 rows at 130,048 (the sampled path)
     per step: scores (both ranks) vs float64 of s_k·Σ_h w_h·relu(q8·k8) (|err| ≤ 1e-5 · s_k·Σ_h |w_h|·(|q8_h|·|k8|): fp32 sums' bound); the merged
     list = the rule on our own scores exactly (top 2048 by score, then the lower token; every token for t < 2048);
     every select path (auto, dense, sampled, prefix) the same lists; vs the float64 scores only near-ties differ
     (|ref − ref's 2048th| ≤ 2 tol); the attention (both ranks' fp32 partials merged; dec16 also bf16 partials; dec4
     also nrank 1) vs float64 softmax of the same rows: max / mean |err| ≤ 2 × / 1.5 × the fork kernel's own (FP8
     decode kernel for decode, the bf16 workspace kernel for prefill; the fork's grid (rows, 32 / BLOCK_H 16)).
  LC (--lc: only this) the prefill sampled bound's forms on lanes of 2048 rows at 63,488 and 129,024 (one slot of
     131,076 tokens): P2110 idx_sample_once, P2113 idx_pf_hist, P2972 idx_pf_st and fixed strides (M5F_IDX_ST) — each
     rank's list = the dense path's, entry for entry; µs a call (median of 5, rank 0, the engine's 512 MiB workspace)
     and its synchronized stages (idx.sample / idx.t0 / idx.cands / idx.csel). (Nano's P2973 idx_score_rp is not built
     for 8 indexer heads.)
  TIGHT (--tight: only this) P2126 idx_tight against the sampled path it replaces (P2110 / P2113 / P2972 / P2975 as set)
     and the dense path, on one slot of 264,193 tokens (and one of 20,000): the position split's lanes (2 ranks, 2048
     rows) at 8,192 (path 1 forced), 122,880, 129,024 and 262,144; P1448's form (nrank 1 over every key, each rank
     its half of a 2048-row lane) at 8,192 and 122,880; two sequences in one call; the fallback forced (T0 rank 1:
     every long row rescored by k_rowfix8; rank 2^30: T0 0, every entry a candidate) — each rank's CAND and the merged
     IDX / CNT bitwise; µs of both forms (median of 5, rank 0, the engine's 512 MiB workspace) and their stages.
     P2127 idx_score_hs (common idxsel/score8h.cuh k_score8h for the pilot and candidate passes) the same way on every
     case and arm (its lists = P2126's = the sampled path's = the dense path's), its fp32 scores (mode 0) against
     k_score's base bit for bit over every (row, local entry) of each case's lists, and its µs beside the two
  RCP (--rcp: dec16 and pf8k only, then this) P4867 dsa_rcp against FlashMLA's own expressions built as the fork
     builds them (bind/flashmla_ref_k.cu, --use_fast_math): the output scale o · __fdividef(1, l) == MqaPol's
     o · rcp(l) bitwise on every fp32 l in [1, 2^16) (random o; the old IEEE o / l: the values that differ), the
     rank merge's (Σ w p) · (1.0f / den) == k_merge's lse_mix<2, true> bitwise on both steps' partials; the
     attention's partials and merged o with the patch off vs on: the elements that differ
  python3 engine/tests/test_dsa.py [--lc | --tight | --rcp]     (dev container, one GPU)"""
import functools
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

print = functools.partial(print, flush=True)  # noqa: A001
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import fork_dsa as fk  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
T0 = time.time()
m = ext.load("dsa", ["src/kernels/dsa/dsa.cu", "src/model/patches.cc", "src/core/stage.cc"],
           log=os.environ.get("DSA_BUILD_LOG"))
print(f"[dsa] built ({time.time() - T0:.0f} s)")
FAIL = []
NR, TOP, H, D, IH, ID, HID = 2, 2048, 32, 256, 8, 128, 5632
WS = float(128 ** -0.5 * 8 ** -0.5)  # the fork's weights_scale (indexer.py:625), as its launcher passes it
HG = H // 16                         # the fork's MQA kernels: BLOCK_H 16 heads a program (grid axis 1)


def res(name, ok, msg):
    print(f"[dsa] {'ok  ' if ok else 'FAIL'} {name}: {msg}")
    if not ok:
        FAIL.append(name)


def bf16r(n, k, scale=1.0):
    return (torch.randn(n, k, device=dev) * scale).to(torch.bfloat16)


def edge_rows(x):  # rows 0 … 3 of a [N, K] bf16 tensor: zeros, amax 448·2^-8 = 1.75, tiny, huge
    x[0] = 0
    x[1] = (torch.rand_like(x[1].float()) * 1.7).to(x.dtype)
    x[1, 5] = 1.75
    x[2] = (torch.randn_like(x[2].float()) * 1e-30).to(x.dtype)
    x[3] = (torch.randn_like(x[3].float()) * 1e30).to(x.dtype)
    return x


# MMA byte order (kernels/idxsel/kwrite.cuh pos_of): natural dim d sits at byte POS[d]
def pos_of(d):
    kk, h, r = d >> 5, (d >> 4) & 1, d & 15
    return 32 * ((r & 7) >> 1) + 8 * kk + 4 * h + ((r & 1) | ((r >> 3) << 1))


POS = torch.tensor([pos_of(d) for d in range(128)], device=dev)
assert sorted(POS.tolist()) == list(range(128))


def keys_nat(blocks):  # [nb, 8448] uint8 (ours) → codes [nb·64, 128] natural order, scales [nb·64] fp32
    nb = blocks.shape[0]
    codes = blocks[:, :64 * 128].reshape(nb * 64, 128)[:, POS]
    sc = blocks[:, 64 * 128:].contiguous().view(torch.float32).reshape(nb * 64)
    return codes, sc


def e4m3(codes):  # uint8 codes → float values
    return codes.view(torch.float8_e4m3fn).float()


# ======================================================================================================================
# A: writers
# ======================================================================================================================
def case_a():
    N = 4096
    k, v, ik = edge_rows(bf16r(N, D)), bf16r(N, D, 3.0), edge_rows(bf16r(N, ID, 2.0))
    k[4:] *= torch.exp(torch.empty(N - 4, 1, device=dev).uniform_(-6, 6)).to(torch.bfloat16)
    slot0 = torch.zeros(N, dtype=torch.int32, device=dev)
    pos = torch.arange(N, dtype=torch.int32, device=dev)
    # KV rows
    ours = torch.zeros(N, 528, dtype=torch.uint8, device=dev)
    m.kv_store(k, v, slot0, pos, ours, N, 0, 1)
    ref = torch.zeros(N // 64, 64, 528, dtype=torch.uint8, device=dev)
    fk._write_fp8_rows_kernel[(N,)](k, v, k.stride(0), v.stride(0), ref, ref.stride(0), pos.long(), ref.shape[1], 0.0,
                                    HEAD_SIZE=256, GROUP=128, ROW_BYTES=528, num_warps=1)
    nd = int((ours != ref.view(N, 528)).any(1).sum())
    res("A kv rows", nd == 0, f"{N} rows, {nd} differ (bytes vs _write_fp8_rows_kernel)")
    # index keys
    w = (1 + 0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    b = (0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    kb = torch.zeros(N // 64, 8448, dtype=torch.uint8, device=dev)
    m.kstore(ik, w, b, slot0, pos, kb, N // 64, 0, 1)
    rc = torch.zeros(N // 64, 64, 132, dtype=torch.uint8, device=dev)
    fk._fused_indexer_k_norm_cache_kernel[(N,)](
        ik, ik.stride(0), w, b, 1e-6, pos.long(), N, rc.view(torch.float8_e4m3fn), rc.view(torch.float32), 64,
        rc.stride(0), 0.0, INDEX_K_DIM=128, INDEX_K_BLOCK_SIZE=128, INDEXER_CACHE_MX_SCALE=False, FP8_MAX=448.0,
        USE_FNUZ=False, num_warps=1)
    rflat = rc.view(N // 64, 8448)
    codes, sc = keys_nat(kb)
    rcodes = rflat[:, :8192].reshape(N, 128)
    rsc = rflat[:, 8192:].contiguous().view(torch.float32).reshape(N)
    nd = int(((codes != rcodes).any(1) | (sc.view(torch.int32) != rsc.view(torch.int32))).sum())
    res("A index keys", nd == 0, f"{N} keys, {nd} differ (codes + scale vs _fused_indexer_k_norm_cache_kernel)")
    # queries
    M = 1024
    iq = edge_rows(bf16r(M, IH * ID, 2.0))
    hw = bf16r(M, IH, 4.0)
    q8, wq = m.query(iq, hw)
    rq = torch.empty(M, IH, ID, dtype=torch.float8_e4m3fn, device=dev)
    rw = torch.empty(M, IH, dtype=torch.float32, device=dev)
    q3 = iq.view(M, IH, ID)
    fk._fused_indexer_q_quant_scale_kernel[(M, IH)](
        q3, q3.stride(0), q3.stride(1), hw, hw.stride(0), rq, rq.stride(0), rq.stride(1), rw, rw.stride(0), q3, 0, WS,
        0.0, N_HEADS=IH, HEAD_DIM=128, HEAD_BLOCK_SIZE=128, FP8_MIN=-448.0, FP8_MAX=448.0, CLEAR_TOPK=False,
        TOPK_TOKENS=1, TOPK_CLEAR_BLOCK_SIZE=256, num_warps=1)
    nq = int((q8[:, :, POS] != rq.view(torch.uint8)).any(2).sum())
    nw = int((wq.view(torch.int32) != rw.view(torch.int32)).sum())
    res("A queries", nq == 0 and nw == 0, f"{M}×{IH}: {nq} q8 rows, {nw} weights differ (vs _fused_indexer_q_quant_scale_kernel)")
    # the query LayerNorm
    x = bf16r(M, HID, 3.0) + bf16r(1, HID, 2.0)
    lw, lb = bf16r(1, HID, 0.3)[0] + 1, bf16r(1, HID, 0.1)[0]
    y = m.qnorm(x, lw.contiguous(), lb.contiguous())
    yr = F.layer_norm(x, (HID,), lw, lb, 1e-6)
    xd = x.double()
    mu, var = xd.mean(1, keepdim=True), xd.var(1, unbiased=False, keepdim=True)
    t1 = (xd - mu) / torch.sqrt(var + 1e-6) * lw.double()
    y64 = t1 + lb.double()
    u = 2.0 ** -8 * (t1.abs() + lb.double().abs()) + 1e-30  # one bf16 ulp of the terms (the order is free)
    eo, et = float(((y.double() - y64).abs() / u).max()), float(((yr.double() - y64).abs() / u).max())
    same = float((y.view(torch.int16) == yr.view(torch.int16)).float().mean())
    res("A qnorm", eo <= 1.0, f"vs float64: max err {eo:.3f} bf16 ulp of its terms (torch F.layer_norm {et:.3f}); "
        f"{same:.4%} equal to torch's")


# ======================================================================================================================
# B: steps over a context
# ======================================================================================================================
S, CAP = 4, 135168              # slots, tokens a slot can hold
LOC = CAP // NR                 # this rank's rows a slot
CTX = [131076, 70004, 3004, 8192]  # tokens written per slot (≥ every row's position + 1)


def glob_of(lg, r):  # local index → token (256-token pages, 2 ranks)
    return (((lg >> 8) * NR + r) << 8) | (lg & 255)


def build():
    kv = [torch.zeros(S * LOC, 528, dtype=torch.uint8, device=dev) for _ in range(NR)]
    keys = [torch.zeros(S * LOC // 64, 8448, dtype=torch.uint8, device=dev) for _ in range(NR)]
    G = torch.zeros(S * CAP, 528, dtype=torch.uint8, device=dev)      # nrank 1: every token (the fork's view)
    KG = torch.zeros(S * CAP // 64, 8448, dtype=torch.uint8, device=dev)
    w = (1 + 0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    b = (0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    for s, n in enumerate(CTX):
        for a in range(0, n, 16384):
            c = min(16384, n - a)
            k, v, ik = bf16r(c, D), bf16r(c, D), bf16r(c, ID, 2.0)
            sl = torch.full((c,), s, dtype=torch.int32, device=dev)
            ps = torch.arange(a, a + c, dtype=torch.int32, device=dev)
            for r in range(NR):
                m.kv_store(k, v, sl, ps, kv[r], LOC, r, NR)
                m.kstore(ik, w, b, sl, ps, keys[r], LOC // 64, r, NR)
            m.kv_store(k, v, sl, ps, G, CAP, 0, 1)
            m.kstore(ik, w, b, sl, ps, KG, CAP // 64, 0, 1)
    codes, sc = keys_nat(KG)
    kval = e4m3(codes).double().view(S, CAP, ID)  # dequant once (float64 reference)
    Gb = torch.empty(S * CAP, 1, 512, dtype=torch.bfloat16, device=dev)  # exact bf16 [K | V] (the fork's gather)
    rows = torch.arange(S * CAP, dtype=torch.int32, device=dev)
    Gv = G.view(S * CAP, 1, 528)
    fk._gather_mqa_fp8_rows_kernel[(S * CAP,)](Gv.view(torch.float8_e4m3fn), Gv, Gv.stride(0), Gv.shape[0], rows,
                                              S * CAP, Gb, Gb.stride(0), GROUP_SIZE=128, num_warps=2)
    return kv, keys, G, Gb, kval, sc.double().view(S, CAP)


def row_list(seqs):  # (slot, position) of each row
    out = []
    for sl, p0, r0, n in seqs:
        out += [(sl, p0 + i) for i in range(n)]
    return out


def step(name, seqs, prefill, C):
    kv, keys, G, Gb, kval, ksc = C
    M = sum(x[3] for x in seqs)
    rows = row_list(seqs)
    max_pos = max(p for _, p in rows)
    sq = torch.tensor(seqs, dtype=torch.int32, device=dev)
    iq, hw = bf16r(M, IH * ID, 2.0), bf16r(M, IH, 4.0)
    q8, wq = m.query(iq, hw)
    qv = e4m3(q8[:, :, POS]).double()  # [M, 4, 128] natural order
    slots = torch.tensor([s for s, _ in rows], device=dev)
    posv = torch.tensor([p for _, p in rows], device=dev)
    # ---- scores
    W = max_pos + 1
    Lg = torch.full((M, W), float("nan"), device=dev)
    for r in range(NR):
        L = m.score(q8, wq, sq, max_pos, keys[r], LOC // 64, r, NR)
        lg = torch.arange(L.shape[1], device=dev)
        g = glob_of(lg, r)
        ok = g < W
        Lg[:, g[ok]] = L[:, lg[ok]]
    dense = posv + 1 <= TOP
    worst, nbad = 0.0, 0
    ref_rows = {}
    for a in range(0, M, 64):
        idx = [i for i in range(a, min(M, a + 64)) if not bool(dense[i])]
        if not idx:
            continue
        for i in idx:
            t = int(posv[i])
            kk = kval[int(slots[i]), :t + 1]                       # [t+1, 128]
            d = torch.relu(qv[i] @ kk.T)                           # [8, t+1]
            ad = qv[i].abs() @ kk.abs().T                         # Σ |q8·k8| a head: the fp32 sums' error bound
            wv = wq[i].double()
            ref = (wv[:, None] * d).sum(0) * ksc[int(slots[i]), :t + 1]
            tol = 1e-5 * (wv.abs()[:, None] * ad).sum(0) * ksc[int(slots[i]), :t + 1] + 1e-30
            err = (Lg[i, :t + 1].double() - ref).abs()
            nbad += int((err > tol).sum()) + int(torch.isnan(Lg[i, :t + 1]).sum())
            worst = max(worst, float((err / tol).max()))
            ref_rows[i] = (ref, tol)
    res(f"B {name} scores", nbad == 0, f"{M} rows (dense {int(dense.sum())}): {nbad} entries off, worst err/tol {worst:.3f}")
    # ---- lists: every path the same, = the rule on our scores
    lists = {}
    for path in (-1, 0, 1, 2):
        cand = torch.stack([m.select(q8, wq, sq, max_pos, prefill, keys[r], LOC // 64, r, NR, path, min(M, 512))
                            for r in range(NR)])
        lists[path] = m.merge(cand, sq, M)
        if path == -1:
            cand_auto = cand
    same = all(torch.equal(lists[p][0], lists[-1][0]) and torch.equal(lists[p][1], lists[-1][1]) for p in (0, 1, 2))
    res(f"B {name} paths", same, "auto / dense / sampled / prefix lists " + ("identical" if same else "DIFFER"))
    idx, cnt = lists[-1]
    nbad, near, diffrows = 0, 0, 0
    for i in range(M):
        t = int(posv[i])
        n = min(TOP, t + 1)
        if t + 1 <= TOP:
            exp = torch.arange(t + 1, device=dev)
        else:
            key = Lg[i, :t + 1] + 0.0  # −0 as +0
            o = torch.sort(key, descending=True, stable=True).indices[:TOP]
            exp = torch.sort(o).values
            ref, tol = ref_rows[i]
            ro = torch.sort(ref, descending=True, stable=True).indices
            kth = ref[ro[TOP - 1]]
            sa, sb = set(exp.tolist()), set(ro[:TOP].tolist())
            dif = list(sa ^ sb)
            if dif:
                diffrows += 1
                dt = torch.tensor(dif, device=dev)
                if bool(((ref[dt] - kth).abs() > 2 * tol[dt]).any()):
                    nbad += 1
                near += len(dif) // 2
        ok = int(cnt[i]) == n and torch.equal(idx[i, :n], exp.int()) and bool((idx[i, n:] == -1).all())
        nbad += not ok
    res(f"B {name} lists", nbad == 0,
        f"{M} rows exact by the rule on our scores; vs float64 scores {diffrows} rows swap {near} near-tie tokens")
    # ---- attention
    q = bf16r(M, H * D)
    sl32 = slots.int()

    def ours(part_bf16):
        P = [m.attn(q, idx, cnt, sl32, kv[r], LOC, r, NR, prefill, part_bf16) for r in range(NR)]
        return m.merge_parts(P[0][0], P[0][1], P[1][0], P[1][1], 0, H)

    gi = torch.where(idx >= 0, idx + (sl32 * CAP)[:, None], torch.full_like(idx, -1)).view(M, 1, TOP).contiguous()
    fo = torch.empty(M, H, D, dtype=torch.bfloat16, device=dev)
    ml = torch.empty(M, H, device=dev)
    ls = torch.empty(M, H, device=dev)
    q3 = q.view(M, H, D)
    sm = float(0.0625) * fk.LOG2E
    if prefill:  # the fork's prefill: exact bf16 rows, the bf16 kernel
        fk._sparse_mqa_bf16_final_kernel[(M, HG)](
            q3, Gb, gi, cnt, fo, ml, ls, Gb.shape[0], H, TOP, q3.stride(0), q3.stride(1), Gb.stride(0), gi.stride(0),
            fo.stride(0), fo.stride(1), ls.stride(0), ls.stride(1), sm, BLOCK_H=16, BLOCK_N=64, HEAD_DIM=256,
            HAS_TOPK_LENGTH=True, LOGE2_VAL=fk.LOGE2, num_warps=4, num_stages=2)
    else:  # decode: the FP8 kernel on the 528-byte rows
        Gv = G.view(-1, 1, 528)
        fk._sparse_mqa_fp8_final_kernel[(M, HG)](
            q3, Gv.view(torch.float8_e4m3fn), Gv, gi, cnt, fo, ml, ls, Gv.shape[0], H, TOP, q3.stride(0), q3.stride(1),
            Gv.stride(0), gi.stride(0), fo.stride(0), fo.stride(1), ls.stride(0), ls.stride(1), sm, BLOCK_H=16,
            BLOCK_N=64, GROUP_SIZE=128, HAS_TOPK_LENGTH=True, LOGE2_VAL=fk.LOGE2, num_warps=4, num_stages=2)
    o64 = torch.empty(M, H, D, dtype=torch.float64, device=dev)
    for a in range(0, M, 32):
        b = min(M, a + 32)
        for i in range(a, b):
            n = int(cnt[i])
            rws = Gb[gi[i, 0, :n].long(), 0].double()  # [n, 512]
            s_ = (q3[i].double() @ rws[:, :D].T) / 16.0
            o64[i] = torch.softmax(s_, -1) @ rws[:, D:]
    ef = (fo.double() - o64).abs()
    if RCP:
        rcp_step(name, q, idx, cnt, sl32, kv, prefill, M)
    forms = [("fp32 partials", ours(False))]
    if name == "dec16":
        forms.append(("bf16 partials", ours(True)))
    if name == "dec4":
        o1, _ = m.attn(q, torch.where(idx >= 0, idx + 0, idx), cnt, sl32, G, CAP, 0, 1, prefill, False)
        forms.append(("nrank 1", o1))
    for tag, o in forms:
        eo = (o.view(M, H, D).double() - o64).abs()
        ok = float(eo.max()) <= 2 * float(ef.max()) + 1e-6 and float(eo.mean()) <= 1.5 * float(ef.mean()) + 1e-9
        res(f"B {name} attn {tag}", ok, f"|ours − f64| max {float(eo.max()):.3e} mean {float(eo.mean()):.3e} · fork's "
            f"{'bf16' if prefill else 'FP8'} kernel max {float(ef.max()):.3e} mean {float(ef.mean()):.3e}")
    if prefill:
        pf_units(name, sq, M, cand_auto, idx, cnt, q, sl32, kv)


# ======================================================================================================================
# U3 (S5 speed unit dsa): P2970 dsa_pfm (k_pfr vs k_pf, bits + µs) and P2971 dsa_thr (the threshold exchange vs
# the lists' merge: the same tokens a rank, bits + µs), prefill steps only. µs: median of 5 after one warm call, rank 0.
# ======================================================================================================================
def timed(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return sorted(ts)[len(ts) // 2]


def pf_units(name, sq, M, cand, idx, cnt, q, sl32, kv):
    ROW, SORT, REC, FX2, FX, WIN, WX2, WX = m.thr_layout()
    # ---- P2971: both ranks on this GPU, the exchanges as copies
    xs = [torch.zeros(M, ROW, dtype=torch.uint8, device=dev) for _ in range(NR)]
    for r in range(NR):
        m.thr_fence(cand[r], xs[r])
    for r in range(NR):
        for r2 in range(NR):
            xs[r][:, FX2 + r2 * REC:FX2 + (r2 + 1) * REC] = xs[r2][:, FX:FX + REC]
    for r in range(NR):
        m.thr_window(cand[r], xs[r], r)
    for r in range(NR):
        for r2 in range(NR):
            xs[r][:, WX2 + r2 * WIN:WX2 + (r2 + 1) * WIN] = xs[r2][:, WX:WX + WIN]
    picks = [m.thr_pick(cand[r], xs[r], sq, r) for r in range(NR)]
    own = ((idx >> 8) % NR)
    nbad = 0
    for r in range(NR):
        sel = (idx >= 0) & (own == r)
        exp = torch.sort(torch.where(sel, idx, torch.full_like(idx, 2 ** 31 - 1)), dim=1).values
        ecnt = sel.sum(1).int()
        ir, cr = picks[r]
        pos = torch.arange(idx.shape[1], device=dev)[None, :] < ecnt[:, None]
        bad = (cr != ecnt) | ((ir != exp) & pos).any(1)
        nbad += int(bad.sum())
    res(f"U3 {name} thr lists", nbad == 0, f"{M} rows × {NR} ranks: {nbad} differ from idx_merge's tokens of the rank")
    t_merge = timed(lambda: m.merge(cand, sq, M))
    t_f = timed(lambda: m.thr_fence(cand[0], xs[0]))
    t_w = timed(lambda: m.thr_window(cand[0], xs[0], 0))
    t_p = timed(lambda: m.thr_pick(cand[0], xs[0], sq, 0))
    print(f"[dsa] U3 {name} µs: idx_merge {t_merge:.1f} | thr fence {t_f:.1f} + window {t_w:.1f} + pick {t_p:.1f} = "
          f"{t_f + t_w + t_p:.1f}")
    # ---- P2970: k_pfr against k_pf (global lists), and on this rank's own lists
    def run(r, form, li=idx, lc=cnt):
        m.pf_form(form)
        o = m.attn(q, li, lc, sl32, kv[r], LOC, r, NR, True, False)
        m.pf_form(-1)
        return o
    FORMS = [int(x) for x in os.environ.get("DSA_FORMS", "1").split(",") if x]
    ok, msgs = True, []
    for r in range(NR):
        ref = run(r, 0)
        for form in FORMS:
            for tag, li, lc in (("global", idx, cnt), ("own", picks[r][0], picks[r][1])):
                o = run(r, form, li, lc)
                same = torch.equal(o[0].view(torch.int32), ref[0].view(torch.int32)) and \
                    torch.equal(o[1].view(torch.int32), ref[1].view(torch.int32))
                ok &= same
                if not same:
                    msgs.append(f"rank {r} form {form} {tag} lists differs")
    res(f"U3 {name} attn forms", ok, f"forms {FORMS} (global lists, own lists) = k_pf bit for bit"
        if ok else "; ".join(msgs))
    # P4927 pf_bulk_cta (12-31): k_pf (form 0) and the forms (k_pfz: form 2) with the .shared::cta bulk copies against
    # the .shared::cluster ones (off) and k_pf's cp.async form (P2034, unchanged code) — bit for bit, µs of each
    dflt = {k: m.patch_on(k) for k in ("pf_bulk_cta", "lat_pf_cpa")}
    def arm(cta, cpa, form):
        m.set_patch("pf_bulk_cta", cta)
        m.set_patch("lat_pf_cpa", cpa)
        return lambda: run(0, form, picks[0][0], picks[0][1])
    ref = arm(False, True, 0)()
    ok, msgs, tb = True, [], {}
    for form in [0] + FORMS:
        for cta in (True, False):
            o = arm(cta, False, form)()
            same = torch.equal(o[0].view(torch.int32), ref[0].view(torch.int32)) and \
                torch.equal(o[1].view(torch.int32), ref[1].view(torch.int32))
            ok &= same
            if not same:
                msgs.append(f"form {form} cta {cta} differs from k_pf cp.async")
            tb[f"form {form} {'cta' if cta else 'cluster'}"] = timed(arm(cta, False, form))
    res(f"U3 {name} P4927 bulk forms", ok, f"forms {[0] + FORMS} × (.shared::cta, .shared::cluster) = k_pf's cp.async "
        "form bit for bit" if ok else "; ".join(msgs))
    print(f"[dsa] U3 {name} P4927 attn µs (rank 0, {M} rows, own lists): " + " | ".join(f"{k} {v:.0f}" for k, v in tb.items()))
    for k, v in dflt.items():
        m.set_patch(k, v)
    # µs on this rank's own lists (the engine's P2971 lists); the bf16 FLOP floor of the call: Σ own keys × 32 heads × 512 × 2
    m.set_patch("lat_pf_cpa", False)
    nk = float(picks[0][1].double().sum())
    fl_us = nk * H * 512 * 2 / 103e12 * 1e6
    tm = {"k_pf bulk": timed(lambda: run(0, 0, picks[0][0], picks[0][1]))}
    for form in FORMS:
        tm[f"form {form}"] = timed(lambda: run(0, form, picks[0][0], picks[0][1]))
    for form in [int(x) for x in os.environ.get("DSA_KO_FORMS", "").split(",") if x]:  # knockouts: µs only
        tm[f"ko {form}"] = timed(lambda: run(0, form, picks[0][0], picks[0][1]))
    print(f"[dsa] U3 {name} attn µs (rank 0, {M} rows, own lists, bf16 floor {fl_us:.0f} at 103 TF): " +
          " | ".join(f"{k} {v:.0f} ({v / fl_us:.2f}×)" for k, v in tm.items()))
    if name == "pf8k":  # the integer expansion on scale edges: rows ×2^20 (s > 2^7: two multiplies), ×2^-100, s 0
        kq = kv[0].clone()
        sc = kq[:, 512:].view(torch.float32)
        tok = torch.arange(kq.shape[0], device=dev)
        sc[tok % 7 == 0] *= 2.0 ** 20
        sc[tok % 7 == 1] *= 2.0 ** -100
        z = tok % 7 == 2
        sc[z] = 0
        kq[z, :512] = 0
        outs = []
        for form in [0] + FORMS:
            m.pf_form(form)
            outs.append(m.attn(q, idx, cnt, sl32, kq, LOC, 0, NR, True, False))
            m.pf_form(-1)
        same = all(torch.equal(o[0].view(torch.int32), outs[0][0].view(torch.int32)) and
                   torch.equal(o[1].view(torch.int32), outs[0][1].view(torch.int32)) for o in outs[1:])
        res("U3 pf8k attn scale edges", same, f"forms {FORMS} = k_pf with rows of scale ×2^20, ×2^-100, 0")


# ======================================================================================================================
# LC (12-18, long-context prefill): the sampled bound's forms against the dense path, lists and µs
# ======================================================================================================================
LC_FORMS = [  # (name, patches, stride env); the patches not named keep their defaults
    ("old: radix, HY4 stride", {"idx_sample_once": False, "idx_pf_hist": False, "idx_pf_st": False}, ""),
    ("P2110+P2113, HY4 stride", {"idx_sample_once": True, "idx_pf_hist": True, "idx_pf_st": False}, ""),
    ("P2110+P2113+P2972", {"idx_sample_once": True, "idx_pf_hist": True, "idx_pf_st": True}, ""),
    ("P2110+P2113, st 2", {"idx_sample_once": True, "idx_pf_hist": True}, "2"),
    ("P2110+P2113, st 8", {"idx_sample_once": True, "idx_pf_hist": True}, "8"),
    ("P2110+P2113+P2972, csel2 off", {"idx_sample_once": True, "idx_pf_hist": True, "idx_pf_st": True,
                                      "idx_pf_csel2": False}, ""),
    ("P2110+P2113+P2972+P2975 csel2", {"idx_sample_once": True, "idx_pf_hist": True, "idx_pf_st": True,
                                       "idx_pf_csel2": True}, ""),
]
LC_PATCHES = ("idx_sample_once", "idx_pf_hist", "idx_pf_st", "idx_pf_csel2")


def lc():
    kv, keys, G, Gb, kval, ksc = build()
    print(f"[dsa] context built ({time.time() - T0:.0f} s)")
    dflt = {k: m.patch_on(k) for k in LC_PATCHES}
    for name, seqs in (("lane64k", [(0, 63488, 0, 2048)]), ("lane128k", [(0, 129024, 0, 2048)])):
        M = sum(x[3] for x in seqs)
        max_pos = max(p0 + n - 1 for _, p0, _, n in seqs)
        sq = torch.tensor(seqs, dtype=torch.int32, device=dev)
        q8, wq = m.query(bf16r(M, IH * ID, 2.0), bf16r(M, IH, 4.0))
        wsr = (512 << 20) // max(1, m_ws_row(max_pos))  # the engine's workspace (serve.model.toml idx_ws_mib 512)
        ref = [m.select(q8, wq, sq, max_pos, True, keys[r], LOC // 64, r, NR, 0, M) for r in range(NR)]
        sel_forms = [int(x) for x in os.environ.get("DSA_LC_FORMS", "0,1,2,3,4").split(",") if x]
        rows_arms = [int(x) for x in os.environ.get("DSA_LC_ROWS", "0").split(",") if x]  # 0: the engine's workspace
        for (fname0, pat, st), wr in [(LC_FORMS[i], w) for i in sel_forms for w in rows_arms]:
            fname = fname0 + (f", {wr} rows a pass" if wr else f", {min(M, wsr)} rows a pass (engine ws)")
            wsr_ = wr if wr else wsr
            for k, v in pat.items():
                m.set_patch(k, v)
            if st:
                os.environ["M5F_IDX_ST"] = st
            sel = lambda r: m.select(q8, wq, sq, max_pos, True, keys[r], LOC // 64, r, NR, 1, wsr_)  # noqa: E731
            same = all(torch.equal(sel(r), ref[r]) for r in range(NR))
            us = timed(lambda: sel(0))
            torch.cuda.synchronize()
            m.staged(True)
            sel(0)
            parts = m.staged(False)
            os.environ.pop("M5F_IDX_ST", None)
            for k in LC_PATCHES:
                m.set_patch(k, dflt[k])
            res(f"LC {name} {fname}", same, f"lists {'= the dense path' if same else 'DIFFER from the dense path'} "
                f"(2 ranks) · {us:.0f} µs · stages " + " ".join(f"{w} {x * 1e3:.0f}" for w, x in parts))
        # k_score's forms (DSA_SCORE_KO=8: score.cuh KO 8, P1447 idx_score_pipe — lists and fp32 scores = the base's) on
        # the engine's default select (the last LC form)
        kos = [int(x) for x in os.environ.get("DSA_SCORE_KO", "").split(",") if x]
        if kos:
            fname0, pat, _ = LC_FORMS[-1]
            for k, v in pat.items():
                m.set_patch(k, v)
            sel = lambda r: m.select(q8, wq, sq, max_pos, True, keys[r], LOC // 64, r, NR, 1, wsr)  # noqa: E731
            m.score_ko(0)
            L0 = [m.score(q8, wq, sq, max_pos, keys[r], LOC // 64, r, NR) for r in range(NR)]
            for ko in [0] + kos:
                m.score_ko(ko)
                same = all(torch.equal(sel(r), ref[r]) for r in range(NR))
                sbits = all(torch.equal(m.score(q8, wq, sq, max_pos, keys[r], LOC // 64, r, NR).view(torch.int32),
                                        L0[r].view(torch.int32)) for r in range(NR))
                us = timed(lambda: sel(0))
                torch.cuda.synchronize()
                m.staged(True)
                sel(0)
                parts = m.staged(False)
                ok = same and sbits
                res(f"LC {name} score KO {ko}", ok, f"lists {'=' if same else '≠'} dense · fp32 scores "
                    f"{'=' if sbits else '≠'} base · {us:.0f} µs · stages " + " ".join(f"{w} {x * 1e3:.0f}" for w, x in parts))
            m.score_ko(-1)
            for k in LC_PATCHES:
                m.set_patch(k, dflt[k])


# ======================================================================================================================
# RCP (--rcp): P4867 dsa_rcp — FlashMLA's fast-math output normalization, bit for bit
# ======================================================================================================================
RCP = "--rcp" in sys.argv
_REF = []


def flashmla_ref():
    """bind/flashmla_ref{.cpp,_k.cu} built with the fork's FlashMLA flag (--use_fast_math) on the .cu"""
    if not _REF:
        from torch.utils import cpp_extension
        b = os.path.join(ext.CACHE, "flashmla_ref")
        os.makedirs(b, exist_ok=True)
        src = os.path.join(ext.ROOT, "tests", "bind")
        _REF.append(cpp_extension.load(name=f"{ext.nm.SHORT}_flashmla_ref", sources=[
            os.path.join(src, "flashmla_ref.cpp"), os.path.join(src, "flashmla_ref_k.cu")],
            extra_include_paths=[os.path.join(ext.ROOT, "src")], extra_cflags=["-O3", "-std=c++17"] + ext.NAMES,
            extra_cuda_cflags=ext.FLAGS + ["--use_fast_math"], build_directory=b, with_cuda=True, verbose=False))
    return _REF[0]


def rcp_scale():
    R = flashmla_ref()
    lo, hi = torch.tensor(1.0).view(torch.int32).item(), torch.tensor(65536.0).view(torch.int32).item()
    nd_new = nd_old = tot = 0
    for a in range(lo, hi, 1 << 25):
        l = torch.arange(a, min(hi, a + (1 << 25)), dtype=torch.int32, device=dev).view(torch.float32)
        o = torch.randn(l.shape[0], device=dev) * 4
        ref = R.scale(o, l)
        nd_new += int((m.test_onorm(o, l, True).view(torch.int32) != ref.view(torch.int32)).sum())
        nd_old += int((m.test_onorm(o, l, False).view(torch.int32) != ref.view(torch.int32)).sum())
        tot += l.shape[0]
    res("RCP output scale", nd_new == 0, f"o · rcp(l) == FlashMLA's o · __fdividef(1, l) (fast math) on every fp32 l in "
        f"[1, 2^16) ({tot} values): {nd_new} differ · IEEE o / l differs in {nd_old} ({nd_old / tot:.4%})")


def rcp_step(name, q, idx, cnt, sl32, kv, prefill, M):
    R = flashmla_ref()
    dflt = m.patch_on("dsa_rcp")
    out = {}
    for on in (False, True):
        m.set_patch("dsa_rcp", on)
        P = [m.attn(q, idx, cnt, sl32, kv[r], LOC, r, NR, prefill, False) for r in range(NR)]
        out[on] = (P, m.merge_parts(P[0][0], P[0][1], P[1][0], P[1][1], 0, H))
    P = out[True][0]
    ref = R.combine(P[0][0], P[0][1], P[1][0], P[1][1])
    same = torch.equal(out[True][1].view(torch.int16), ref.view(torch.int16))
    m.set_patch("dsa_rcp", False)
    old = m.merge_parts(P[0][0], P[0][1], P[1][0], P[1][1], 0, H)
    m.set_patch("dsa_rcp", dflt)
    nm_ = int((old.view(torch.int16) != ref.view(torch.int16)).sum())
    res(f"RCP {name} merge", same, f"k_merge (rcp) == FlashMLA's combine scale on the partials ({ref.numel()} values: "
        f"{int((out[True][1].view(torch.int16) != ref.view(torch.int16)).sum())} differ) · / den differs in {nm_}")
    npart = sum(int((out[False][0][r][0] != out[True][0][r][0]).sum()) for r in range(NR))
    no = int((out[False][1].view(torch.int16) != out[True][1].view(torch.int16)).sum())
    n_all = out[True][1].numel()
    print(f"[dsa] RCP {name} ({M} rows): off vs on — fp32 partials differ in {npart} of {NR * n_all} "
          f"({npart / (NR * n_all):.4%}), merged bf16 o in {no} of {n_all} ({no / n_all:.4%})")


def m_ws_row(max_pos):  # bytes a row of idx_ws_bytes at this position (two ranks)
    return int(m.ws_bytes(1, max_pos))


# ======================================================================================================================
# TIGHT (--tight): P2126 idx_tight — lists bitwise vs the sampled path and the dense path, µs of both
# ======================================================================================================================
def tight():
    CAPT = 266240                      # tokens a slot can hold (1040 pages of 256: 520 a rank)
    LT = CAPT // NR
    ctx = [264193, 20000]              # slot 0: rows up to 264,191; slot 1: a short one
    keys = [torch.zeros(2 * LT // 64, 8448, dtype=torch.uint8, device=dev) for _ in range(NR)]
    KG = torch.zeros(2 * CAPT // 64, 8448, dtype=torch.uint8, device=dev)  # nrank 1: every key (P1448's view)
    w = (1 + 0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    b = (0.1 * torch.randn(ID, device=dev)).to(torch.bfloat16)
    for sl, n in enumerate(ctx):
        for a in range(0, n, 16384):
            c = min(16384, n - a)
            ik = bf16r(c, ID, 2.0)
            slv = torch.full((c,), sl, dtype=torch.int32, device=dev)
            ps = torch.arange(a, a + c, dtype=torch.int32, device=dev)
            for r in range(NR):
                m.kstore(ik, w, b, slv, ps, keys[r], LT // 64, r, NR)
            m.kstore(ik, w, b, slv, ps, KG, CAPT // 64, 0, 1)
    torch.cuda.synchronize()
    print(f"[dsa] tight context built ({time.time() - T0:.0f} s)")
    dflt = m.patch_on("idx_tight")
    dflt_hs = m.patch_on("idx_score_hs")

    def views(form):  # (keys, slot_blocks, rank, nrank) of each list this form makes
        if form == "ps":
            return [(keys[r], LT // 64, r, NR) for r in range(NR)]
        return [(KG, CAPT // 64, 0, 1)]

    def run(name, form, seqs_list, timed_=False, forced=(1, 1 << 30)):
        # seqs_list: one seqs a call (ps: both ranks take the same call; fk: each rank its own call over every key)
        calls = []
        for i, seqs in enumerate(seqs_list):
            M = sum(x[3] for x in seqs)
            max_pos = max(p0 + n - 1 for _, p0, _, n in seqs)
            sq = torch.tensor(seqs, dtype=torch.int32, device=dev)
            q8, wq = m.query(bf16r(M, IH * ID, 2.0), bf16r(M, IH, 4.0))
            vs = views(form)
            wsr = (512 << 20) // max(1, int(m.ws_bytes(1, max_pos, vs[0][3])))
            calls.append((M, max_pos, sq, q8, wq, vs, wsr))

        def sel(call, v, path, on, hs=False):
            M, max_pos, sq, q8, wq, vs, wsr = call
            m.set_patch("idx_tight", on)
            m.set_patch("idx_score_hs", hs)
            out = m.select(q8, wq, sq, max_pos, True, v[0], v[1], v[2], v[3], path, wsr)
            m.set_patch("idx_tight", dflt)
            m.set_patch("idx_score_hs", dflt_hs)
            return out

        ok = True
        msg = []
        for call in calls:
            M, max_pos, sq, q8, wq, vs, wsr = call
            ref = [sel(call, v, 0, False) for v in vs]      # the dense path
            old = [sel(call, v, 1, False) for v in vs]      # the sampled path (as set)
            arms = [("new", 0)] + [(f"r{r}", r) for r in forced]
            for hs in (False, True):
                for an, rk in arms:
                    m.tight_rank(rk)
                    new = [sel(call, v, 1, True, hs) for v in vs]
                    m.tight_rank(0)
                    same = all(torch.equal(new[i], old[i]) and torch.equal(new[i], ref[i]) for i in range(len(vs)))
                    mi = [m.merge(torch.stack(x), sq, M) for x in (new, old)]
                    same_m = torch.equal(mi[0][0], mi[1][0]) and torch.equal(mi[0][1], mi[1][1])
                    ok = ok and same and same_m
                    msg.append(f"{'hs ' if hs else ''}{an}: CAND {'=' if same else '≠'} old = dense, "
                               f"IDX/CNT {'=' if same_m else '≠'}")
            # P2127's fp32 scores (k_score8h mode 0) against k_score's base, every (row, local entry), bit for bit
            sb = []
            for v in vs:
                m.score_ko(0)
                L0 = m.score(q8, wq, sq, max_pos, v[0], v[1], v[2], v[3])
                m.score_ko(16)
                L1 = m.score(q8, wq, sq, max_pos, v[0], v[1], v[2], v[3])
                m.score_ko(-1)
                sb.append(int((L0.view(torch.int32) != L1.view(torch.int32)).sum()))
            ok = ok and not any(sb)
            msg.append(f"hs fp32 scores ≠ base in {sum(sb)} of {len(vs)} × {L0.numel()}")
        bad = [x for x in msg if "≠ old" in x or "IDX/CNT ≠" in x]
        res(f"TIGHT {name}", ok, f"{len(calls)} call(s) × {len(calls[0][5])} list(s) · {len(msg) - 1 - len(bad)} of "
            f"{len(msg) - 1} arms CAND = old = dense and IDX/CNT = · {msg[-1]}" + (" · " + "; ".join(bad) if bad else ""))
        if timed_:
            call = calls[0]
            v = call[5][0]
            for an, on, hs in (("old", False, False), ("new", True, False), ("hs", True, True)):
                us = timed(lambda: sel(call, v, 1, on, hs))
                torch.cuda.synchronize()
                m.set_patch("idx_tight", on)
                m.set_patch("idx_score_hs", hs)
                m.staged(True)
                m.select(call[3], call[4], call[2], call[1], True, v[0], v[1], v[2], v[3], 1, call[6])
                parts = m.staged(False)
                m.set_patch("idx_tight", dflt)
                m.set_patch("idx_score_hs", dflt_hs)
                print(f"[dsa] TIGHT {name} µs {an}: {us:.0f} · {min(call[0], call[6])} rows a pass · stages "
                      + " ".join(f"{w_} {x * 1e3:.0f}" for w_, x in parts))

    run("ps 8192 (path 1 forced)", "ps", [[(0, 8192, 0, 2048)]], forced=(1,))
    run("ps 122880", "ps", [[(0, 122880, 0, 2048)]], forced=(1, 1 << 30))
    run("ps 129024", "ps", [[(0, 129024, 0, 2048)]], timed_=True, forced=())
    run("ps 262144", "ps", [[(0, 262144, 0, 2048)]], timed_=True, forced=(1,))
    run("fk 8192 (path 1 forced)", "fk", [[(0, 8192, 0, 1024)], [(0, 9216, 0, 1024)]], forced=(1,))
    run("fk 122880", "fk", [[(0, 122880, 0, 1024)], [(0, 123904, 0, 1024)]], timed_=True, forced=(1,))
    run("ps two sequences", "ps", [[(1, 16000, 0, 512), (0, 122880, 512, 512)]], forced=(1,))


if "--tight" in sys.argv:
    tight()
    print(f"[dsa] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'all ok'} ({time.time() - T0:.0f} s)")
    sys.exit(1 if FAIL else 0)
if "--lc" in sys.argv:
    lc()
    print(f"[dsa] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'all ok'} ({time.time() - T0:.0f} s)")
    sys.exit(1 if FAIL else 0)
PF_ONLY = os.environ.get("DSA_PF_ONLY") == "1"  # (speed runs of the prefill forms: the A checks and decode steps skipped)
if RCP:
    rcp_scale()
if not PF_ONLY and not RCP:
    case_a()
C = build()
print(f"[dsa] context built ({time.time() - T0:.0f} s)")
if not PF_ONLY:
    if not RCP:
        step("dec4", [(0, 131072, 0, 4)], False, C)
    step("dec16", [(0, 131072, 0, 4), (1, 70000, 4, 4), (2, 3000, 8, 4), (3, 500, 12, 4)], False, C)
step("pf8k", [(3, 0, 0, 8192)], True, C)
if not RCP:
    step("pf128k", [(0, 130048, 0, 1024)], True, C)
print(f"[dsa] {'FAIL: ' + ', '.join(FAIL) if FAIL else 'all ok'} ({time.time() - T0:.0f} s)")
sys.exit(1 if FAIL else 0)

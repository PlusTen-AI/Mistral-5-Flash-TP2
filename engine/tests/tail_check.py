#!/usr/bin/env python3
"""tail_check.py — the binding's last_ckpts (docs/iface.md; server.checkpoint_inside + server/model.py CHUNK_LAST): a
lone prompt's last piece read as ONE LAST step that saves its checkpoint points inside it = the server's split read
before it, bitwise. GPU, one load; world 2 (tools/tp2.sh: both ranks make the same calls, rank 0 compares and prints).

Two prompts (prof_prompts.json doc_long's tokens rotated, repeated to the length), init max_rows = chunk + CHUNK_LAST:
  4,129 rows  points 3,072 (P146's len − 1,024) and 4,096 (the prompt-end point, len − 1 down to 64)
  8,223 rows  points 2,048 (a last-message start), 7,168, 8,192 — two of them in one prefill lane, an odd 8,223-row step
  8,256 rows  points 7,232, 8,192 — a step of max_rows (chunk + CHUNK_LAST) rows
Each read twice in its own slot:
  split   as the scheduler read it before: fill_ckpt up to the next point with the first one inside (8,223: fill_ckpt
          [0, 7,168) at 2,048, ckpt_save, fill [7,168, 8,192), ckpt_save; 4,129: fill_ckpt [0, 4,096) at 3,072,
          ckpt_save), then the LAST step of the rows past the prompt-end point
  one     last_ckpts: one LAST step of every row saving every point inside it
then spec_begin (greedy, its drafts) and one decode step. Compared bitwise: the last row's logits, the first token, the
greedy drafts, the decode step's logits, the positions saved; then each checkpoint (highest first: a restore empties
the slot's buffers above it) restored in both slots and read to the prompt's end as one LAST step — its logit row, first
token, drafts and next decode step's logits = the one-step read's. Exit 1 on any difference (rank 0).
  tools/tp2.sh tail python3 engine/tests/tail_check.py --model /models --table /work/cache/table.tsv
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="engine/tests/prof_prompts.json:doc_long", help="doc_long's ids (ext.doc_tokens)")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29617)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
if a.world != 2 and a.table == ap.get_default("table"):
    a.table = ext.rank_table(a.model, a.rank, a.world, "tail")
R0 = a.rank == 0
CH, AL = 8192, M.CKPT_ALIGN
CASES = [(4129, [3072, 4096]), (8223, [2048, 7168, 8192]), (8256, [7232, 8192])]


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
PS = []
for i, (n, _) in enumerate(CASES):
    r = (1999 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    PS.append((rot * (n // len(rot) + 1))[:n])
CTX = 16384
S = 2
LR = max(S * (1 + M.DRAFTS), 64)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH + M.CHUNK_LAST, LR, pool=True,
                    world=a.world, links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[tail] world {a.world} · KV pool {POOL_GIB:g} GiB · max_rows {CH + M.CHUNK_LAST} · ctx {CTX}")


def rows(P, s, e):
    return P[s:e], list(range(s, e))


def begin(sl):
    """spec_begin (greedy) from logit row 0 of the last step → (first token, drafts)"""
    t = E.spec_begin(sl, 0.0, 1 + sl, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    return t, list(E.spec_drafts(sl))


def decode(sl, tok):
    lg = E.step(iface.DECODE, [tok], [E.history(sl)], [sl], [0, 1], True, []).cpu()
    return lg[0]


def last(P, sl, s):
    ids, pos = rows(P, s, len(P))
    return E.step(iface.LAST, ids, pos, [sl], [0, len(ids)], False, []).cpu()[0]


def split_read(P, pts, sl, ks):
    """the scheduler's read before last_ckpts → (logit row, saved positions)"""
    E.reset(sl)
    q, plan = pts[-1], pts[:-1]
    got, c0 = [], 0
    ids, pos = rows(P, 0, plan[1] if len(plan) > 1 else q)  # (the first fill: up to the next point, the first inside)
    got.append(E.fill_ckpt(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[pos[-1] + 1]], plan[0], ks[0]))
    c0 = pos[-1] + 1
    E.ckpt_save(sl, ks[1])
    got.append(E.history(sl))
    if len(plan) > 1:
        ids, pos = rows(P, c0, q)
        E.fill(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[q]])
        E.ckpt_save(sl, ks[2])
        got.append(E.history(sl))
    return last(P, sl, q), got


def one_read(P, pts, sl, ks):
    E.reset(sl)
    ids, pos = rows(P, 0, len(P))
    got = list(E.last_ckpts(iface.LAST, ids, pos, [sl], [0, len(ids)], pts, ks))
    return E.last_logits().cpu()[0], got


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


bad = []
for (n, pts), P in zip(CASES, PS):
    kx, ky = [0, 1, 2][:len(pts)], [4, 5, 6][:len(pts)]
    lx, qx = split_read(P, pts, 0, kx)
    tx, dx = begin(0)
    gx = decode(0, tx)
    ly, qy = one_read(P, pts, 1, ky)
    ty, dy = begin(1)
    gy = decode(1, ty)
    ok = [same(lx, ly), tx == ty, dx == dy, same(gx, gy), qx == pts and qy == pts]
    say(f"[tail] {n} rows: last-row logits {'same' if ok[0] else 'DIFFERENT'} · first token {tx}"
        f"{'' if ok[1] else ' vs ' + str(ty)} · {len(dx)} drafts {'same' if ok[2] else 'DIFFERENT'} · decode-step logits "
        f"{'same' if ok[3] else 'DIFFERENT'} · saved split {qx} one {qy}"
        + ("" if ok[0] else f" (max |d| {float((lx - ly).abs().max()):.3g})"))
    if not all(ok):
        bad.append(f"{n}")
    for j in reversed(range(len(pts))):  # (highest first: a restore empties the slot's buffers above it)
        r = []
        for sl, k in ((0, kx[j]), (1, ky[j])):
            p = E.ckpt_restore(sl, k)
            lg = last(P, sl, p)
            t, dr = begin(sl)
            r.append((p, lg, t, dr, decode(sl, t)))
        (px, lgx, tx2, dx2, gx2), (py, lgy, ty2, dy2, gy2) = r
        ok = [px == py == pts[j], same(lgx, lgy) and same(lgy, ly), tx2 == ty2 == ty, dx2 == dy2 == dy,
              same(gx2, gy2) and same(gy2, gy)]
        say(f"[tail] {n} rows, checkpoint {pts[j]}: restored split {px} one {py} · read on {n - pts[j]} rows: logit row "
            f"{'same' if ok[1] else 'DIFFERENT'} · first token {'same' if ok[2] else 'DIFFERENT'} · drafts "
            f"{'same' if ok[3] else 'DIFFERENT'} · next decode-step logits {'same' if ok[4] else 'DIFFERENT'}")
        if not all(ok):
            bad.append(f"{n}@{pts[j]}")
say(f"[tail] world {a.world} · {'ALL IDENTICAL (one LAST step with its checkpoints inside = the split read, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)

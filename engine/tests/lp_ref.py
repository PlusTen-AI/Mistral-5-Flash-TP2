#!/usr/bin/env python3
"""lp_ref.py — the engine's prompt log-probabilities (the optional iface call prompt_lp, model/lp.cc on the common
kernels/lp) against its own step logits and the reference forward's dumps (tools/ref/m5f_ref.py: <ref>/<name>.safetensors
logits_sel at pos_sel — fp32, the head as stored, no soft cap; meta.json results[name].nll the whole prompt's
next-token NLL). gate.py's init and step form (TP2, both ranks, the drafter made at init as the server makes it; the
settings' server.fitq_act — serve.model.toml a8_prefill, M5F_FITQ_ACT over it); run as gate.py is (tools/tp2.sh appends
--rank and --head-ip). Per prompt, its rows as the server's prompt steps (one step ≤ 4096 tokens, else chunks of --chunk:
a step of ≥ 1024 rows runs the lanes plan, P261 SP — the final-norm rows' halves gathered), each step's logit rows the
dump's pos_sel rows in it, then prompt_lp(0, the next tokens — the prompt's last row none —, top 20) over every row of
the step:
  self  at the logit rows: prompt_lp against torch.log_softmax (double) of the same step's logits (the decode path's
        head: `output` fq6 at the dec kind, fp32, the vocabulary halves gathered) — the target's and each top token's
        log-probability within 4e-6 (common test_lp.py's bound: fp32 terms summed in double), top ids = the stable
        descending sort, ranks; the first prompt also: the same call again bitwise, top 0 gives the same target values,
        the step's logits bitwise as before the calls (prompt_lp changes no state)
  all   every row of the prompt: the next tokens' mean NLL from prompt_lp against the same mean from the engine's own
        logits of every row (steps of ≤ logit_rows rows with all their logits — on the GDP chunk grid: the prompt kind's
        rows are chunk-size invariant, pf_rule.py) — within 4e-6
  ref   shown, not judged (the engine's own distance from the reference is the correctness gate's): at the logit rows the
        next tokens' NLL against log_softmax of the reference's logits, |Δ log-prob| (max, mean), top-1 where the
        reference is sure (p ≥ 0.5); the whole prompt's NLL from prompt_lp against the reference's meta.json figure
The rank that finds the dumps compares (the other only makes the same calls); with no dumps on either rank (no --ref, or
a pair without them: --prompts then) rank 0 compares self and all, and ref is left out. Exit 0 = every judged line passed.
  tools/tp2.sh lp python3 /work/src/engine/tests/lp_ref.py --ref /work/ref/<dir> [--names short,ko_short,doc_long]
  tools/tp2.sh lp python3 /work/src/engine/tests/lp_ref.py --prompts <prompts.json> --names <a,b>   (self + all only)"""
import argparse
import json
import math
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import iface  # noqa: E402  # (server/, on the path through ext)

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="", help="the reference dumps' folder (none: self + all only)")
ap.add_argument("--prompts", default="", help="prompts.json (default <ref>/prompts.json): every rank needs it")
ap.add_argument("--names", default="short,ko_short,doc_long")
ap.add_argument("--model", default="/models", help="the pack folder")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--chunk", type=int, default=8192)
a = ap.parse_args()
ONE, TOP, TOL = 4096, 20, 4e-6
BAD = []

prompts = json.load(open(a.prompts or os.path.join(a.ref, "prompts.json")))
names = [n for n in a.names.split(",") if n in prompts]
HAS = bool(a.ref) and any(os.path.exists(os.path.join(a.ref, f"{n}.safetensors")) for n in names)
CMP = HAS or a.rank == 0  # (no dumps here: rank 0 judges self + all — a pair whose ranks both lack them)
META = {}
if HAS and os.path.exists(os.path.join(a.ref, "meta.json")):
    META = json.load(open(os.path.join(a.ref, "meta.json"))).get("results", {})


def say(*x):
    if CMP:
        print(*x, flush=True)


def check(ok, msg):
    say(f"[lp] {'ok  ' if ok else 'FAIL'} · {msg}")
    if not ok:
        BAD.append(msg)


def sel_positions(T):  # (gate.py's: the reference's logit rows; checked against the dump's pos_sel)
    if T <= 128:
        return list(range(T))
    if T <= 16384:
        return sorted(set(range(0, T, 16)) | set(range(T - 32, T)))
    return sorted(set(range(0, T, 4096)) | set(range(T // 2, T, 64)) | set(range(T - 32, T)))


def steps_of(T):
    n = T if T <= ONE else a.chunk
    return [(c0, min(T, c0 + n)) for c0 in range(0, T, n)]


Tmax = max(len(prompts[n]) for n in names)
ctx = -(-(Tmax + 128) // 1024) * 1024
max_rows = ONE if Tmax <= ONE else max(ONE, a.chunk)
LR = max([512] + [sum(1 for p in sel_positions(len(prompts[n])) if c0 <= p < c1) for n in names
                  for c0, c1 in steps_of(len(prompts[n]))])
LR = -(-LR // 64) * 64  # (a multiple of 64: the all pass's steps start on the GDP chunk grid, kGdpGrid)
t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import model as M  # noqa: E402  # (server/model.py)
DRAFT = bool(M.DRAFTS)
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=DRAFT)
E.init(cfg)
ext.after_init(E, M, draft=DRAFT)
say(f"[lp] built + loaded {time.time() - t0:.0f} s · ctx {ctx} · max rows {max_rows} · logit rows {LR} · drafter "
    f"{DRAFT} · fitq_act {cfg['extra'].get('fitq_act')} · has prompt_lp {hasattr(E, 'prompt_lp')}")


def as_rows(out, n):
    lp, rank, ids, lps = out
    return (torch.tensor(lp, dtype=torch.float64), torch.tensor(rank), torch.tensor(ids).view(n, TOP),
            torch.tensor(lps, dtype=torch.float64).view(n, TOP))


first = True
for name in names:
    ids = prompts[name]
    T = len(ids)
    D = load_file(os.path.join(a.ref, f"{name}.safetensors"), device="cuda") if HAS else None
    plg = sel_positions(T)
    if D is not None and (D["ids"].tolist() != ids or D["pos_sel"].tolist() != plg):
        check(False, f"{name}: the dump's ids / pos_sel are not prompts.json's / gate.py's sel_positions")
        continue
    E.reset(0)
    all_lp, s_lp, eng_lg, e_top = [], [], [], []
    tsec = 0.0
    for c0, c1 in steps_of(T):
        n = c1 - c0
        lrows = [p - c0 for p in plg if c0 <= p < c1]
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, n], False, lrows or [n - 1])
        tg = list(ids[c0 + 1:c1]) + [ids[c1] if c1 < T else -1]
        torch.cuda.synchronize()
        lg0 = lg.clone() if first else None
        t1 = time.time()
        out = E.prompt_lp(0, tg, TOP)
        tsec += time.time() - t1
        lp, rk, tid, tlp = as_rows(out, n)
        if first:  # the same call again (bitwise), top 0 (the same targets' values, no lists), the logits untouched
            again = E.prompt_lp(0, tg, TOP)
            z = E.prompt_lp(0, tg, 0)
            same = all((x == y) or (x != x and y != y) for u, v in zip(out, again) for x, y in zip(u, v))
            z_ok = len(z[2]) == 0 and len(z[3]) == 0 and all((x == y) or (x != x and y != y) for x, y in zip(z[0], out[0]))
            torch.cuda.synchronize()
            check(same, f"{name}: prompt_lp twice on the same step: bitwise the same")
            check(z_ok, f"{name}: top 0: no lists, the targets' values bitwise top 20's")
            check(torch.equal(lg, lg0), f"{name}: the step's logits after three prompt_lp calls: bitwise as before")
            first = False
        all_lp.append(lp)
        if lrows:
            r = torch.tensor(lrows)
            ref = torch.log_softmax(lg[:len(lrows)].double(), -1)
            order = torch.sort(lg[:len(lrows)].float(), dim=-1, descending=True, stable=True).indices[:, :TOP].cpu()
            t = torch.tensor([tg[i] for i in lrows])
            has = t >= 0
            rt = ref.gather(1, t.clamp(min=0)[:, None].to(ref.device))[:, 0].cpu()
            e_t = (lp[r][has] - rt[has]).abs().max().item() if has.any() else 0.0
            e_k = (tlp[r] - ref.gather(1, order.to(ref.device)).cpu()).abs().max().item()
            ids_ok = torch.equal(tid[r], order)
            want_rk = torch.where(has, ((order == t[:, None]).float().argmax(-1) + 1) * (order == t[:, None]).any(-1), 0)
            rk_ok = torch.equal(rk[r], want_rk)
            nan_ok = all(math.isnan(lp[i]) for i, x in enumerate(tg) if x < 0)
            s_lp.append((e_t, e_k, ids_ok, rk_ok, nan_ok, len(lrows)))
            eng_lg.append(lp[r])
            e_top.append(tid[r][:, 0])
        del lg, lg0
    # every row's NLL from the engine's own logits (steps of ≤ LR rows, every row's logits)
    E.reset(0)
    s_all, n_all = 0.0, 0
    for c0 in range(0, T, LR):
        c1 = min(T, c0 + LR)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False, list(range(c1 - c0)))
        kk = [i for i in range(c1 - c0) if c0 + i + 1 < T]
        if kk:
            tt = torch.tensor([ids[c0 + i + 1] for i in kk], device=lg.device)
            s_all += -torch.log_softmax(lg[kk].double(), -1).gather(1, tt[:, None]).sum().item()
            n_all += len(kk)
        del lg
    nS = s_all / max(1, n_all)
    if not CMP:
        continue
    e_t = max(x[0] for x in s_lp)
    e_k = max(x[1] for x in s_lp)
    ok = e_t <= TOL and e_k <= TOL and all(x[2] and x[3] and x[4] for x in s_lp)
    check(ok, f"{name} self: {T} rows · {len(plg)} logit rows · prompt_lp vs log_softmax of the step's logits: target "
          f"|Δ| {e_t:.1e} · top-20 |Δ| {e_k:.1e} (≤ {TOL:.0e}) · ids {'=' if all(x[2] for x in s_lp) else 'DIFFER'} · ranks "
          f"{'=' if all(x[3] for x in s_lp) else 'DIFFER'} · last row NaN {'ok' if all(x[4] for x in s_lp) else 'NO'} · "
          f"prompt_lp {tsec * 1e3:.0f} ms")
    allv = torch.cat(all_lp)
    tot = allv[:T - 1]
    nN = -tot.mean().item()
    check(abs(nN - nS) <= TOL and bool(torch.isfinite(tot).all()),
          f"{name} all: {T - 1} next tokens · NLL from prompt_lp {nN:.6f} · from the step's logits {nS:.6f} · |Δ| "
          f"{abs(nN - nS):.1e} (≤ {TOL:.0e})" + (f" · reference (meta.json) {META[name]['nll']:.4f}" if name in META else ""))
    if D is None:
        E.reset(0)
        continue
    # against the reference at its logit rows
    lpe = torch.cat(eng_lg)
    rl = torch.log_softmax(D["logits_sel"].double(), -1)
    k = [i for i, p in enumerate(plg) if p + 1 < T]
    t = torch.tensor([ids[plg[i] + 1] for i in k], device=rl.device)
    lr_t = rl[k].gather(1, t[:, None])[:, 0].cpu()
    le_t = lpe[k]
    d = (le_t - lr_t).abs()
    ne, nr = -le_t.mean().item(), -lr_t.mean().item()
    conf = (rl[k].max(-1).values.exp() >= 0.5).cpu()
    agree = (torch.cat(e_top)[k] == rl[k].argmax(-1).cpu())[conf].float()
    ca = agree.mean().item() if conf.any() else float("nan")
    say(f"[lp] info · {name} ref: {len(k)} logit rows · next-token NLL engine {ne:.4f} · reference {nr:.4f} · |Δ log-prob| "
        f"max {d.max().item():.3f} mean {d.mean().item():.4f} · top-1 where the reference is sure {ca:.3f} "
        f"({int(conf.sum())} rows)")
    del D
    E.reset(0)

if CMP:
    print(f"[lp] {'OK' if not BAD else 'FAILED: ' + '; '.join(BAD[:3])}", flush=True)
sys.exit(1 if BAD else 0)

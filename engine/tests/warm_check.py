#!/usr/bin/env python3
"""warm_check.py — a prompt read cold (the server's form: a PROMPT fill of the chunk, then the last piece as one LAST
step saving its prompt-end checkpoint inside it — last_ckpts) and the same prompt read warm (that checkpoint restored,
the rows past it as one LAST step) give the same bits: the last row's logits, the first greedy token, the next decode
step's logits. GPU, one load; world 2 (tools/tp2.sh: both ranks make the same calls, rank 0 compares and prints).

The cold piece past the chunk holds 65 … 1,023 rows (an eager prompt step, no lanes), the warm one ≤ 64 (the decode
path) — the served form of the 1.0.32 P6 probe (9,120 / 9,221 prompt tokens: cached 9,088 / 9,216). Also read, same
tokens: the lanes form (a fill to 7,168, then one LAST step of the rest: every row past 7,168 in lanes) — the third
form, which of the two forms the odd one is. --taps: the cold and the warm step again with the warm step's rows tapped
(both eager) — the first tap key that differs.
  tools/tp2.sh warm python3 engine/tests/warm_check.py --model /models --table /work/cache/table.tsv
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
ap.add_argument("--taps", action="store_true")
ap.add_argument("--sel", action="store_true", help="the lanes form again with P1448 dsa_fk off, then dsa_fk and P2971 dsa_thr off: the lanes' selection from the own key caches (the non-lanes steps' source)")
ap.add_argument("--bisect", action="store_true", help="only the bisect arms: reads of the same tokens cut into other step forms, last-row logit hashes")
ap.add_argument("--owo", action="store_true", help="P4861 gdp_owo: the lanes forms with it off against the non-lanes forms; the copy target's top-1 of the last rows")
ap.add_argument("--rt", action="store_true", help="real text (engine/tests/rt.txt: the tree's docs, READMEs, CHANGELOGs): NLL / top-1 / top-5 of the true next tokens over the last 64 rows in each step form, KL between forms")
ap.add_argument("--owo-all", action="store_true", help="P4861 gdp_owo off in every step of every arm: lanes forms against the non-lanes forms of the same tokens (equal: P4861 the whole split)")
ap.add_argument("--forms", action="store_true", help="P4861 gdp_owo ON (its row-kind form, session28 P3): the --owo-all groups at the defaults + a 1,640-row step (lanes 512 / 512 / 512 / 104: an SP part of 52 rows), then the default cold / warm pair; --forms-off P: each group again with patches P off (comma-separated; a same-bits patch: equal hashes)")
ap.add_argument("--forms-off", default="")
ap.add_argument("--forms-rep", type=int, default=1, help="--forms: every pass (the defaults, each --forms-off arm) this many times — a form's hash the same in every repeat (a run-to-run race: not)")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29617)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
if a.world != 2 and a.table == ap.get_default("table"):
    a.table = ext.rank_table(a.model, a.rank, a.world, "warm")
R0 = a.rank == 0
CH, AL = 8192, M.CKPT_ALIGN
LANES0 = 7168
LENS = [9120, 9221]  # (the P6 probe's prompts 4 and 7: warm steps of 32 and 5 rows)


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
CTX = 16384
S = 4
LR = max(S * (1 + M.DRAFTS), 64)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH + M.CHUNK_LAST, LR, pool=True,
                    world=a.world, links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[warm] world {a.world} · KV pool {POOL_GIB:g} GiB · max_rows {CH + M.CHUNK_LAST} · ctx {CTX}")


def rows(P, s, e):
    return P[s:e], list(range(s, e))


def first(sl):
    """spec_begin (greedy) from logit row 0 of the last step → the first token; then one decode step's logits"""
    t = E.spec_begin(sl, 0.0, 1 + sl, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    lg = E.step(iface.DECODE, [t], [E.history(sl)], [sl], [0, 1], True, []).cpu()
    return t, lg[0]


def last(P, sl, s):
    ids, pos = rows(P, s, len(P))
    return E.step(iface.LAST, ids, pos, [sl], [0, len(ids)], False, []).cpu()[0]


def fill(P, sl, e):
    ids, pos = rows(P, 0, e)
    E.fill(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[e]])


def cold(P, sl, k):
    """the server's cold read: fill [0, CH), then [CH, len) as one LAST step saving the prompt-end point inside"""
    q = (len(P) - 1) // AL * AL
    E.reset(sl)
    fill(P, sl, CH)
    ids, pos = rows(P, CH, len(P))
    got = list(E.last_ckpts(iface.LAST, ids, pos, [sl], [0, len(ids)], [q], [k]))
    return E.last_logits().cpu()[0], q, got


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32) if x.element_size() == 4 else
                                              x.contiguous().view(torch.int16),
                                              y.contiguous().view(torch.int32) if y.element_size() == 4 else
                                              y.contiguous().view(torch.int16))


def kl(x, y):
    p, q = torch.log_softmax(x.float(), -1), torch.log_softmax(y.float(), -1)
    return float((p.exp() * (p - q)).sum())


def sha(x):
    import hashlib
    return hashlib.sha256(x.contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:12]


def read(P, sl, cuts, off=()):
    """P[:cuts[-1]] read as steps [0, c0), [c0, c1), … (PROMPT fills, the last a LAST step), patches `off` off → its
    last-row logits"""
    was = {p: E.patch_on(p) for p in off}
    for p in off:
        E.patch(p, False)
    E.reset(sl)
    s0 = 0
    for c in cuts[:-1]:
        ids, pos = rows(P, s0, c)
        E.fill(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[c]])
        s0 = c
    lg = last(P[:cuts[-1]], sl, s0)
    for p, v in was.items():
        E.patch(p, v)
    return lg


def read_rows(P, sl, cuts, off=(), k=32):
    """read as read(); the last step's last k rows' logits (the step's own rows) → argmax list"""
    was = {p: E.patch_on(p) for p in off}
    for p in off:
        E.patch(p, False)
    E.reset(sl)
    s0 = 0
    for c in cuts[:-1]:
        ids, pos = rows(P, s0, c)
        E.fill(iface.PROMPT, ids, pos, [sl], [0, len(ids)], [P[c]])
        s0 = c
    ids, pos = rows(P, s0, cuts[-1])
    n = len(ids)
    rr = list(range(max(0, n - k), n))
    lg = E.step(iface.LAST, ids, pos, [sl], [0, n], False, rr).cpu()
    for p, v in was.items():
        E.patch(p, v)
    return [int(x) for x in lg.float().argmax(-1)], [s0 + r for r in rr]


def tok2(i, n):
    r = (1999 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    return (rot * (n // len(rot) + 1))[:n]


forms_ok = True
if a.forms:
    Q0, Q1, Q2 = tok2(0, 9120), tok2(1, 9221), tok2(2, 1640)
    GR = [  # every step form of the same tokens — one hash a group (P4861 on: the owo arithmetic for every prompt row)
        [("4129 lanes one", Q0[:4129], [4129]), ("4129 dec 4096+33", Q0[:4129], [4096, 4129])],
        [("9120 lanes 7168+1952", Q0, [7168, 9120]), ("9120 eager 8192+928", Q0, [8192, 9120]),
         ("9120 eager 8192+896 + dec 32", Q0, [8192, 9088, 9120])],
        [("9221 lanes 7168+2053", Q1, [7168, 9221]), ("9221 8192+1024+5 dec", Q1, [8192, 9216, 9221])],
        [("1640 lanes one (part 52)", Q2, [1640]), ("1640 eager 960+680", Q2, [960, 1640]),
         ("1640 lanes 1600 (a 64-row lane: no SP) + dec 40", Q2, [1600, 1640])],
    ]
    say(f"[warm] forms: patches on: gdp_owo {E.patch_on('gdp_owo')} · pf_gdp_a8 {E.patch_on('pf_gdp_a8')} · "
        f"pf_ffn_a8 {E.patch_on('pf_ffn_a8')}")
    H0, HR = {}, {}
    for off in [()] + ([tuple(a.forms_off.split(","))] if a.forms_off else []):
        tag = f"{'/'.join(off)} off" if off else "defaults"
        nrep = 0
        for rep in range(max(1, a.forms_rep)):
            rt = tag + (f" rep {rep + 1}" if a.forms_rep > 1 else "")
            for g in GR:
                hs = []
                for nm, P, cuts in g:
                    h = sha(read(P, 0, cuts, off))
                    hs.append((nm, h))
                    if nm.startswith("1640 lanes one") and not off and not rep:
                        say(f"[warm] forms   {nm}: the last step {E.info()}")
                    if HR.setdefault((tag, nm), h) != h:
                        nrep += 1
                        forms_ok &= bool(off)
                        say(f"[warm] forms   {nm}: {rt} {h} ≠ rep 1 {HR[(tag, nm)]} (REPEAT DIFFERS)")
                    if not off:
                        H0.setdefault(nm, h)
                    elif H0.get(nm) != h:
                        forms_ok = False
                        say(f"[warm] forms   {nm}: {rt} {h} ≠ defaults {H0.get(nm)}")
                eq = len({h for _, h in hs}) == 1
                forms_ok &= eq
                say(f"[warm] forms {rt}: {' · '.join(f'{nm} {h}' for nm, h in hs)} → {'ALL SAME' if eq else 'DIFFERENT'}")
        if a.forms_rep > 1:
            say(f"[warm] forms {tag}: {a.forms_rep} repeats · {'every form one hash' if not nrep else f'{nrep} repeat hashes differ'}")
    say(f"[warm] forms: {'every step form the same bits' if forms_ok else 'A SPLIT (see above)'}")

if a.owo_all:
    Q0, Q1 = tok2(0, 9120), tok2(1, 9221)
    OFF = ("gdp_owo",)
    GR = [  # groups that must hash the same with P4861 off everywhere
        [("4129 lanes one", Q0[:4129], [4129]), ("4129 dec 4096+33", Q0[:4129], [4096, 4129])],
        [("9120 lanes 7168+1952", Q0, [7168, 9120]), ("9120 eager 8192+928", Q0, [8192, 9120]),
         ("9120 eager 8192+896 + dec 32", Q0, [8192, 9088, 9120])],
        [("9221 lanes 7168+2053", Q1, [7168, 9221]), ("9221 8192+1024+5 dec", Q1, [8192, 9216, 9221])],
    ]
    ok_all = True
    for g in GR:
        hs = [(nm, sha(read(P, 0, cuts, OFF))) for nm, P, cuts in g]
        eq = len({h for _, h in hs}) == 1
        ok_all &= eq
        say(f"[warm] owo-all {' · '.join(f'{nm} {h}' for nm, h in hs)} → {'ALL SAME' if eq else 'DIFFERENT'}")
    say(f"[warm] owo-all: {'P4861 off → every step form the same bits (P4861 the whole split)' if ok_all else 'a split remains with P4861 off'}")

if a.owo:
    def tok(i, n):
        r = (1999 * (i + 1)) % len(d)
        rot = d[r:] + d[:r]
        return (rot * (n // len(rot) + 2))
    X0, X1 = tok(0, 9221), tok(1, 9221)  # (the continuation: token t + 1 of the repeated text — the copy target)
    OFF = ("gdp_owo",)
    ARMS = [
        ("4129 lanes one", X0[:4129], [4129], ()),
        ("4129 lanes one, gdp_owo off", X0[:4129], [4129], OFF),
        ("4129 dec 4096+33", X0[:4129], [4096, 4129], ()),
        ("9120 lanes 7168+1952", X0[:9120], [7168, 9120], ()),
        ("9120 lanes 7168+1952, gdp_owo off", X0[:9120], [7168, 9120], OFF),
        ("9120 eager 8192+928", X0[:9120], [8192, 9120], ()),
        ("9221 lanes 7168+2053", X1[:9221], [7168, 9221], ()),
        ("9221 lanes 7168+2053, gdp_owo off", X1[:9221], [7168, 9221], OFF),
        ("9221 dec 8192+1024+5", X1[:9221], [8192, 9216, 9221], ()),
    ]
    H = {}
    for nm, P, cuts, off in ARMS:
        H[nm] = sha(read(P, 0, cuts, off))
        X = X0 if P[:64] == X0[:64] else X1
        am, ps = read_rows(P, 1, cuts, off)
        hit = sum(1 for t, p in zip(am, ps) if t == X[p + 1])
        say(f"[warm] owo {nm}: last row {H[nm]} · copy top-1 {hit}/{len(ps)} of its last rows (last: {am[-1]} vs {X[ps[-1] + 1]})")
    for x, y in ((1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7)):
        say(f"[warm] owo {ARMS[x][0]} vs {ARMS[y][0]}: {'same' if H[ARMS[x][0]] == H[ARMS[y][0]] else 'DIFFERENT'}")

if a.rt:
    ch = ext.chat(a.model)
    with open(os.path.join(HERE, "rt.txt")) as f:
        rt = ch.encode(f.read())
    N, K = 9120, 64
    assert len(rt) > N + 1, f"rt.txt: {len(rt)} tokens"
    say(f"[warm] rt: real text {len(rt):,} tokens, prompt {N:,}, the last {K} rows scored against the text's next tokens")

    def rt_rows(cuts, off=()):
        was = {p: E.patch_on(p) for p in off}
        for p in off:
            E.patch(p, False)
        E.reset(1)
        s0 = 0
        for c in cuts[:-1]:
            ids, pos = rows(rt, s0, c)
            E.fill(iface.PROMPT, ids, pos, [1], [0, len(ids)], [rt[c]])
            s0 = c
        ids, pos = rows(rt, s0, N)
        n = len(ids)
        lg = E.step(iface.LAST, ids, pos, [1], [0, n], False, list(range(n - K, n))).cpu().float()
        for p, v in was.items():
            E.patch(p, v)
        return lg

    tgt = torch.tensor(rt[N - K + 1:N + 1])
    RA = [("lanes 7168+1952", [7168, N], ()), ("lanes 7168+1952 gdp_owo off", [7168, N], ("gdp_owo",)),
          ("eager 8192+928", [8192, N], ()), ("dec 8192+864+64", [8192, N - K, N], ())]
    L = {}
    for nm, cuts, off in RA:
        lg = rt_rows(cuts, off)
        L[nm] = lg
        lp = torch.log_softmax(lg, -1)
        nll = float(-lp.gather(1, tgt[:, None]).mean())
        t1 = float((lg.argmax(-1) == tgt).float().mean())
        t5 = float((lg.topk(5, -1).indices == tgt[:, None]).any(-1).float().mean())
        say(f"[warm] rt {nm}: NLL {nll:.4f} · top-1 {t1:.3f} · top-5 {t5:.3f} · last row {sha(lg[-1].contiguous())}")
    names_ = [x[0] for x in RA]
    for i in range(len(names_)):
        for j in range(i + 1, len(names_)):
            p, q = torch.log_softmax(L[names_[i]], -1), torch.log_softmax(L[names_[j]], -1)
            k = (p.exp() * (p - q)).sum(-1)
            same_ = torch.equal(L[names_[i]], L[names_[j]])
            say(f"[warm] rt {names_[i]} vs {names_[j]}: {'bitwise same' if same_ else f'KL mean {float(k.mean()):.3g} max {float(k.max()):.3g}, top-1 agree {float((L[names_[i]].argmax(-1) == L[names_[j]].argmax(-1)).float().mean()):.3f}'}")

if a.owo or a.rt or a.owo_all:
    E.close()
    sys.exit(0)

if a.bisect:
    def tok(i, n):
        r = (1999 * (i + 1)) % len(d)
        rot = d[r:] + d[:r]
        return (rot * (n // len(rot) + 1))[:n]
    P0, P1 = tok(0, 9120), tok(1, 9221)
    ARMS = [  # (name, tokens, cuts, patches off) — pairs compared below
        ("9120 lanes 7168+1952", P0, [7168, 9120], ()),
        ("9120 eager 7168+1952 (pf_lanes off)", P0, [7168, 9120], ("pf_lanes",)),
        ("9120 cold no-ckpt 8192+928", P0, [8192, 9120], ()),
        ("9120 8192+500+428 eager", P0, [8192, 8692, 9120], ()),
        ("5000 lanes 3072+1928", P0, [3072, 5000], ()),
        ("5000 eager 4096+904", P0, [4096, 5000], ()),
        ("4129 lanes one", P0, [4129], ()),
        ("4129 dec 4096+33", P0, [4096, 4129], ()),
        ("9221 lanes 7168+2053", P1, [7168, 9221], ()),
        ("9221 8192+1024+5 dec (no restore)", P1, [8192, 9216, 9221], ()),
    ]
    H = {}
    for nm, P, cuts, off in ARMS:
        H[nm] = sha(read(P, 0, cuts, off))
        say(f"[warm] bisect {nm}: {H[nm]}")
    for x, y in ((0, 1), (0, 2), (2, 3), (4, 5), (6, 7), (8, 9)):
        say(f"[warm] bisect {ARMS[x][0]} vs {ARMS[y][0]}: {'same' if H[ARMS[x][0]] == H[ARMS[y][0]] else 'DIFFERENT'}")
    E.close()
    sys.exit(0)

bad = []
for i, n in enumerate(LENS):
    r = (1999 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    P = (rot * (n // len(rot) + 1))[:n]
    lc, q, got = cold(P, 0, 0)
    tc, gc = first(0)
    qr = E.ckpt_restore(0, 0)  # (a buffer restores into the slot that saved it: the server's warm read)
    lw = last(P, 0, qr)
    tw, gw = first(0)
    E.reset(2)
    fill(P, 2, LANES0)
    ll = last(P, 2, LANES0)
    tl, gl = first(2)
    ok = [got == [q] and qr == q, same(lc, lw), tc == tw, same(gc, gw)]
    if a.sel:
        arms = {"cold": lc, "warm": lw, "lanes": ll}
        for nm, off in (("lanes fk-off", ("dsa_fk",)), ("lanes fk-off thr-off", ("dsa_fk", "dsa_thr"))):
            was = {p: E.patch_on(p) for p in off}
            for p in off:
                E.patch(p, False)
            E.reset(2)
            fill(P, 2, LANES0)
            arms[nm] = last(P, 2, LANES0)
            for p, v in was.items():
                E.patch(p, v)
        import hashlib
        hs = {k: hashlib.sha256(v.contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:12] for k, v in arms.items()}
        say(f"[warm]   {n} last-row logits sha: " + " · ".join(f"{k} {h}" for k, h in hs.items()))
    say(f"[warm] {n} rows: cold {CH} + {n - CH} (point {q}, saved {got}) · warm restore {qr} + {n - qr} · lanes "
        f"{LANES0} + {n - LANES0}")
    for nm, (x, t, g) in (("warm", (lw, tw, gw)), ("lanes", (ll, tl, gl))):
        say(f"[warm]   cold vs {nm}: last-row logits {'same' if same(lc, x) else 'DIFFERENT'}"
            f"{'' if same(lc, x) else f' (max |d| {float((lc - x).abs().max()):.3g}, KL {kl(lc, x):.3g})'} · first token "
            f"{tc}{'' if t == tc else ' vs ' + str(t)} · next decode-step logits {'same' if same(gc, g) else 'DIFFERENT'}")
    say(f"[warm]   warm vs lanes: last-row logits {'same' if same(lw, ll) else 'DIFFERENT'}"
        f"{'' if same(lw, ll) else f' (max |d| {float((lw - ll).abs().max()):.3g})'} · next decode-step logits "
        f"{'same' if same(gw, gl) else 'DIFFERENT'}")
    if not all(ok):
        bad.append(str(n))
    if a.taps and i == 0:
        w = n - q
        E.reset(3)
        fill(P, 3, CH)
        ids, pos = rows(P, CH, n)
        E.set_taps(list(range(q - CH, n - CH)))
        E.last_ckpts(iface.LAST, ids, pos, [3], [0, len(ids)], [q], [1])
        ta = {k: v.clone() for k, v in E.taps().items()}
        E.set_taps([])
        E.ckpt_restore(3, 1)
        ids, pos = rows(P, q, n)
        E.set_taps(list(range(w)))
        le = E.step(iface.LAST, ids, pos, [3], [0, w], False, []).cpu()[0]
        tb = {k: v.clone() for k, v in E.taps().items()}
        E.set_taps([])
        say(f"[warm]   taps: warm step eager ({w} rows) vs cold: last-row logits {'same' if same(lc, le) else 'DIFFERENT'}"
            f" · vs the warm decode path {'same' if same(lw, le) else 'DIFFERENT'} · {len(ta)} / {len(tb)} keys")

        def order(k):
            b = k.split(".")[0]
            return (int(b[1:]) if b[:1] == "b" and b[1:].isdigit() else (-1 if k.startswith("embed") else 10**6), k)

        shown = 0
        for k in sorted(set(ta) | set(tb), key=order):
            if k not in ta or k not in tb:
                say(f"[warm]     {k}: only in {'cold' if k in ta else 'warm'}")
                continue
            x, y = ta[k].cpu(), tb[k].cpu()
            if x.shape != y.shape:
                say(f"[warm]     {k}: shapes {tuple(x.shape)} / {tuple(y.shape)}")
                continue
            if not same(x, y):
                dr = [j for j in range(x.shape[0]) if not torch.equal(x[j], y[j])]
                md = float((x.float() - y.float()).abs().max()) if x.dtype != torch.int32 else float("nan")
                say(f"[warm]     {k}: DIFFERENT rows {dr[:8]}{'…' if len(dr) > 8 else ''} ({len(dr)}/{x.shape[0]}) max |d| {md:.3g}")
                shown += 1
                if shown >= 24:
                    break
if not forms_ok:
    bad.append("forms")
say(f"[warm] world {a.world} · {'ALL IDENTICAL (cold = warm, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)

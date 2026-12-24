#!/usr/bin/env python3
"""test_pack_cpu.py <test_cpu root> [--quant <quant/m5f>] [--scratch <dir>] (Mac CPU, plus/.venv, python -I -B; no GPU,
no exllamav3, no weights) — this folder's Python side on the conversion's tiny Flash pack in the real storage form: the
tensor table, the reference forward's pack install and its dump path. One run, prints ALL OK.

Input: the folder quant/m5f/convert/test_cpu.py <root> made (run once beforehand, read only here): its C pack (--trunk
exl3, one node: every kind EXL3, head 6, MTP 4; with the draft-head patch also output_draft 4), C's uncensored folder
(C/pack-ablit: attach.py's index re-pointing 16 keys to model-ablit.safetensors), C's quantized stream (C/dump), the tiny
checkpoint and calibration rows. Imported, not changed: quant/m5f/convert/{cvlib.py (FakeQuant: the fake trellis and its
decode), layout.py, test_cpu.py (dumps)}, quant/m5f/sim/bytesmem.py; the real checkpoint headers quant/m5f/ckpt-meta.

  a  table over C's pack at world 2 (tools/tensor_table.py table_pack; TILE 16 — the tiny shapes are not 128-multiples,
     b checks 128 on Flash's): every tensor's (tp, lin) = the contract written out here (the stream's TP2 rules, not
     the table's code); every EXL3 linear's rank shapes (out: trellis [in/16, out/16W, 16K] + svh [out/W], suh whole;
     in: trellis [in/16W, out/16, 16K] + suh [in/W], svh whole); every out / in linear's rank slices decode (FakeQuant)
     to the whole linear's columns / rows; the uncensored folder: the re-pointed keys' rows read from model-ablit at
     their offsets, bytes = the shard's tensors (≠ the stock copies)
  b  --synth on the real headers (plan experts 3.0, trunk 4, head 6, draft head 4, indexer 6, MTP 4): the encoded set =
     layout.encoded_of(·, mtp, trunk) over the real index (+ output_draft); counts (EXL3 linears, natives); every split of
     an EXL3 linear a multiple of 128 a rank (TILE 128); the checkpoint's group sums against sim.md's header sums
     (experts 200.81 · trunk 24.97 · head 2.75 · embed 2.75 · MTP experts 5.58 · vision 3.16 GiB); the per-rank groups against
     sim/bytesmem.py's formulas at the same widths; trunk EXL3 weights against conv.md's 13.25B
  c  tools/ref/m5f_fwd.py = quant/m5f/model/m5f.py byte for byte (its header's sha256); m5f_ref.PackModel on C's pack with the FakeQuant decoder, TP1: C's quantized stream after every block, bit for bit
     (test_cpu G through this folder's install, not test_cpu's)
  d  m5f_ref.main on C's pack (FakeQuant decoder, TP2 rounding, one prompt, 2 decode steps, 3 drafts): the dump files
     with every key engine/tests/gate.py reads; the draft logits from output_draft (its own 4-bit parts, decoded)
  e  the engine–reference gap of one EXL3 linear at Flash's rank shapes (exl3_ref.py, random trellis, mul1): the
     engine's rotated-basis form (xh = fp16(H(x·suh)/√128) @ W', H · svh) and this reference's dense decode (x @ fp16 W)
     each against fp64 of the same math — printed (rel rms), no pass rule beyond finite"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "ref"))
import tensor_table as TT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root", help="quant/m5f/convert/test_cpu.py's output folder")
ap.add_argument("--quant", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))),
                                                "quant", "m5f"), help="quant/m5f (convert/, sim/, model/, ckpt-meta/)")
ap.add_argument("--scratch", default="", help="outputs (default <root>/pack_cpu, removed at the end)")
a = ap.parse_args()
Q = os.path.abspath(a.quant)
sys.path.insert(0, os.path.join(Q, "convert"))
sys.path.insert(1, os.path.join(Q, "sim"))
import cvlib as CV  # noqa: E402
import layout as LY  # noqa: E402

ROOT = os.path.abspath(a.root)
PACK = os.path.join(ROOT, "C", "pack")
OUT = os.path.abspath(a.scratch or os.path.join(ROOT, "pack_cpu"))
os.makedirs(OUT, exist_ok=True)
FQ = CV.FakeQuant(torch.device("cpu"))
RES = {}
t00 = time.time()


def say(*x):
    print(*x, flush=True)


def tensors(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


# ================================================================================================ a the table on C
# the contract (the stream's TP2 rules), written independently of tensor_table.py: name regex → (tp of each part, lin)
EX = r"(trellis|suh|svh|mul1)"
OUT_L = {"trellis": "d1", "svh": "d0", "suh": "rep", "mul1": "rep"}
IN_L = {"trellis": "d0", "suh": "d0", "svh": "rep", "mul1": "rep"}
REP_L = {p: "rep" for p in TT.PARTS}


def contract(name, pattern):
    """→ (tp, lin) the stream's rules give a tensor of the pack"""
    m = re.fullmatch(r"(.+)\." + EX, name)
    if m:
        key, part = m.group(1), m.group(2)
        lm = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        q = lm.group(2) if lm else key
        gdp = lm is not None and pattern[int(lm.group(1))] == "M"
        if key in ("output", "output_draft"):
            rule = "out"
        elif key == "mtp_linear":
            rule = "in"
        elif re.fullmatch(r"attention\.(wq|wk|wv|wo_gate)", q) and gdp:
            rule = "out"
        elif q == "attention.wo" and gdp:
            rule = "in"
        elif re.search(r"(shared_experts|ffn\.ffn)\.w1$|experts\.\d+\.w1$", key):
            rule = "out"
        elif re.search(r"(shared_experts|ffn\.ffn)\.w2$|experts\.\d+\.w2$", key):
            rule = "in"
        elif re.search(r"attention\.(wq|wk|wv|wo|indexer\.wq_b)$|routed_expert_(down|up)_proj$", key):
            rule = "rep"                                               # DSA (main and MTP), indexer wq_b, latent
        else:
            raise AssertionError(f"contract: no rule for {name}")
        return {"out": OUT_L, "in": IN_L, "rep": REP_L}[rule][part], rule
    if name == "tok_embeddings.weight":
        return "d0", "-"
    if name.startswith(TT.VISION):  # (the column split: tensor_table.py vision_rule)
        return TT.vision_rule(name)[3:], "-"
    if re.fullmatch(r"layers\.\d+\.attention\.(w_decay|w_beta|[qkv]_conv1d|o_norm)\.weight|"
                    r"layers\.\d+\.attention\.decay\.(A_log|dt_bias)", name):
        return "d0", "-"
    return "rep", "-"          # norms, connection scalars, router, routed_expert_norm, indexer natives, mtp norms


def table_on_C():
    params = json.load(open(os.path.join(PACK, "params.json")))
    params["vision_encoder"] = dict(params["vision_encoder"], num_hidden_layers=0)  # (the tiny tower: no layers)
    TT.TILE = 16
    rows, G, note = TT.table_pack(PACK, params=params, world=2)
    pat = params["hybrid_layer_pattern"]
    bad = [(r["name"], r["tp"], r["lin"], contract(r["name"], pat)) for r in rows
           if (r["tp"], r["lin"]) != contract(r["name"], pat)]
    assert not bad, bad[:6]
    assert any(r["name"] == "output_draft.trellis" for r in rows), "C's pack has no output_draft (the patch not in?)"
    by = {r["name"]: r for r in rows}
    T = {}
    for fn in sorted({r["file"] for r in rows}):
        T.update({k: v for k, v in tensors(os.path.join(PACK, fn)).items() if k in by and by[k]["file"] == fn})
    keys = sorted({r["name"].rsplit(".", 1)[0] for r in rows if r["lin"] != "-"})
    n_out = n_in = n_rep = 0
    for key in keys:
        lin = by[key + ".trellis"]["lin"]
        tr = T[key + ".trellis"]
        kin, kout, w16 = tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2]
        loc = {p: [TT.local_shape(by[f"{key}.{p}"], rk) for rk in range(2)] for p in TT.PARTS}
        full = FQ.decode_parts({p: T[f"{key}.{p}"] for p in TT.PARTS}, kin, kout).float()       # (in, out)
        if lin == "rep":
            assert all(loc["trellis"][rk] == [kin // 16, kout // 16, w16] for rk in range(2)), (key, loc)
            n_rep += 1
            continue
        parts = []
        for rk in range(2):
            if lin == "out":
                want = {"trellis": [kin // 16, kout // 32, w16], "svh": [kout // 2], "suh": [kin], "mul1": []}
                sl = slice(rk * kout // 2, (rk + 1) * kout // 2)
                ot = {"trellis": T[key + ".trellis"][:, rk * kout // 32:(rk + 1) * kout // 32], "suh": T[key + ".suh"],
                      "svh": T[key + ".svh"][sl], "mul1": T[key + ".mul1"]}
                parts.append(FQ.decode_parts(ot, kin, kout // 2).float())
            else:
                want = {"trellis": [kin // 32, kout // 16, w16], "suh": [kin // 2], "svh": [kout], "mul1": []}
                sl = slice(rk * kin // 2, (rk + 1) * kin // 2)
                ot = {"trellis": T[key + ".trellis"][rk * kin // 32:(rk + 1) * kin // 32], "suh": T[key + ".suh"][sl],
                      "svh": T[key + ".svh"], "mul1": T[key + ".mul1"]}
                parts.append(FQ.decode_parts(ot, kin // 2, kout).float())
            got = {p: loc[p][rk] for p in TT.PARTS}
            assert got == want, (key, lin, rk, got, want)
        whole = torch.cat(parts, 1 if lin == "out" else 0)
        assert torch.equal(whole, full), (key, lin)
        n_out += lin == "out"
        n_in += lin == "in"
    # the uncensored folder: the re-pointed keys from the sidecar shard
    ab = os.path.join(ROOT, "C", "pack-ablit")
    rows_ab, _, note_ab = TT.table_pack(ab, params=params, world=2)
    wm_s = json.load(open(os.path.join(PACK, TT.INDEX)))["weight_map"]
    wm_a = json.load(open(os.path.join(ab, TT.INDEX)))["weight_map"]
    moved = sorted(k for k in wm_a if wm_a[k] != wm_s[k])
    shard = tensors(os.path.join(ab, "model-ablit.safetensors"))
    assert moved and set(moved) == set(shard), (len(moved), len(shard))
    byab = {r["name"]: r for r in rows_ab}
    ndiff = 0
    for k in moved:
        r = byab[k]
        assert r["file"] == "model-ablit.safetensors", (k, r["file"])
        with open(os.path.join(ab, r["file"]), "rb") as f:
            f.seek(r["offset"])
            raw = f.read(r["nbytes"])
        assert raw == shard[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(), k
        ndiff += raw != T[k].contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    assert ndiff > 0, "the sidecar's bytes equal the stock copies everywhere"
    tot = [sum(v[k] for v in G.values()) for k in range(2)]
    say(f"a  table on C's pack (TP2, {note}): {len(rows)} tensors, every (tp, lin) = the contract; EXL3 linears {len(keys)} "
        f"(out {n_out} · in {n_in} · rep {n_rep}): rank shapes as the rules, every out / in linear's two rank slices decode "
        f"to the whole; per rank {tot[0] / 1e6:.2f} / {tot[1] / 1e6:.2f} MB; uncensored folder ({note_ab}): {len(moved)} "
        f"keys read from model-ablit at their offsets = the shard ({ndiff} differ from the stock copies)")
    TT.TILE = 128
    RES["table_C"] = "ok"


# ================================================================================================ b --synth on Flash
SIM_SUMS = {"experts": 200.81, "trunk": 24.97, "head": 2.75, "embed": 2.75, "MTP experts": 5.58, "vision": 3.16}  # sim.md
# (sim/test_cpu.py's groups: trunk = every non-expert tensor of layers.* + norm + readout; MTP experts alone)


def synth_real():
    meta = os.path.join(Q, "ckpt-meta")
    hdr = os.path.join(meta, "m5f-headers.json")
    params = json.load(open(os.path.join(meta, "params.json")))
    plan = {"experts": 3.0, "trunk": 4, "head": 6, "draft_head": 4, "indexer_wq_b": 6, "mtp": 4, "mtp_experts": 4}
    rows, G = TT.table_synth(hdr, params, plan, world=2)
    idx = json.load(open(os.path.join(meta, TT.INDEX)))["weight_map"]
    mine = {TT.encoded(k) for k in idx} - {None}
    theirs = {LY.encoded_of(k, True, True) for k in idx} - {None}
    assert mine == theirs, sorted(mine ^ theirs)[:6]
    keys = {r["name"].rsplit(".", 1)[0] for r in rows if r["lin"] != "-"}
    assert keys == mine | {"output_draft"}, sorted(keys ^ (mine | {"output_draft"}))[:6]
    n_exp = sum(1 for k in keys if ".experts." in k)
    nat = [r for r in rows if r["lin"] == "-"]
    n_orig = len(idx)
    enc_orig = sum(1 for k in idx if TT.encoded(k) or (k.endswith(".weight_scale") and TT.encoded(k[:-6])))
    assert len(nat) == n_orig - enc_orig, (len(nat), n_orig, enc_orig)
    assert n_exp == (36 + 1) * 512 * 2, n_exp
    for r in rows:                                          # every EXL3 split a multiple of 128 a rank
        if r["lin"] in ("out", "in") and r["name"].endswith(".trellis"):
            n = r["dims"][1] * 16 if r["lin"] == "out" else r["dims"][0] * 16
            assert n % 256 == 0, (r["name"], n)
    # the checkpoint's group sums (as stored) against sim.md's
    h = json.load(open(hdr))
    sums = dict.fromkeys(list(SIM_SUMS) + ["MTP rest"], 0)
    for f, d in h.items():
        for k, v in d.items():
            if k == "__metadata__":
                continue
            nb = v["data_offsets"][1] - v["data_offsets"][0]
            g = ("vision" if k.startswith(TT.VISION) else ("MTP experts" if ".experts." in k else "MTP rest")
                 if k.startswith("mtp") else "head" if k == "output.weight"
                 else "embed" if k == "tok_embeddings.weight" else "experts" if ".experts." in k else "trunk")
            sums[g] += nb
    off = {g: (sums[g] / 2**30, SIM_SUMS[g]) for g in SIM_SUMS if abs(sums[g] / 2**30 - SIM_SUMS[g]) > 0.006}
    assert not off, off
    # per rank against sim/bytesmem.py at the same widths
    import bytesmem as BM
    nb, _ = BM.node_bytes(hdr)
    GG = TT.group_bytes(rows)
    cmp = {"experts": (GG["experts"][0], 36 * 512 * BM.expert_rank_bytes(3.0)),
           "head 6": (GG["head 6"][0], BM.head_rank(6, nb)), "draft head 4": (GG["draft head 4"][0], BM.head_rank(4, nb)),
           "MTP": (GG["MTP"][0], BM.mtp_trunk_rank(4, nb) + 512 * BM.expert_rank_bytes(4.0)),
           "vision": (GG["vision"][0] + GG["vision"][1], nb["vision"]["rank0"]), "embed": (GG["embed"][0], nb["embed"]["rank0"])}
    rel = {g: abs(x - y) / y for g, (x, y) in cmp.items()}
    assert all(v < 2e-3 for v in rel.values()), rel
    tw = sum(math.prod(r["dims"][:2]) * 256 for r in rows if r["name"].endswith(".trellis") and r["block"] in
             ("gdp", "dsa", "indexer", "latent", "shared", "dense"))
    tot = [sum(v[k] for v in G.values()) for k in range(2)]
    say(f"b  --synth on the real headers: encoded set = layout.encoded_of over the index ({len(mine)}, + output_draft); "
        f"EXL3 linears {len(keys)} (experts {n_exp}, trunk / head / MTP {len(keys) - n_exp}), natives {len(nat)}; every "
        f"out / in split a multiple of 128 a rank; checkpoint sums = sim.md's (" +
        " · ".join(f"{g} {sums[g] / 2**30:.2f}" for g in SIM_SUMS) + f" GiB; MTP rest {sums['MTP rest'] / 2**30:.2f}); per rank vs bytesmem: " +
        " · ".join(f"{g} {cmp[g][0] / 2**30:.3f}/{cmp[g][1] / 2**30:.3f}" for g in cmp) +
        f" GiB (max rel {max(rel.values()):.1e}: the head's suh is whole on a rank here, halved there); trunk EXL3 weights "
        f"{tw / 1e9:.2f}B (conv.md 13.25B); per rank {tot[0] / 2**30:.2f} / {tot[1] / 2**30:.2f} GiB")
    RES["synth"] = "ok"


# ================================================================================================ c the install = C's stream
def stream_C():
    import hashlib
    src = open(os.path.join(HERE, "ref", "m5f_fwd.py"), "rb").read()
    body = src.split(b"# ---- vendored below ----\n", 1)[1]
    want = open(os.path.join(Q, "model", "m5f.py"), "rb").read()
    assert body == want, "tools/ref/m5f_fwd.py is not quant/m5f/model/m5f.py any more: copy it again"
    assert hashlib.sha256(body).hexdigest()[:16] in src.split(b"# ---- vendored below ----")[0].decode()
    import m5f_fwd as FWD
    import m5f_ref as REF
    import test_cpu as TC
    ck = REF.PackCkpt([PACK])
    M = REF.PackModel(ck, FQ.recon, dev="cpu", tp=1)
    C_ = TC.dumps(os.path.join(ROOT, "C", "dump"))
    rows = torch.load(os.path.join(ROOT, "calib.pt"))["rows"]
    Rw = FWD.Rows([r.numel() for r in rows])
    S = M.embed(torch.cat(rows))
    for b in range(len(M.blocks)):
        L = M.layer(b)
        S = M.block(L, S, Rw)
        assert torch.equal(S.view(torch.uint8), C_[b][0]["S"].view(torch.uint8)), f"block {b}"
        L.free()
    say(f"c  m5f_ref.PackModel (FakeQuant decoder, TP1) on C's pack: C's quantized stream after all {len(M.blocks)} blocks, "
        f"bit for bit ({len(M.enc)} EXL3 linears installed from the pack, {Rw.N} tokens)")
    RES["stream"] = "ok"


# ================================================================================================ d the dump path
GATE_KEYS = ("ids", "pos_sel", "logits_sel", "hidden", "embed")
GATE_TAPS = ("mix.in", "mix.out", "res")


def dumps_d():
    import m5f_ref as REF
    rows = torch.load(os.path.join(ROOT, "calib.pt"))["rows"]
    ids = rows[2][:40].tolist()
    pj = os.path.join(OUT, "prompts.json")
    json.dump({"t": ids}, open(pj, "w"))
    od = os.path.join(OUT, "ref")
    rc = REF.main(["--pack", PACK, "--prompts", pj, "--out", od, "--names", "t", "--decode", "2", "--drafts", "3",
                   "--tp", "2", "--dev", "cpu"], decoder=FQ.recon)
    assert rc == 0
    D, G, F = (tensors(os.path.join(od, f"t{x}.safetensors")) for x in ("", ".gen", ".draft"))
    meta = json.load(open(os.path.join(od, "meta.json")))
    nb = len(meta["blocks"])
    miss = [k for k in GATE_KEYS if k not in D] + [f"b{b}.{t}" for b in range(nb) for t in GATE_TAPS if f"b{b}.{t}" not in D]
    moe = [b for b, x in enumerate(meta["blocks"]) if x[1] == "moe"]
    miss += [f"b{b}.moe.{t}" for b in moe for t in ("ids", "lat", "routed", "shared", "c") if f"b{b}.moe.{t}" not in D]
    miss += [k for k in ("gen_ids", "gen_logits") if k not in G] + [k for k in ("rows", "bonus", "drafts", "logits") if k not in F]
    assert not miss, miss
    assert D["ids"].tolist() == ids and D["pos_sel"].tolist() == REF.sel_positions(len(ids))
    assert G["gen_ids"].numel() == 3 and F["drafts"].shape == (3, 3) and F["logits"].shape[:2] == (3, 3)
    ck = REF.PackCkpt([PACK])
    M = REF.PackModel(ck, FQ.recon, dev="cpu", tp=2)
    t = M.top()
    dp = {p: ck.get(f"output_draft.{p}", "cpu") for p in TT.PARTS}
    assert t["head_draft"] is not t["head"] and dp["trellis"].shape[-1] == 64 and \
        ck.get("output.trellis", "cpu").shape[-1] == 96, "output_draft not the 4-bit copy beside the 6-bit head"
    assert torch.equal(t["head_draft"], FQ.recon(dp, t["head"].shape[1], t["head"].shape[0]).t())
    # (FakeQuant's code is 2 bits at any width: the two heads decode alike here; the real ones differ)
    nrp = sum(bool(getattr(x, "rp", False)) for b in range(nb) for x in M.layer(b).W.values() if hasattr(x, "wT"))
    say(f"d  m5f_ref.main (FakeQuant, TP2 rounding, 40-token prompt, 2 decode steps, 3 drafts): t / .gen / .draft written "
        f"with every key gate.py reads ({len(D)} / {len(G)} / {len(F)} tensors), draft logits from output_draft (its own "
        f"4-bit parts); {nrp} row-parallel trunk linears rounded per rank; greedy {meta['results']['t']['gen']}, drafts "
        f"{meta['results']['t']['drafts']}")
    RES["dumps"] = "ok"


# ================================================================================================ e the gap
def gap_e():
    import exl3_ref as X
    g = torch.Generator().manual_seed(7)
    lut = X.mul1_lut()
    Hm = torch.ones(1, 1, dtype=torch.float64)
    while Hm.shape[0] < 128:
        Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
    s = 128 ** -0.5

    def had64(x):                                   # fp64 H128 over blocks of the last dim, normalized
        sh = x.shape
        return (x.reshape(-1, sh[-1] // 128, 128) @ Hm).reshape(sh) * s

    lines = []
    for name, kin, kout, K in (("GDP wq (rank half)", 5632, 2560, 4), ("expert w2 (rank half)", 3584, 1536, 3),
                               ("head (4096 columns)", 5632, 4096, 6)):
        w16 = 16 * K
        tr = torch.randint(-32768, 32768, (kin // 16, kout // 16, w16), generator=g, dtype=torch.int32).to(torch.int16)
        suh = ((torch.rand(kin, generator=g) + 0.5) * torch.sign(torch.rand(kin, generator=g) - 0.5)).half()
        svh = ((torch.rand(kout, generator=g) + 0.5) * 0.01 * torch.sign(torch.rand(kout, generator=g) - 0.5)).half()
        wp = X.wprime(tr, lut)
        x = torch.randn(64, kin, generator=g).bfloat16()
        y64 = had64(had64(x.double() * suh.double()) @ wp.double()) * svh.double()
        Wd = (had64(had64(wp.double().t()).t()) * suh.double()[:, None] * svh.double()[None, :])   # (in, out) exact
        y_eng = X.linear(x, {"wp": wp, "suh": suh, "svh": svh}).double()
        y_ref = (x.float() @ Wd.half().float()).double()

        def rr(a_, b_):
            return float((a_ - b_).norm() / b_.norm())
        r_e, r_r, r_er = rr(y_eng, y64), rr(y_ref, y64), rr(y_eng, y_ref)
        bf_e = rr(y_eng.bfloat16().double(), y_ref.bfloat16().double())
        assert all(math.isfinite(v) for v in (r_e, r_r, r_er))
        lines.append(f"{name} [{kin}→{kout}] K{K}: engine form {r_e:.1e} · dense fp16 decode {r_r:.1e} vs fp64; "
                     f"engine vs reference {r_er:.1e} (after bf16 output rounding {bf_e:.1e})")
    say("e  one EXL3 linear, rel rms (random trellis, x bf16 N(0,1), 64 rows):\n   " + "\n   ".join(lines))
    RES["gap"] = "ok"


table_on_C()
synth_real()
stream_C()
dumps_d()
gap_e()
if not a.scratch:
    shutil.rmtree(OUT)
say(f"ALL OK ({time.time() - t00:.1f} s) {RES}")

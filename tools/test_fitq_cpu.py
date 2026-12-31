#!/usr/bin/env python3
"""test_fitq_cpu.py <FITQ pack folder> (Mac CPU, stdlib only, no GPU, no weights) — tools/tensor_table.py's FITQ 2.0 form
on a pack's real headers. The folder needs config.json, fitq_manifest.json, model.safetensors.index.json and the
shards' headers (a header-only copy is enough: 8-byte length + JSON, the data cut off). One run, prints ALL OK.

  a  every record classified: the rows = 3,291 exact (as stored) + each packed record's streams / s_row / out_signs
     (rot_out > 1) / sign_in rows; every header tensor of the index read; the code table (36,864 fq3p5 routed experts,
     fq5 trunk, fq6 head + indexer wq_b), units the codes' constants, rotations 128 / 128 (head 128 / 1)
  b  the contract, written out here independently of the table's code: per linear class its split (out | in | rep) and
     per part the rule (out: streams d1, s_row d0, out_signs d0, sign_in rep; in: streams d0, sign_in d0, s_row and
     out_signs rep); natives and the kept MTP layer as the EXL3 pack's table places them (tp / load of the same names)
  c  rank shapes: every split linear's two rank slices add up to the whole (streams tiles, s_row, sign words), each a
     whole number of 128-blocks; a routed expert's w1 output range on rank r = its w2 input range on rank r (the
     hidden a rank owns); the uneven splits exactly the routed experts of the pruned layers whose width is not
     2 × 128-blocks (14 6272, 23 6016, 28 5248, 30 6528: rank 0 ⌊nb/2⌋ blocks, rank 1 the rest), every other layer even
  d  shared signs: every user of a signs record reads the record's bytes (same file and offset); the shared uses
     (q / k / v (/ gate) of a mixer, a layer's expert gate_up) and the per-expert down records
  e  per-rank bytes: rank sums of the table = whole tensors (rep counted on both), and the load_model part (all but the
     MTP layer and the vision tower) printed per rank
  f  the drafter sidecar (tools/drafter_nvfp4.py, module doc "Drafter sidecar" of the table): a temporary folder of
     links to the same headers + a header-only sidecar written here (the tool's key set and shapes) + drafter.json → every
     row not of the drafter identical to the plain table's; each replaced BF16 record kept as <key>.bf16 (P3271: its
     place, dtype and split, block mtp_bf16, load bf16); the 10 BF16 MTP linears replaced by their NVFP4 rows (U8 /
     F8_E4M3 / F32, load e2m1 / e4m3 / f32) with the BF16 record's split (mtp_linear d1, shared w1 d0 / w2 d1, the rest
     rep; weight_scale_2 rep), output_draft d0 (131,072 rows a rank); rank shapes; per-rank bytes of the drafter rows
     against the BF16 records they replace"""
import json
import os
import re
import struct
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tensor_table as TT  # noqa: E402

PACK = os.path.abspath(sys.argv[1])
fails = []


def ok(c, what):
    if not c:
        fails.append(what)
        print("FAIL", what, flush=True)


rows, G, note = TT.table_fitq(PACK, world=2)
print("[a]", note)
R = {r["name"]: r for r in rows}
ok(len(R) == len(rows), "a: row names unique")
man = json.load(open(os.path.join(PACK, "fitq_manifest.json")))["tensors"]
cfg = json.load(open(os.path.join(PACK, "config.json")))

# ---- a
kinds = defaultdict(int)
for v in man.values():
    kinds[v["kind"]] += 1
exact = [r for r in rows if r["lin"] == "-"]
ok(len(exact) == kinds["exact"] == 3291, f"a: exact rows {len(exact)} / records {kinds['exact']}")
want_rows = 0
codes = defaultdict(lambda: defaultdict(int))
for n, v in man.items():
    if v["kind"] != "packed":
        continue
    want_rows += 3 + (v["rot_out"] > 1)
    cl = re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", n))
    codes[cl][v["code"]] += 1
fitq_rows = [r for r in rows if r["lin"] != "-"]
ok(len(fitq_rows) == want_rows, f"a: FITQ rows {len(fitq_rows)}, want {want_rows}")
ok(all(r["load"] == "fitq" for r in fitq_rows), "a: load fitq")
want_codes = {"layers.N.experts.N.gate_up": "fq3p5", "layers.N.experts.N.down": "fq3p5", "output.weight": "fq6",
              "layers.N.attention.indexer.wq_b.weight": "fq6"}
for cl, c in sorted(codes.items()):
    ok(list(c) == [want_codes.get(cl, "fq5")], f"a: code of {cl} {dict(c)}")
ok(sum(codes["layers.N.experts.N.gate_up"].values()) == 36 * 512, "a: 36 × 512 routed gate_up")
idx = json.load(open(os.path.join(PACK, "model.safetensors.index.json")))["weight_map"]
src = {(r["file"], r["offset"]) for r in rows}
ok(len(src) == len(idx), f"a: distinct tensors read {len(src)} = index {len(idx)}")

# ---- b  the contract (independent of the table's code)
OUT_P = {"streams": "d1", "s_row": "d0", "out_signs": "d0", "sign_in": "rep"}
IN_P = {"streams": "d0", "sign_in": "d0", "s_row": "rep", "out_signs": "rep"}
CLASS = [  # (regex on our key, split)
    (r"layers\.\d+\.attention\.(wq|wk|wv|wo_gate)", None),     # GDP out / DSA rep (by the pattern below)
    (r"layers\.\d+\.attention\.wo", None),                      # GDP in / DSA rep
    (r"layers\.\d+\.attention\.indexer\.wq_b", "rep"),
    (r"layers\.\d+\.routed_expert_(down|up)_proj", "rep"),
    (r"layers\.\d+\.(shared_experts|ffn\.ffn)\.w1", "out"),
    (r"layers\.\d+\.(shared_experts|ffn\.ffn)\.w2", "in"),
    (r"layers\.\d+\.experts\.\d+\.w1", "out"),
    (r"layers\.\d+\.experts\.\d+\.w2", "in"),
    (r"output", "out"),
]
pat = cfg["hybrid_layer_pattern"]
lin_of = {}
for r in fitq_rows:
    key, part = r["name"].rsplit(".", 1)
    sp = None
    for rx, s in CLASS:
        if re.fullmatch(rx, key):
            sp = s
            break
    else:
        ok(False, f"b: {key} in no class")
        continue
    if sp is None:
        li = int(key.split(".")[1])
        sp = "rep" if pat[li] == "*" else ("in" if key.endswith(".wo") else "out")
    lin_of[key] = sp
    ok(r["lin"] == sp, f"b: {r['name']} lin {r['lin']} want {sp}")
    want = "rep" if sp == "rep" else (OUT_P if sp == "out" else IN_P)[part]
    got = r["tp"] if not r["tp"].startswith("rng") else ("d1" if r["tp"].startswith("rng1") else "d0")
    ok(got == want, f"b: {r['name']} tp {r['tp']} want {want}")
# natives / kept MTP / vision: the EXL3 pack's placement of the same names (--synth on the checkpoint's headers)
Q = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), "quant", "m5f", "ckpt-meta")
P0 = json.load(open(TT.CKPT_PARAMS))
srows, _ = TT.table_synth(os.path.join(Q, "m5f-headers.json"), P0,
                          {"experts": 3.0, "trunk": 5, "head": 6, "indexer_wq_b": 6, "mtp": "keep"}, draft_head=False)
S = {r["name"]: r for r in srows if r["lin"] == "-"}
ok(set(S) == {r["name"] for r in exact}, f"b: natives = the EXL3 table's ({len(S)} / {len(exact)})")
bad = [n for n in S if n in R and (R[n]["tp"], R[n]["load"], R[n]["dtype"], R[n]["shape"]) !=
       (S[n]["tp"], S[n]["load"], S[n]["dtype"], S[n]["shape"])]
ok(not bad, f"b: natives' tp / load / dtype / shape as the EXL3 table's ({bad[:3]})")
print(f"[b] {len(lin_of)} FITQ linears checked against the contract; {len(S)} natives as the EXL3 table places them")
# (the synth call above reset the module's state: the FITQ table again for c–e)
rows, G, note = TT.table_fitq(PACK, world=2)
R = {r["name"]: r for r in rows}

# ---- c  rank shapes
uneven = defaultdict(set)
for key, sp in lin_of.items():
    if sp == "rep":
        continue
    N, K = TT.FCODE[key][3], TT.FCODE[key][4]
    n = N if sp == "out" else K
    sh = [TT.local_shape(R[key + ".streams"], rk) for rk in (0, 1)]
    d = 1 if sp == "out" else 0
    loc = [16 * s[d] for s in sh]
    ok(sum(loc) == n and all(x % 128 == 0 and x > 0 for x in loc), f"c: {key} streams split {loc} of {n}")
    for part, unit in (("s_row", 1), ("out_signs", 32)) if sp == "out" else (("sign_in", 32),):
        if key + "." + part not in R:
            continue
        p = [TT.local_shape(R[key + "." + part], rk)[0] * unit for rk in (0, 1)]
        ok(p == loc, f"c: {key}.{part} split {p} ≠ streams {loc}")
    if loc[0] != loc[1]:
        m = re.fullmatch(r"layers\.(\d+)\.experts\.\d+\.w[12]", key)
        ok(m is not None, f"c: uneven split of {key}")
        if m:
            uneven[int(m.group(1))].add(tuple(loc))
    # a routed expert's hidden on rank r: w1's output range = w2's input range
    m = re.fullmatch(r"(layers\.\d+\.experts\.\d+)\.w1", key)
    if m:
        s2 = [16 * TT.local_shape(R[m.group(1) + ".w2.streams"], rk)[0] for rk in (0, 1)]
        ok(s2 == loc, f"c: {m.group(1)} w1 out {loc} ≠ w2 in {s2}")
want_uneven = {}
for li, N in cfg["moe_intermediate_size_per_layer"].items():
    nb = N // 128
    if nb % 2:
        want_uneven[int(li)] = {(nb // 2 * 128, N - nb // 2 * 128)}
ok(dict(uneven) == want_uneven, f"c: uneven layers {dict(uneven)} want {want_uneven}")
ok(sorted(want_uneven) == [14, 23, 28, 30], f"c: the four layers {sorted(want_uneven)}")
print(f"[c] rank shapes add up, 128-blocks, w1 out = w2 in; uneven: " +
      ", ".join(f"{li}: {sorted(v)[0][0]} / {sorted(v)[0][1]}" for li, v in sorted(uneven.items())))

# ---- d  shared signs
users = defaultdict(list)
for n, v in man.items():
    if v["kind"] == "packed":
        users[v["sign_in"]].append(TT.fitq_key(n))
by_name = {}
for f in sorted(set(idx.values())):
    hdr, base = TT.header(os.path.join(PACK, f))
    for k, v in hdr.items():
        if k != "__metadata__":
            by_name[k] = (f, base + v["data_offsets"][0])
nshare = 0
for sname, us in users.items():
    bits = man[sname]["parts"]["bits"]
    for k in us:
        r = R[k + ".sign_in"]
        ok((r["file"], r["offset"]) == by_name[bits], f"d: {k}.sign_in reads {bits}")
    nshare += len(us) - 1
    if len(us) > 1:
        cl = {re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", k)) for k in us}
        ok(cl <= {"layers.N.attention.wq", "layers.N.attention.wk", "layers.N.attention.wv", "layers.N.attention.wo_gate",
                  "layers.N.experts.N.w1"}, f"d: {sname} shared by {sorted(cl)}")
        ok(len({lin_of[k] for k in us}) == 1, f"d: {sname}'s users split alike")
print(f"[d] {len(users)} signs records, {nshare} more uses of shared ones, every use = the record's bytes")

# ---- e  bytes
tot = [0, 0]
whole = 0
for r in rows:
    lb = [TT.local_bytes(r, rk) for rk in (0, 1)]
    tot = [tot[i] + lb[i] for i in (0, 1)]
    if r["tp"] == "rep":
        ok(lb == [r["nbytes"]] * 2, f"e: {r['name']} rep bytes")
    elif r["tp"].startswith("own"):
        ok(sum(lb) == r["nbytes"], f"e: {r['name']} own bytes")
    else:
        ok(sum(lb) == r["nbytes"], f"e: {r['name']} split bytes {lb} of {r['nbytes']}")
lm = [sum(v[rk] for b, v in G.items() if b not in ("mtp", "mtp_expert", "vision")) for rk in (0, 1)]
print(f"[e] per rank {tot[0] / 2**30:.2f} / {tot[1] / 2**30:.2f} GiB stored; load_model's part (no MTP layer, no vision) "
      f"{lm[0] / 2**30:.2f} / {lm[1] / 2**30:.2f} GiB")

# ---- f  the drafter sidecar
plain = {r["name"]: r for r in rows}
DR = ["mtp_linear", "mtp_layers.0.attention.wq", "mtp_layers.0.attention.wk", "mtp_layers.0.attention.wv",
      "mtp_layers.0.attention.wo", "mtp_layers.0.attention.indexer.wq_b", "mtp_layers.0.routed_expert_down_proj",
      "mtp_layers.0.routed_expert_up_proj", "mtp_layers.0.shared_experts.w1", "mtp_layers.0.shared_experts.w2"]
WANT_TP = {"mtp_linear": "d1", "mtp_layers.0.shared_experts.w1": "d0", "mtp_layers.0.shared_experts.w2": "d1",
           "output_draft": "d0"}
with tempfile.TemporaryDirectory() as td:
    for f in os.listdir(PACK):
        os.symlink(os.path.join(PACK, f), os.path.join(td, f))
    hdr, off = {}, 0
    shp = {k: plain[k + ".weight"]["dims"] for k in DR}
    shp["output_draft"] = [cfg["vocab_size"], cfg["hidden_size"]]
    for k in sorted(shp):
        o, i_ = shp[k]
        for leaf, dt, d, isz in (("weight", "U8", [o, i_ // 2], 1), ("weight_scale", "F8_E4M3", [o, i_ // 16], 1),
                                 ("weight_scale_2", "F32", [], 4)):
            nb = isz * (d[0] * d[1] if d else 1)
            hdr[f"{k}.{leaf}"] = {"dtype": dt, "shape": d, "data_offsets": [off, off + nb]}
            off += nb
    hb = json.dumps(hdr).encode()
    hb += b" " * (-len(hb) % 8)
    with open(os.path.join(td, "model-drafter-nvfp4.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)) + hb)                         # (header only: the table reads no data)
    json.dump({"format": "nvfp4", "file": "model-drafter-nvfp4.safetensors", "bytes": 8 + len(hb) + off,
               "replaces": [k + ".weight" for k in DR], "adds": ["output_draft.weight"]},
              open(os.path.join(td, "drafter.json"), "w"))
    drows, _, dnote = TT.table_fitq(td, world=2)
print("[f]", dnote.split(" · ")[-1])
D_ = {r["name"]: r for r in drows}
nv = {f"{k}.{leaf}" for k in DR + ["output_draft"] for leaf in ("weight", "weight_scale", "weight_scale_2")}
bfa = {f"{k}.bf16" for k in DR}  # (P3271 mtp_mx8: each replaced BF16 record also as <key>.bf16)
ok(set(D_) == (set(plain) | nv | bfa), f"f: row names {sorted(set(D_) ^ (set(plain) | nv | bfa))[:4]}")
for k in DR:
    r, p_ = D_[k + ".bf16"], plain[k + ".weight"]
    ok((r["file"], r["offset"], r["nbytes"], r["dtype"], list(r["dims"]), r["tp"], r["lin"], r["load"], r["block"]) ==
       (p_["file"], p_["offset"], p_["nbytes"], "BF16", list(p_["dims"]), p_["tp"], "-", "bf16", "mtp_bf16"),
       f"f: {k}.bf16 {r['dtype']} {r['tp']} {r['load']} {r['block']} (the BF16 record's place and split)")
COLS_F = ("file", "offset", "nbytes", "dtype", "shape", "layer", "block", "part", "tp", "lin", "load")
same = [n for n in plain if n not in nv and tuple(plain[n][c] for c in COLS_F) != tuple(D_[n][c] for c in COLS_F)]
ok(not same, f"f: rows outside the drafter changed {same[:3]}")
nvb, bfb = [0, 0], [0, 0]
for k in DR + ["output_draft"]:
    for leaf, dt, ld in (("weight", "U8", "e2m1"), ("weight_scale", "F8_E4M3", "e4m3"), ("weight_scale_2", "F32", "f32")):
        r = D_[f"{k}.{leaf}"]
        tp = "rep" if leaf == "weight_scale_2" else WANT_TP.get(k, "rep")
        ok((r["dtype"], r["load"], r["tp"], r["lin"], r["file"]) == (dt, ld, tp, "-", "model-drafter-nvfp4.safetensors"),
           f"f: {r['name']} {r['dtype']} {r['load']} {r['tp']} {r['file']}")
        ok(r["block"] == ("draft_head" if k == "output_draft" else "mtp") and r["layer"] == ("-1" if k == "output_draft"
                                                                                              else "92"), f"f: {r['name']} block")
        for rk in (0, 1):
            nvb[rk] += TT.local_bytes(r, rk)
    o, i_ = shp[k]
    want = {"d1": [o, i_ // 4], "d0": [o // 2, i_ // 2], "rep": [o, i_ // 2]}[WANT_TP.get(k, "rep")]
    ok(TT.local_shape(D_[k + ".weight"], 0) == want == TT.local_shape(D_[k + ".weight"], 1), f"f: {k} rank shape")
    sw = TT.local_shape(D_[k + ".weight_scale"], 0)
    ok(sw == [want[0], want[1] // 8], f"f: {k}.weight_scale rank shape {sw}")
    if k != "output_draft":
        for rk in (0, 1):
            bfb[rk] += TT.local_bytes(plain[k + ".weight"], rk)
ok(TT.local_shape(D_["output_draft.weight"], 0) == [131072, 2816], "f: output_draft 131,072 rows a rank")
print(f"[f] drafter rows a rank {nvb[0] / 2**30:.3f} / {nvb[1] / 2**30:.3f} GiB (incl. output_draft) — the BF16 "
      f"records they replace {bfb[0] / 2**30:.3f} / {bfb[1] / 2**30:.3f} GiB; every other row as the plain table's")

print("ALL OK" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)

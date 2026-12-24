#!/usr/bin/env python3
"""drafter_nvfp4.py — the drafter's 4-bit sidecar for a FITQ 2.0 pack (Mia-AiLab NemoChonk-Flash FITQ2 3.5bpw, which
holds the MTP layer as the checkpoint stores it: BF16 linears + MXFP4 experts, and no draft head of its own).

The drafter only proposes — the target verifies — so its formats are ours (CLAUDE.md §1 drafter rule: 4 bits; boss
12-24: NVFP4). This writes, beside the pack (never into its files):
  · the MTP layer's BF16 linears — mtp_linear, DSA wq / wk / wv / wo, indexer wq_b, latent down / up, shared w1 / w2 —
    as NVFP4 (from the pack's own BF16 records)
  · the draft head copy `output_draft` as NVFP4 from the ORIGINAL checkpoint's BF16 head (`output.weight`, @418b84aa;
    the pack's head is FITQ fq6 — not re-quantized from it)
  · left as the pack holds them: the routed experts (MXFP4), indexer wk / weights_proj, router gate + biases, norms
Format = modelopt's stored NVFP4 (what common kernels/linear lin_upload reads: <key>.weight U8 codes [n, k/2] — element
2j the low nibble of byte j, e2m1 = sign · 8 | {0, .5, 1, 1.5, 2, 3, 4, 6} index —, <key>.weight_scale F8_E4M3 [n, k/16],
<key>.weight_scale_2 F32 [] = the global g; w = e2m1 · e4m3 · g). Run as W4A16 (bf16 activations, fp32 sums — the
common NVFP4 Lin: Mistral 5 Nano's verified drafter path P3320, measured 12-18), so no activation scale is stored.
Quantizer = lin_make_nvfp4's (common/engine/src/kernels/linear/linear.cu, RTN; OCP NVFP4): g = fl(amax / 2688) over the
tensor (amax 0 → 1); per row and 16 columns s = e4m3_satfinite_rne(fl(a16 / fl(6 · g))), code = e2m1_rne(fl(x / fl(s ·
g))) saturating at ±6 (ties to even: ≤ .25 → 0, < .75 → .5, ≤ 1.25 → 1, < 1.75 → 1.5, ≤ 2.5 → 2, < 3.5 → 3, ≤ 5 → 4,
else 6; sign from x < 0), a group whose s is 0 stored as codes 0 and scale byte 0x38 (1.0) — the same codes / scales
lin_make_nvfp4 makes for the same matrix and g. One g per tensor over the whole matrix (TP2 slices share it); wk and wv
share one (the engine fuses them along N in one Lin: lin_upload needs one global scale a Lin).

  python3 tools/drafter_nvfp4.py --pack <FITQ pack> --ckpt <original checkpoint> --out <dir>
        writes <dir>/model-drafter-nvfp4.safetensors + <dir>/drafter.json (the serving folder = the pack's files
        hard-linked + these two: tools/tensor_table.py reads drafter.json — module doc "drafter sidecar")
  python3 tools/drafter_nvfp4.py --selftest
        CPU: the vectorized quantizer against an independent scalar transliteration of lin_make_nvfp4 (Python floats
        rounded to fp32, e4m3 by nearest code with ties to the even code) on small matrices with edge cases — codes,
        scales, g bitwise — and the stored form's decode (= e2m1 · e4m3 · g)."""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

import torch

SIDE = "model-drafter-nvfp4.safetensors"
DJSON = "drafter.json"
P = "mtp_layers.0."
# the replaced pack records (exact BF16) → the engine's Lin of each (mtp.cc Mtp::upload keep path); GROUPS share one g
LINEARS = ["mtp_linear", P + "attention.wq", P + "attention.wk", P + "attention.wv", P + "attention.wo",
           P + "attention.indexer.wq_b", P + "routed_expert_down_proj", P + "routed_expert_up_proj",
           P + "shared_experts.w1", P + "shared_experts.w2"]
GROUPS = [[P + "attention.wk", P + "attention.wv"]]
HEAD_SRC, HEAD = "output", "output_draft"
FITQ_INDEX, CKPT_INDEX = "model.safetensors.index.json", "consolidated.safetensors.index.json"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ST_DT = {torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32", torch.bfloat16: "BF16"}


# ---- the quantizer (lin_make_nvfp4's) ------------------------------------------------------------------------------
def global_scale(amax):
    """g = fl(amax / fl(448 · 6)) (fp32), amax 0 → 1"""
    a = torch.tensor(amax, dtype=torch.float32)
    return torch.tensor(1.0) if a.item() == 0 else a / torch.tensor(2688.0, dtype=torch.float32)


def e2m1_index(q):
    """|q| → e2m1 magnitude index 0…7 (round to nearest, ties to even; saturating at 6) — lin_make_nvfp4's thresholds"""
    a = q.abs()
    m = torch.full(a.shape, 7, dtype=torch.uint8)
    for t, (lim, le) in reversed(list(enumerate(((0.25, True), (0.75, False), (1.25, True), (1.75, False),
                                                  (2.5, True), (3.5, False), (5.0, True))))):
        m = torch.where(a <= lim if le else a < lim, torch.tensor(t, dtype=torch.uint8), m)
    return m


def quantize(w, g):
    """bf16 [n, k] (k % 16 == 0), fp32 g → (codes U8 [n, k/2], scales F8_E4M3 [n, k/16])"""
    n, k = w.shape
    x = w.float().view(n, k // 16, 16)
    a = x.abs().amax(-1)
    sb = (a / (torch.tensor(6.0) * g)).clamp(max=448.0).to(torch.float8_e4m3fn)  # satfinite (≤ 448), RNE
    sf = sb.float()
    zero = sf == 0
    q = x / torch.where(zero, torch.ones_like(sf), sf * g).unsqueeze(-1)
    code = e2m1_index(q) | torch.where(q < 0, torch.tensor(8, dtype=torch.uint8), torch.tensor(0, dtype=torch.uint8))
    code = torch.where(zero.unsqueeze(-1), torch.zeros_like(code), code).view(n, k)
    sb = torch.where(zero, torch.tensor(1.0).to(torch.float8_e4m3fn).expand_as(sb), sb)  # 0x38: lin_make_nvfp4's
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), sb.contiguous()


def dequantize(codes, scales, g):
    """stored form → fp32 [n, k] = e2m1 · e4m3 (exact) · g (one rounding)"""
    n = codes.shape[0]
    v = torch.stack([codes & 15, codes >> 4], -1).view(n, -1).long()
    tab = torch.tensor(E2M1 + tuple(-x for x in E2M1), dtype=torch.float32)
    return tab[v] * scales.float().repeat_interleave(16, 1) * g


# ---- safetensors (read only by offset; write one file) -------------------------------------------------------------
def header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def read_bf16(folder, index, name, rows=None):
    """one BF16 tensor (or rows [r0, r1)) of a folder by its index, read-only → torch bf16"""
    f = json.load(open(os.path.join(folder, index)))["weight_map"][name]
    path = os.path.join(folder, f)
    h, base = header(path)
    m = h[name]
    if m["dtype"] != "BF16":
        raise SystemExit(f"{name}: {m['dtype']} in {f} (BF16 expected)")
    shape = m["shape"]
    r0, r1 = rows or (0, shape[0])
    row = 2 * (shape[1] if len(shape) > 1 else 1)
    a = m["data_offsets"][0] + base + r0 * row
    buf = bytearray((r1 - r0) * row)
    with open(path, "rb") as fh:
        fh.seek(a)
        if fh.readinto(buf) != len(buf):
            raise SystemExit(f"{name}: short read")
    return torch.frombuffer(buf, dtype=torch.bfloat16).view(r1 - r0, *shape[1:]), shape


def write_st(path, tensors, meta):
    """tensors: list of (name, torch tensor) in file order → (sha256, bytes)"""
    hdr, off = {"__metadata__": meta}, 0
    for k, t in tensors:
        nb = t.numel() * t.element_size()
        hdr[k] = {"dtype": ST_DT[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    h = hashlib.sha256()
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        for b in (struct.pack("<Q", len(hb)), hb):
            fh.write(b), h.update(b)
        for _, t in tensors:
            b = t.contiguous().view(torch.uint8).numpy().tobytes() if t.dim() else t.reshape(1).view(torch.uint8).numpy().tobytes()
            fh.write(b), h.update(b)
    os.replace(tmp, path)
    return h.hexdigest(), 8 + len(hb) + off


# ---- the sidecar ---------------------------------------------------------------------------------------------------
def make(pack, ckpt, out, threads=16):
    torch.set_num_threads(threads)
    t0 = time.time()
    man = json.load(open(os.path.join(pack, "fitq_manifest.json")))["tensors"]
    for k in LINEARS:
        r = man.get(k + ".weight") or {}
        if r.get("kind") != "exact" or r.get("dtype") != "BF16":
            raise SystemExit(f"{k}.weight: pack record {r.get('kind')} {r.get('dtype')} (exact BF16 expected)")
    if HEAD + ".weight" in man:
        raise SystemExit(f"the pack already holds {HEAD}")
    W = {k: read_bf16(pack, FITQ_INDEX, k + ".weight")[0] for k in LINEARS}
    gs = {}
    for k in LINEARS:
        grp = next((G for G in GROUPS if k in G), [k])
        gs[k] = global_scale(max(W[m].float().abs().max().item() for m in grp))
    out_t, info = [], {}
    for k in LINEARS:
        c, s = quantize(W[k], gs[k])
        err = (dequantize(c, s, gs[k]) - W[k].float()).norm() / W[k].float().norm()
        out_t += [(k + ".weight", c), (k + ".weight_scale", s), (k + ".weight_scale_2", gs[k].reshape(()))]
        info[k] = {"shape": list(W[k].shape), "g": gs[k].item(), "rel_err": round(err.item(), 5),
                   "from": f"pack {k}.weight (BF16)"}
        print(f"[d4] {k:44s} {str(list(W[k].shape)):16s} g {gs[k].item():.6e} rel err {err.item():.4f}", flush=True)
    # the head: the original checkpoint's BF16 output.weight, in row pieces (g over the whole first)
    _, hs = read_bf16(ckpt, CKPT_INDEX, HEAD_SRC + ".weight", rows=(0, 1))
    V, H = hs
    step = 16384
    amax = 0.0
    for r0 in range(0, V, step):
        amax = max(amax, read_bf16(ckpt, CKPT_INDEX, HEAD_SRC + ".weight", (r0, min(V, r0 + step)))[0].float().abs().max().item())
    g = global_scale(amax)
    cs, ss, e2, w2 = [], [], 0.0, 0.0
    for r0 in range(0, V, step):
        w = read_bf16(ckpt, CKPT_INDEX, HEAD_SRC + ".weight", (r0, min(V, r0 + step)))[0]
        c, s = quantize(w, g)
        e2 += (dequantize(c, s, g) - w.float()).pow(2).sum().item()
        w2 += w.float().pow(2).sum().item()
        cs.append(c), ss.append(s)
    out_t += [(HEAD + ".weight", torch.cat(cs)), (HEAD + ".weight_scale", torch.cat(ss)),
              (HEAD + ".weight_scale_2", g.reshape(()))]
    info[HEAD] = {"shape": [V, H], "g": g.item(), "rel_err": round((e2 / w2) ** 0.5, 5),
                  "from": f"checkpoint {HEAD_SRC}.weight (BF16)"}
    print(f"[d4] {HEAD:44s} {str([V, H]):16s} g {g.item():.6e} rel err {(e2 / w2) ** 0.5:.4f}", flush=True)
    os.makedirs(out, exist_ok=True)
    sha, nb = write_st(os.path.join(out, SIDE), out_t, {"format": "nvfp4", "producer": "drafter_nvfp4.py"})

    def fsha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest()
    ck_cfg = os.path.join(ckpt, "params.json")
    dj = {"format": "nvfp4", "act": "bf16 (W4A16: common kernels/linear NVFP4 Lin)",
          "form": "modelopt stored NVFP4: <key>.weight U8 [n, k/2] (element 2j the low nibble), <key>.weight_scale "
                  "F8_E4M3 [n, k/16], <key>.weight_scale_2 F32 [] (w = e2m1 · e4m3 · g)",
          "quantizer": "lin_make_nvfp4's RTN (g = amax / 2688 over the tensor; wk and wv one g)",
          "file": SIDE, "bytes": nb, "sha256": sha,
          "replaces": [k + ".weight" for k in LINEARS], "adds": [HEAD + ".weight"],
          "keys": [k for k, _ in out_t], "tensors": info,
          "pack_manifest_sha256": fsha(os.path.join(pack, "fitq_manifest.json")),
          "checkpoint_params_sha256": fsha(ck_cfg) if os.path.exists(ck_cfg) else None,
          "checkpoint_head_file": json.load(open(os.path.join(ckpt, CKPT_INDEX)))["weight_map"][HEAD_SRC + ".weight"],
          "seconds": round(time.time() - t0)}
    json.dump(dj, open(os.path.join(out, DJSON), "w"), indent=1)
    print(f"[d4] {SIDE}: {nb / 2**30:.3f} GiB sha256 {sha[:16]}… · {DJSON} · {time.time() - t0:.0f} s", flush=True)
    return dj


# ---- the self-test --------------------------------------------------------------------------------------------------
def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


_E4M3 = [(c, (2.0 ** ((c >> 3) - 7)) * (1 + (c & 7) / 8) if c >> 3 else (c & 7) * 2.0 ** -9) for c in range(127)]


def _e4m3_ref(v):
    """satfinite e4m3 code of v ≥ 0: nearest value, a tie to the even code (independent of torch's cast)"""
    if v >= 448.0:
        return 126
    best = min(_E4M3, key=lambda cv: (abs(cv[1] - v), cv[0] & 1))
    return best[0]


def _e2m1_ref(v):
    x = abs(v)
    m = 0 if x <= 0.25 else 1 if x < 0.75 else 2 if x <= 1.25 else 3 if x < 1.75 else 4 if x <= 2.5 else \
        5 if x < 3.5 else 6 if x <= 5.0 else 7
    return (8 if v < 0 else 0) | m


def _ref_quant(rows):
    """lin_make_nvfp4 transliterated: rows = list of lists of fp32-exact floats (bf16 values)"""
    amax = max(abs(x) for r in rows for x in r)
    g = _f32(amax / 2688.0) if amax > 0 else 1.0
    six_g = _f32(6.0 * g)
    codes, scales = [], []
    for r in rows:
        cr, sr = [], []
        for j in range(0, len(r), 16):
            a = max(abs(x) for x in r[j:j + 16])
            sb = _e4m3_ref(_f32(a / six_g))
            sf = _E4M3[sb][1]
            if sf == 0:
                sr.append(0x38), cr.extend([0] * 16)
                continue
            sg = _f32(sf * g)
            sr.append(sb), cr.extend(_e2m1_ref(_f32(x / sg)) for x in r[j:j + 16])
        codes.append(cr), scales.append(sr)
    return codes, scales, g


def selftest():
    gen = torch.Generator().manual_seed(7)
    cases = []
    w = (torch.randn(24, 64, generator=gen) * torch.exp(torch.randn(24, 1, generator=gen))).bfloat16()
    w[3] = 0                                       # a zero row
    w[5, 16:32] = 0                                # a zero group
    w[7, 0:16] = torch.tensor([6.0, 5.0, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -6, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25])
    w[8, 0:16] = 1e-30                             # a group far below the others (scale underflow → zeros)
    w[9, 0:16] = -0.0
    cases.append(w)
    cases.append((torch.rand(8, 32, generator=gen) * 448 * 6).bfloat16())     # amax near the top
    cases.append(torch.zeros(4, 16).bfloat16())                                # all zeros (g = 1)
    t = torch.linspace(-7, 7, 16 * 12).view(12, 16)                            # e2m1 ties under s · g = 1 exactly
    cases.append(t.bfloat16())
    bad = 0
    for i, w in enumerate(cases):
        amax = w.float().abs().max().item()
        g = global_scale(amax)
        c, s = quantize(w, g)
        rc, rs, rg = _ref_quant(w.float().tolist())
        n, k = w.shape
        codes = torch.stack([c & 15, c >> 4], -1).view(n, k).tolist()
        ok = (g.item() == rg and codes == rc and s.view(torch.uint8).tolist() == rs)
        d = dequantize(c, s, g)
        dref = torch.tensor([[(E2M1[x & 7] * (-1 if x & 8 else 1)) * _E4M3[rs[r][j // 16]][1] for j, x in enumerate(row)]
                             for r, row in enumerate(rc)], dtype=torch.float64)
        ok &= bool(torch.equal(d, (dref.float() * torch.tensor(rg, dtype=torch.float32))))
        print(f"[selftest] case {i}: {n}×{k} g {g.item():.6e} — codes / scales / g / decode "
              f"{'bitwise' if ok else 'DIFFER'}")
        bad += not ok
    print("[selftest] ALL OK" if not bad else f"[selftest] {bad} FAILED")
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.pack and a.ckpt and a.out):
        ap.error("--pack, --ckpt and --out (or --selftest)")
    make(a.pack, a.ckpt, a.out, a.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())

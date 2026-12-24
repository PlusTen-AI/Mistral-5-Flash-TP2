#!/usr/bin/env python3
"""m5f_ref.py — reference forward of Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview @418b84aa) on our EXL3 pack: the
answer key of the correctness gate (engine/tests/gate.py; the dump form and the run of Nano's tools/ref/m5n_ref.py).

Numerics = m5f_fwd.py (a vendored copy of quant/m5f/model/m5f.py: the Flash forward written from Mistral's vLLM fork
@16916ca8, the one the conversion's quantized stream and the sim run) with every EXL3 matrix of the pack decoded and
installed as quant/m5f/convert/test_cpu.py assembly() does — so the reference IS the conversion's own pack stream:
  · trunk linears (GDP wq / wk / wv / wo_gate → "qkvz", wo; DSA wq / wk / wv → "qkv", wo; indexer wq_b; latent down /
    up; shared and dense w1 / w2; the MTP layer's, mtp_linear): Lin(cat of the decoded fp16 weights [out, in]) — a bf16
    activation's value times the fp16 weight, fp32 sums, → bf16 (m5f_fwd Model.lin)
  · routed experts (the 36 MoE layers and the MTP layer): set_expert_source(decoded (w1, w2), "a16") — fp16
    activations, fp16 weights, fp32 sums (m5f_fwd Model.expert, the EXL3 runtime's form)
  · head: the decoded 6-bit `output` (fp32 logits of the bf16 hidden and the fp16 weight); the drafter's logits: its own
    4-bit copy `output_draft` (when the pack holds it; else the head)
  · natives (router gate + biases, norms, wide-residual scalars, GDP w_decay / w_beta / conv / decay / o_norm, indexer
    wk / weights_proj / norms, embedding) as stored, used as m5f_fwd uses them
The pack is read by its consolidated.safetensors.index.json (the uncensored pack's sidecar keys from their shard).
A FITQ 2.0 pack (the served one since 12-24: Mia FITQ2 3.5bpw — fitq_manifest.json in the folder; model.safetensors.
index.json, the checkpoint's params.json from tools/ckpt_params.json) is decoded by tools/ref/fitq2.py (= quant/m5f/kl/
fitq2.py byte for byte; FITQ NOTICE) as quant/m5f/kl/evalkl_m5f.py Pack(form="fitq2") installs it — our KL's form:
  --act a16 (default; the engine's default route, Mia's "reference A16"): trunk linears and the head with their fp32
    original-basis weights (bf16 activations × fp32 weights, fp32 sums), routed experts fp16 weights in the a16 path
  --act a8 (server.fitq_act "a8"): every FITQ linear in the engine's A8 arithmetic (FitqQ: fitq_dense.h's — int8 activations
    per (row, 128-block) of the fp16 rotated input, exact integer sums, b12x's FP32 order up to fused roundings)
  the MTP layer as stored (BF16 linears, MXFP4 experts in the official W4A8), no output_draft (the head drafts); a pruned
  layer's experts split at 128-blocks on TP2 (rank 0 ⌊blocks / 2⌋: tools/tensor_table.py block_bounds).
  With the drafter sidecar (drafter.json in the folder: tools/drafter_nvfp4.py) the MTP linears it replaces are its NVFP4
  weights (fp32 e2m1 · e4m3 · g, bf16 activations, fp32 sums — the engine's W4A16 Lin) and the drafter's logits come from
  its NVFP4 output_draft (bf16 e2m1 · e4m3 — exact — fp32 sums, × g: the engine's order of the scale).
With the ablit sidecar (ablit.json in the folder: tools/ablit_sidecar.py) the 80 linears it names get the engine's
rank-1 correction after their output (− c·q·(z·x) on each TP2 partial's input half, then the bf16 all-reduce).
Decoder (--decoder): exl3 = exllamav3's LinearEXL3.get_weight_tensor (fp16 (in, out); DeepSeek-V4.1's dsv41_kl.py
Exl3Source — in the node image, imported when used), torch = exl3_ref.py (bit-exact W' + fp32 Hadamards: the same
weight up to the Hadamards' fp32 sum order, no exllamav3 needed), or a function (decoder(parts, k, n) → (in, out)): the
CPU test passes quant/m5f/convert/cvlib.py FakeQuant.recon.
--tp 2 (default) rounds where the engine's TP2 placement (tools/tensor_table.py) does — Nano's rule (m5n_ref.py): the
row-parallel partials (GDP wo by heads, shared / dense w2 by the hidden halves, the routed experts' w2 halves = the
latent sum, mtp_linear's [e ‖ h] halves) each rounded to bf16, then the bf16 all-reduce bf16(p0 + p1); --tp 1 = one
computation (m5f_fwd as it is: the conversion's stream, bit for bit — tools/test_pack_cpu.py (c)).
What the engine computes otherwise (not emulated; docs/model.md): its EXL3 kernels work in the rotated basis —
xh = fp16(H128(x·suh)/√128), xh @ W' in fp32, the output Hadamard × svh (exl3_ref.linear) — where this reference
multiplies by the decoded fp16 weight; the activation's fp16 rounding (exact for bf16 values in fp16's normal range).

One prompt at a time, from position 0: pass 0 = the whole prompt (one call), then --decode greedy steps of one row with
the caches (m5f_fwd State: GDP state + conv history, DSA KV / index keys); after every pass the drafter's step 0 over
its rows, then its round of --drafts from the pass's last row (its own rows rolled back after).

  python3 tools/ref/m5f_ref.py --pack /pack --prompts <prompts.json> --out <dir> [--names short] [--decode 16]
        [--drafts 3] [--tp 2] [--decoder exl3|torch] [--blocks 52] [--threads 8]
  python3 tools/ref/m5f_ref.py --compare <dirA> <dirB>      (determinism: every tensor's sha256 in the two runs)

Writes per prompt (P = sel_positions(T)) — Nano's names (the engine keeps them):
  <name>.safetensors        ids [T] · pos_sel [P] · embed [P,H] · hidden [P,H] · logits_sel [P,V] fp32 · per block b
                            (0 … 51; meta.json "blocks"): b<b>.mix.in / .mix.out / .ffn.in / .ffn.out [P,H] · .res
                            [P,3,H] · MoE .moe.c / .moe.routed / .moe.shared [P,H] · .moe.z / .moe.lat [P,1536] · .moe.ids
                            [T,10] int16 · .moe.w [P,10] · .moe.logits [P,512] · GDP .gdp.o / .gdp.y · DSA .dsa.o [P,8192],
                            .idx.nsel [P]
  <name>.gen.safetensors    gen_ids [N+1] · gen_pos [N] · gen_logits [N,V] · gen_hidden [N,H] · the decode passes' taps
  <name>.draft.safetensors  rows [R] · bonus [R] · drafts [R,D] · logits [R,D,V] fp32 (the draft head's) · accepted [R] ·
                            step<k>.<tap> of the first round (u, att, r, moe.*, ffn.in, ffn, g)
  meta.json · hashes.json"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # (deterministic cuBLAS; before CUDA starts)
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m5f_fwd as FWD  # noqa: E402

BF, F16, F32 = torch.bfloat16, torch.float16, torch.float32
PARTS = ("trellis", "suh", "svh", "mul1")
MUL1 = -2082680531          # int32 of the mul1 codebook's 0x83DCD12D (the engine's loader refuses another)
FITQ_MANIFEST, FITQ_INDEX = "fitq_manifest.json", "model.safetensors.index.json"
CKPT_PARAMS = os.path.join(os.path.dirname(HERE), "ckpt_params.json")   # the checkpoint's params.json (tools/)


# ---------------------------------------------------------------------------------------------------------- FITQ 2.0
def fitq_key(name):
    """a FITQ packed record's name → our key (tools/tensor_table.py fitq_key)"""
    if name.endswith(".weight"):
        return name[:-len(".weight")]
    m = re.fullmatch(r"((?:layers|mtp_layers)\.\d+\.experts\.\d+)\.(gate_up|down)", name)
    if not m:
        raise ValueError(f"FITQ packed record {name}: no key of ours")
    return m.group(1) + (".w1" if m.group(2) == "gate_up" else ".w2")


def had128(x, b=128):
    """the normalized b-point (128: the pack's) Hadamard along the last axis of fp32 x [t, n] (n b-blocks): H_b x ·
    fl(1/√b), fp32 (a ±1 matmul — the kernels' butterflies sum in another order: a reference, not their bits)"""
    key = (b, x.device)
    if key not in _H:
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.shape[0] < b:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[key] = (h.to(F32).to(x.device), float(torch.tensor(b ** -0.5, dtype=F32)))
    H, isq = _H[key]
    t, n = x.shape
    return ((x.reshape(t, n // b, b) @ H) * isq).reshape(t, n)


_H = {}


class FitqQ:
    """one FITQ 2.0 linear for the A8 reference (fitq_dense.h's A8 arithmetic, the engine's — server.fitq_act "a8"): the
    decoded codes as int8 (q, or q − 128 for fq5 / fq6), c8 the centre in that form, f = fl(s_row · unit), the signs
    as fp32 ±1 — original rows n (outputs) × columns k (inputs)"""

    def __init__(self, F2, rec, q, s_row, s_in, s_out):
        code = rec["code"]
        self.wide = code in ("fq5", "fq6")
        self.q8 = (q.to(torch.int16) - (128 if self.wide else 0)).to(torch.int8)
        centre = F2.CODES[code][6]
        self.c8 = centre - 128.0 if self.wide else centre
        self.f = s_row.float() * torch.tensor(rec["unit"], dtype=F32, device=s_row.device)
        self.sin = torch.where(s_in, -1.0, 1.0).to(F32)
        self.sout = None if s_out is None else torch.where(s_out, -1.0, 1.0).to(F32)
        self.N, self.K = self.q8.shape
        self.bi, self.bo = rec["rot_in"], rec["rot_out"]   # 128 / 128 (head 1): the A8 block = rot_in (the pack's 128)

    def rows(self, n0, n1):
        """the output rows n0 … n1 as their own linear (the head's vocabulary pieces: rot_out 1 only)"""
        assert self.sout is None
        o = object.__new__(FitqQ)
        o.wide, o.c8, o.sin, o.sout, o.bi, o.bo = self.wide, self.c8, self.sin, None, self.bi, self.bo
        o.q8, o.f = self.q8[n0:n1], self.f[n0:n1]
        o.N, o.K = o.q8.shape
        return o

    def __call__(self, x, k0=0, k1=None):
        """x [t, k1 − k0] (bf16 / fp32: the activation) → fp32 [t, N] — the partial over input columns k0 … k1 (a rank's
        slice, 128-blocks), its output rotation included. A8: xh = fp16(H128(x · σ_in) · 2^-3.5); per (row, block)
        amax = max(max |xh|, 1e-8), a = rne(fl(xh · fl(127 / amax))), s = fl(amax / 127); acc_b = Σ a · q8 exact;
        T_s = Σ_b fl(acc_b) · s_b ascending in each K1024 split from +0, v = ((+0 + T_0) + T_1) + …; S = Σ_b s_b ·
        Σa_b as 32 chains (blocks j, j + 32, …) then the xor butterfly 1, 2, 4, 8, 16; v −= c8 · S; z = v · f; rot_out
        128: y = H128(z) · 2^-3.5 · σ_out (the kernels fuse the multiply-adds: these are separate roundings)"""
        k1 = self.K if k1 is None else k1
        B = self.bi
        xh = had128(x.float() * self.sin[k0:k1], B).to(F16).float()
        t, K = xh.shape
        nb = K // B
        xb = xh.reshape(t, nb, B)
        amax = xb.abs().amax(-1).clamp_min(1e-8)
        a = torch.round(xb * (127.0 / amax)[..., None])
        sc = amax / 127.0
        sa = a.sum(-1)
        ch = torch.zeros(t, 32, dtype=F32, device=x.device)
        for b in range(nb):
            ch[:, b % 32] = ch[:, b % 32] + sc[:, b] * sa[:, b]
        lane = torch.arange(32, device=x.device)
        for i in range(5):
            ch = ch + ch[:, lane ^ (1 << i)]
        S = ch[:, 0]
        q = self.q8[:, k0:k1]
        v = torch.zeros(t, self.N, dtype=F32, device=x.device)
        for s0 in range(0, nb, 8):
            T = torch.zeros_like(v)
            for b in range(s0, min(nb, s0 + 8)):
                acc = a[:, b] @ q[:, B * b:B * (b + 1)].float().t()     # exact: |Σ| < 2^24
                T = T + acc * sc[:, b, None]
            v = v + T
        if self.c8:
            v = v - self.c8 * S[:, None]
        z = v * self.f
        if self.sout is not None:
            z = had128(z, self.bo) * self.sout
        return z


class FitqPack:
    """the FITQ 2.0 pack's packed records by our key, read with tools/ref/fitq2.py (quant/m5f/kl/fitq2.py byte for byte:
    the decode verified against the pack's fitq_stats wmse to 7–8 digits). weight(key) = the A16 reference's fp32
    original-basis matrix [N, K]; codes(key) = FitqQ (A8)"""

    def __init__(self, ck, path):
        import fitq2 as F2
        self.F2, self.ck = F2, ck
        man = json.load(open(os.path.join(path, FITQ_MANIFEST)))
        assert (man["format"], man["version"], man["tile_order"]) == ("FITQ", 2, "input_major"), \
            (man["format"], man["version"], man["tile_order"])
        si = man["meta"]["signature_inputs"]
        F2.code_check([man["meta"]["code"], si["head_code"], *si["role_codes"].values()])
        self.T = man["tensors"]
        self.rec = {fitq_key(n): r for n, r in self.T.items() if r["kind"] == "packed"}

    def parts(self, key):
        rec = self.rec[key]
        g = self.ck.raw
        ir = self.T[rec["sign_in"]]
        return (rec, g(rec["parts"]["streams"]), g(rec["parts"]["s_row"]),
                g(rec["parts"]["out_signs"]) if rec["rot_out"] > 1 else None, g(ir["parts"]["bits"]), ir)

    def weight(self, key, dev):
        return self.F2.decode(*self.parts(key), dev)

    def codes(self, key, dev):
        F2 = self.F2
        rec, st, sr, ob, ib, ir = self.parts(key)
        N, K = rec["shape"]
        W = F2.CODES[rec["code"]][7]
        assert tuple(st.shape) == (K // 16, N // 16, W) and rec["rot_in"] > 1
        q = torch.empty(N, K, dtype=torch.uint8, device=dev)
        for r0 in range(0, N, 4096):
            r1 = min(N, r0 + 4096)
            w = F2._u32(st[:, r0 // 16:r1 // 16].to(dev)).reshape(-1, W)
            q[r0:r1] = F2.decode_q(w, rec["code"]).reshape(K // 16, (r1 - r0) // 16, 16, 16).permute(1, 2, 0, 3) \
                .reshape(r1 - r0, K)
        return FitqQ(F2, rec, q, sr.to(dev), F2.signs(ib.to(dev), K), F2.signs(ob.to(dev), N) if ob is not None else None)


class FitqLin(FWD.Lin):
    """(--act a8) a trunk linear of FITQ members (the rows of a merged linear: GDP q | k | v | z, DSA q | k | v)"""

    def __init__(self, members):
        super().__init__(None)
        self.fq = members

    def wT(self):
        raise TypeError("an A8 FITQ linear has no dense weight")


# ---------------------------------------------------------------------------------------------------------- decoders
class Exl3Decoder:
    """exllamav3's LinearEXL3.get_weight_tensor (reconstruct, Hadamard 128 both sides with suh / svh; (in, out) fp16) —
    DeepSeek-V4.1 dsv41_kl.py Exl3Source.decode"""

    def __init__(self):
        from exllamav3.modules.quant.exl3 import LinearEXL3
        import exllamav3
        self.LinearEXL3 = LinearEXL3
        self.version = getattr(exllamav3, "__version__", "?")

    def __call__(self, ot, k, n):
        assert torch.backends.cuda.matmul.allow_tf32 is False      # get_weight_tensor's Hadamards are fp32 matmuls
        lin = self.LinearEXL3(None, k, n, suh=ot["suh"], svh=ot["svh"], trellis=ot["trellis"], mul1=ot["mul1"],
                              mcg=None, out_dtype=torch.half)
        w = lin.get_weight_tensor()
        assert w.dtype == F16 and tuple(w.shape) == (k, n), (w.dtype, tuple(w.shape), k, n)
        return w


class TorchDecoder:
    """exl3_ref.py: W' bit-exact, then the original basis W = suh · H W' H · svh in fp32 → fp16 (in, out)"""

    def __init__(self):
        import exl3_ref
        self.X, self.lut = exl3_ref, {}
        self.version = "exl3_ref"

    def __call__(self, ot, k, n):
        dev = ot["trellis"].device
        if dev not in self.lut:
            self.lut[dev] = self.X.mul1_lut(dev)
        wp = self.X.wprime(ot["trellis"], self.lut[dev])
        return self.X.weight({"wp": wp, "suh": ot["suh"], "svh": ot["svh"]}).to(F16)


# ---------------------------------------------------------------------------------------------------------- the pack
class PackCkpt(FWD.Ckpt):
    """m5f_fwd's reader over the pack (consolidated.safetensors.index.json: the weight_map followed — a sidecar's keys
    from their shard; a FITQ pack: model.safetensors.index.json), with the trellis / FITQ dtypes (U32 as int32 bits:
    fitq2.py masks)"""
    DT = dict(FWD.Ckpt.DT, I16=torch.int16, U32=torch.int32)


def row_parallel(name, pattern):
    """a linear the TP2 placement splits by input (tools/tensor_table.py lin 'in'; the routed experts' w2 in experts())"""
    m = re.fullmatch(r"layers\.(\d+)\.attention\.wo", name)
    if m:
        return pattern[int(m.group(1))] == "M"                     # GDP wo by heads; DSA wo replicated
    return bool(re.fullmatch(r"(layers|mtp_layers)\.\d+\.(shared_experts|ffn\.ffn)\.w2|mtp_linear", name))


class PackModel(FWD.Model):
    """m5f_fwd's Model on the pack: EXL3 linears decoded at load (assembly()'s install), experts through a source, the
    6-bit head and the drafter's head decoded; --tp 2 rounding of the row-parallel partials"""

    def __init__(self, ck, decoder, dev="cuda", tp=2, fitq=None, act="a16", keep_layers=False, **kw):
        self.dec, self.tp, self.fitq, self.act, self.keep_layers = decoder, tp, fitq, act, keep_layers
        super().__init__(ck, dev=dev, **kw)
        self.enc = set(fitq.rec) if fitq else {k[:-len(".trellis")] for k in ck.map if k.endswith(".trellis")}
        self.nv, self.nv_g = {}, {}                                # (the drafter sidecar: key → (codes, scales, g))
        dj = os.path.join(ck.dirs[0], "drafter.json")
        if fitq and os.path.exists(dj):
            from safetensors.torch import load_file
            d = json.load(open(dj))
            S = load_file(os.path.join(ck.dirs[0], d["file"]))
            for k in d["replaces"] + d["adds"]:
                k = k[:-len(".weight")]
                self.nv[k] = (S[k + ".weight"], S[k + ".weight_scale"], S[k + ".weight_scale_2"].float())
        # the ablit sidecar (ablit.json in the folder: Blackfrost's DWM edits as rank-1 corrections, the engine's
        # model/load.h R1): key → (q, z, c) fp32 on the device; its linear's output gets − c·q·(z·x) after the
        # projection, each TP2 partial its own input half's (lin / _a8: the engine's order — the bf16 output, then the
        # correction in fp32, rounded to bf16, then the all-reduce)
        self.r1 = {}
        rj = os.path.join(ck.dirs[0], "ablit.json")
        if os.path.exists(rj):
            from safetensors.torch import load_file
            d = json.load(open(rj))
            S = load_file(os.path.join(ck.dirs[0], d["file"]))
            for k in d["keys"]:
                self.r1[k] = (S[k + ".r1_q"].to(self.dev, F32), S[k + ".r1_z"].to(self.dev, F32),
                              float(S[k + ".r1_c"].reshape(-1)[0]))
        if tp not in (1, 2):
            raise ValueError(f"tp {tp}")
        if act not in ("a16", "a8") or (act == "a8" and (not fitq or tp != 2)):
            raise ValueError(f"act {act}: a8 is the FITQ pack's route (TP2 rounding)")
        assert torch.backends.cuda.matmul.allow_tf32 is False      # (A8's exact integer sums in fp32 matmuls)

    def forward(self, *x, **k):
        """keep_layers: every block's decoded weights kept between passes (a FITQ pack's fp64 rotation makes the decode
        the reference's cost: decoded once, not every decode step; the routed experts stay decoded on use)"""
        if self.keep_layers:
            k["keep"] = True
        return super().forward(*x, **k)

    # ---- the install ------------------------------------------------------------------------------------------------
    def decode(self, key):
        """an EXL3 linear → fp16 [out, in] (a transposed view of the decoder's (in, out), as assembly()'s dec); a FITQ
        linear → fp32 [out, in] in the original basis (the A16 reference: quant/m5f/kl evalkl's install)"""
        if self.fitq:
            return self.fitq.weight(key, self.dev)
        ot = {p: self.ck.get(f"{key}.{p}", self.dev) for p in PARTS}
        assert int(ot["mul1"].reshape(-1)[0]) == MUL1, f"{key}: not the mul1 codebook"
        k, n = ot["suh"].numel(), ot["svh"].numel()
        assert tuple(ot["trellis"].shape[:2]) == (k // 16, n // 16), (key, tuple(ot["trellis"].shape), k, n)
        return self.dec(ot, k, n).to(self.dev).t()

    def _lin(self, names):
        L_ = self._lin0(names)
        if names[0] in self.r1:
            assert len(names) == 1, names
            L_.r1 = self.r1[names[0]]
        return L_

    def _lin0(self, names):
        nv = [n in self.nv for n in names]
        if any(nv):                                                # (the drafter sidecar's NVFP4: a kept MTP layer)
            assert all(nv), f"{names}: NVFP4 and other parts in one linear"
            L_ = FWD.Lin(torch.cat([self.nv_weight(n) for n in names]))
            L_.rp = self.tp > 1 and row_parallel(names[0], self.cfg.pattern)
            return L_
        e = [n in self.enc for n in names]
        if not any(e):
            L_ = super()._lin(names)                               # natives: w_decay | w_beta, indexer wk | weights_proj;
            L_.rp = self.tp > 1 and row_parallel(names[0], self.cfg.pattern)   # a kept MTP layer's mtp_linear, shared w2
            return L_
        assert all(e), f"{names}: EXL3 and stored parts in one linear"
        if self.act == "a8":
            L_ = FitqLin([self.fitq.codes(n, self.dev) for n in names])
        else:
            L_ = FWD.Lin(torch.cat([self.decode(n) for n in names]))
        L_.rp = self.tp > 1 and row_parallel(names[0], self.cfg.pattern)
        assert all(row_parallel(n, self.cfg.pattern) == row_parallel(names[0], self.cfg.pattern) for n in names)
        return L_

    def nv_weight(self, key, scaled=True):
        """a drafter-sidecar NVFP4 tensor → fp32 [out, in] on the device: e2m1 · e4m3 (exact), × g when scaled (one
        rounding; unscaled: exact in bf16 too — the head's g goes on its fp32 sums, logits())"""
        c, sc, g = (t.to(self.dev) for t in self.nv[key])
        n = c.shape[0]
        v = torch.stack([c & 15, c >> 4], -1).view(n, -1).long()
        w = torch.tensor(FWD.E2M1, dtype=F32, device=self.dev)[v] * sc.float().repeat_interleave(16, 1)
        return w * g if scaled else w

    def _install_experts(self, L):
        if L.blk.ffn != "moe":
            return L
        xp = L.W["experts"]
        if xp + "0.w1" not in self.enc:
            if xp.startswith("mtp_layers."):
                return L                                           # a kept MTP layer: the stored MXFP4 (W4A8, official)
            raise SystemExit(f"{xp}: routed experts not encoded in this pack")
        if self.act == "a8":
            L.set_expert_source(lambda e, xp=xp: (self.fitq.codes(f"{xp}{e}.w1", self.dev),
                                                  self.fitq.codes(f"{xp}{e}.w2", self.dev)), "f32")
            L.fitq_a8 = True
        else:       # fp16 weights, fp16 activations, fp32 sums (FITQ: the fp32 decode cast — Mia's dequantized A16)
            L.set_expert_source(lambda e, xp=xp: (self.decode(f"{xp}{e}.w1").to(F16), self.decode(f"{xp}{e}.w2").to(F16)),
                                "a16")
        return L

    def layer(self, b):
        new = b not in self._layers
        L = super().layer(b)
        return self._install_experts(L) if new else L

    def mtp_layer(self):
        new = "mtp" not in self._layers
        L = super().mtp_layer()
        return self._install_experts(L) if new else L

    def top(self):
        if self._top is None:
            g, c = self.ck.get, self.cfg
            head = self.fitq.codes("output", self.dev) if self.act == "a8" else self.decode("output")
            t = {"embed": g("tok_embeddings.weight", self.dev), "head": head,
                 "norm": g("norm.weight", self.dev),
                 "readout": FWD.Conn(self.ck, "", self.dev, c.MAX_FORGET, write=False,
                                     read_name="wide_residual_readout.read_logit")}
            t["head_draft"] = self.decode("output_draft") if "output_draft" in self.enc else t["head"]
            if "output_draft" in self.nv:                          # (the sidecar's NVFP4 head: bf16 e2m1 · e4m3, g later)
                t["head_draft"] = self.nv_weight("output_draft", scaled=False).to(BF)
                self.nv_g["head_draft"] = self.nv["output_draft"][2].to(self.dev)
            hs = (head.N, head.K) if isinstance(head, FitqQ) else tuple(head.shape)
            assert hs == (c.V, c.H) == tuple(t["embed"].shape)
            self._top = t
        return self._top

    def logits(self, h, piece=32768, head="head"):
        """fp32 logits of the bf16 hidden and the decoded head (head_draft: the drafter's), in vocabulary pieces"""
        W = self.top()[head]
        if isinstance(W, FitqQ):                                   # (--act a8: the head's A8, fp32 logits, rot_out 1)
            out = torch.empty(h.shape[0], W.N, device=h.device)
            for v0 in range(0, W.N, piece):
                Wp = W.rows(v0, min(W.N, v0 + piece))
                out[:, v0:v0 + piece] = self.tokmap(lambda xc: Wp(xc), h)
            return out
        V = W.shape[0]
        out = torch.empty(h.shape[0], V, device=h.device)
        for v0 in range(0, V, piece):
            wT = W[v0:v0 + piece].float().t()
            out[:, v0:v0 + piece] = self.tokmap(lambda xc: xc.float() @ wT, h)
        if head in self.nv_g:                                      # (an NVFP4 head: the global scale on the fp32 sums)
            out = out * self.nv_g[head]
        return out

    # ---- TP2 rounding -----------------------------------------------------------------------------------------------
    @staticmethod
    def _r1(y, x, r1, k0=0, k1=None):
        """(the ablit sidecar) bf16 y [t, n] − c·q·(z[k0:k1]·x) → bf16: the bf16 input x's fp32 dot with z, then the
        correction on y's fp32 value, one bf16 rounding (the engine's glue r1_apply)"""
        if r1 is None:
            return y
        q, z, c = r1
        s = x.float() @ z[k0:k1]
        return FWD.bf(y.float() - (c * s)[:, None] * q)

    def _a8(self, xc, L_):
        """(--act a8) a FITQ linear on a token chunk → bf16: its members' outputs side by side; row-parallel (TP2) each
        rank's input half its own partial (A8 blocks never cross it), each rounded to bf16, then the bf16 all-reduce
        (the ablit sidecar's rank-1 correction on each partial / the replicated output: _r1)"""
        outs = []
        r1 = getattr(L_, "r1", None)
        for m in L_.fq:
            if getattr(L_, "rp", False) and (m.K // 2) % m.bi == 0:  # (a tiny test pack's half under a block: whole)
                h = m.K // 2
                p0 = self._r1(FWD.bf(m(xc[:, :h], 0, h)), xc[:, :h], r1, 0, h)
                p1 = self._r1(FWD.bf(m(xc[:, h:], h, m.K)), xc[:, h:], r1, h, m.K)
                outs.append(FWD.bf(p0.float() + p1.float()))
            else:
                outs.append(self._r1(FWD.bf(m(xc)), xc, r1))
        return torch.cat(outs, -1)

    def _lin_c(self, xc, L_):
        if isinstance(L_, FitqLin):
            return self._a8(xc, L_)
        return super()._lin_c(xc, L_)

    def lin(self, x, L_):
        if isinstance(L_, FitqLin):
            return self.tokmap(lambda xc: self._a8(xc, L_), x)
        r1 = getattr(L_, "r1", None)
        if not getattr(L_, "rp", False):
            if r1 is None:
                return super().lin(x, L_)
            wT = L_.wT()
            return self.tokmap(lambda xc: self._r1(FWD.bf(xc.float() @ wT), xc, r1), x)
        wT = L_.wT()
        h = wT.shape[0] // 2

        def f(xc):
            xf = xc.float()
            p0 = self._r1(FWD.bf(xf[:, :h] @ wT[:h]), xc[:, :h], r1, 0, h)
            p1 = self._r1(FWD.bf(xf[:, h:] @ wT[h:]), xc[:, h:], r1, h, None)
            return FWD.bf(p0.float() + p1.float())
        return self.tokmap(f, x)

    def rank0_hidden(self, n, b=128):
        """a FITQ expert's hidden on rank 0: ⌊b-blocks / 2⌋ (tools/tensor_table.py block_bounds — n / 2 when the blocks
        are even; a tiny test pack's hidden not of whole 128-blocks: n / 2)"""
        return n // b // self.tp * b if n % b == 0 else n // self.tp

    def experts(self, L, z, ids, w, taps=None):
        """--tp 2: each rank's half of every expert's hidden (w1 rows, w2 columns — the expert's own hidden N_e when the
        pack gives it one: params.json quantization_config.expert_hidden), its slot-order fp32 sum rounded to bf16, then
        the bf16 all-reduce (Nano m5n_ref.moe); --tp 1: m5f_fwd's"""
        if self.tp == 1:
            return super().experts(L, z, ids, w, taps)
        c = self.cfg
        N = z.shape[0]
        Y = torch.zeros(self.tp, N, c.K, c.LAT, device=z.device)
        for e in torch.unique(ids).tolist():
            tok, slot = (ids == e).nonzero(as_tuple=True)
            w1, w2, mode = L.weights(e)
            if getattr(L, "fitq_a8", False):                     # (--act a8: the FITQ experts' A8)
                n = w1.N
                hi = self.rank0_hidden(n, w2.bi)
                g = w1(z[tok])
                hh = FWD.act32(g, c.CLAMP) if c.expert_act == "fi" else FWD.act16(FWD.bf(g), c.CLAMP).float()
                for r, (k0, k1) in enumerate(((0, hi), (hi, n))):
                    Y[r, tok, slot] = w2(hh[:, k0:k1], k0, k1)
                continue
            n = w1.shape[0]
            hi = self.rank0_hidden(n) if self.fitq else n // self.tp
            assert tuple(w2.shape) == (c.LAT, n) and n % self.tp == 0, (e, tuple(w1.shape))
            if mode == "a16":
                x, w1, w2 = z[tok].to(F16).float(), w1.to(F16), w2.to(F16)
            elif mode == "w4a8":
                x = FWD.mx8(z[tok])
            else:
                x = z[tok].float()
            g = self.emm(x, w1.float().t())
            hh = FWD.act32(g, c.CLAMP) if c.expert_act == "fi" else FWD.act16(FWD.bf(g), c.CLAMP).float()
            h2 = FWD.mx8(hh) if mode == "w4a8" else hh.to(F16).float() if mode == "a16" else hh
            for r, (k0, k1) in enumerate(((0, hi), (hi, n))):
                Y[r, tok, slot] = self.emm(h2[:, k0:k1].contiguous(), w2[:, k0:k1].float().t())
        acc = None
        for r in range(self.tp):
            a = Y[r, :, 0] * w[:, 0:1]
            for k in range(1, c.K):
                a = a + Y[r, :, k] * w[:, k:k + 1]
            acc = FWD.bf(a).float() if acc is None else acc + FWD.bf(a).float()
        return FWD.bf(acc)

    # ---- the drafter's caches -----------------------------------------------------------------------------------------
    @staticmethod
    def mtp_rollback(state, n):
        """the MTP layer's DSA rows (one prompt: row 0) back to n positions"""
        st = state.get("mtp", 0)
        if st is None:
            return
        state.set("mtp", 0, {k: (v[:n] if torch.is_tensor(v) else v) for k, v in st.items()})


# ---------------------------------------------------------------------------------------------------------- driver
LONG_SEL = 16384


def sel_positions(T):
    """the rows a dump saves (Nano's): every row up to 128; else every 16th and the last 32 (to 16,384); a longer prompt
    every 4096th, every 64th of its second half and the last 32"""
    if T <= 128:
        return list(range(T))
    if T <= LONG_SEL:
        return sorted(set(range(0, T, 16)) | set(range(T - 32, T)))
    return sorted(set(range(0, T, 4096)) | set(range(T // 2, T, 64)) | set(range(T - 32, T)))


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def save(path, d, hashes):
    from safetensors.torch import save_file
    d = {k: v.detach().cpu().clone() for k, v in d.items()}      # (own memory each: Flash's MTP moe.c is its ffn.in)
    save_file(d, path)
    hashes[os.path.basename(path)] = {k: sha(v) for k, v in sorted(d.items())}


def run(M, tok, name, ids, a, out, hashes, log):
    """one prompt → <name>.safetensors, .gen.safetensors, .draft.safetensors (module doc)"""
    dev = M.dev
    T = len(ids)
    sel = sel_positions(T)
    psel = torch.tensor(sel, device=dev)
    t0 = time.time()
    st, mst = FWD.State(), FWD.State()
    ti = torch.tensor(ids, device=dev)
    taps = {}
    h, lg = M.forward(ti, FWD.Rows([T], dev=dev, gdp_pf=a.gdp_pf), state=st, taps=taps, blocks=a.blocks)
    if lg is None:
        raise SystemExit(f"--blocks {a.blocks}: smoke runs stop before the head")
    gen = [int(lg[-1].argmax())]
    dump = {"ids": torch.tensor(ids, dtype=torch.int32), "pos_sel": psel.int(), "logits_sel": lg[psel]}
    for k_, v_ in taps.items():
        dump[k_] = v_ if k_.endswith("moe.ids") else v_[psel]
    nxt = torch.tensor(ids[1:] + [gen[0]], device=dev)
    nll = acc = float("nan")
    if T > 1:
        lp = torch.log_softmax(lg[:-1], -1)
        nll = -lp.gather(1, ti[1:, None]).mean().item()
        acc = (lg[:-1].argmax(-1) == ti[1:]).float().mean().item()
    log(f"{name}: prompt {T} tokens · {time.time() - t0:.0f} s · next-token NLL {nll:.3f} · top-1 {acc:.3f} · "
        f"→ {gen[0]} {tok.decode(gen) if tok else ''!r}")
    save(os.path.join(out, f"{name}.safetensors"), dump, hashes)
    del dump, taps
    Lm = M.mtp_layer()
    rounds = {"rows": [], "bonus": [], "drafts": [], "logits": []}
    first = {}

    def draft_round(rows_ids, start, hid, keep):
        D = {}
        g = M.mtp(Lm, rows_ids, hid, FWD.Rows([rows_ids.shape[0]], start=[start], dev=dev), mst, D)
        dl = M.logits(g[-1:], head="head_draft")
        d, lgs = [int(dl[-1].argmax())], [dl[-1]]
        if not first:
            first.update({f"step0.{k_}": v_[-1:] if v_.dim() and v_.shape[0] == rows_ids.shape[0] else v_
                          for k_, v_ in D.items()})
        gp, pos = g[-1:], start + rows_ids.shape[0] - 1
        for kk in range(1, a.drafts):
            D2 = {}
            g2 = M.mtp(Lm, torch.tensor([d[-1]], device=dev), gp, FWD.Rows([1], start=[pos + kk], dev=dev), mst, D2)
            if len(first) and f"step{kk}.g" not in first:
                first.update({f"step{kk}.{k_}": v_ for k_, v_ in D2.items()})
            dl2 = M.logits(g2, head="head_draft")
            d.append(int(dl2[-1].argmax()))
            lgs.append(dl2[-1])
            gp = g2
        M.mtp_rollback(mst, keep)
        return d, torch.stack(lgs)

    d, dlg = draft_round(nxt, 0, h, T)
    rounds["rows"].append(T - 1), rounds["bonus"].append(gen[0]), rounds["drafts"].append(d), rounds["logits"].append(dlg)
    gl, gh, gt = [], [], {}
    for p in range(a.decode):
        P_ = T + p
        tp_ = {}
        h1, lg1 = M.forward(torch.tensor([gen[-1]], device=dev), FWD.Rows([1], start=[P_], dev=dev), state=st,
                            taps=tp_)
        gen.append(int(lg1[-1].argmax()))
        gl.append(lg1[0]), gh.append(h1[0])
        for k_, v_ in tp_.items():
            gt.setdefault(k_, []).append(v_[0])
        d, dlg = draft_round(torch.tensor([gen[-1]], device=dev), P_, h1, P_ + 1)
        rounds["rows"].append(P_), rounds["bonus"].append(gen[-1]), rounds["drafts"].append(d)
        rounds["logits"].append(dlg)
    N = a.decode
    acc_n = []
    for i, dr in enumerate(rounds["drafts"]):          # round i: bonus = gen[i], drafts → gen[i + 1 …]
        if i + len(dr) > N:
            acc_n.append(-1)
            continue
        n = 0
        while n < len(dr) and dr[n] == gen[i + 1 + n]:
            n += 1
        acc_n.append(n)
    full = [x for x in acc_n if x >= 0]
    mean_acc = sum(full) / max(1, len(full))
    log(f"{name}: {N} decode steps · {time.time() - t0:.0f} s · greedy {tok.decode(gen) if tok else gen!r}")
    log(f"{name}: MTP rounds of {a.drafts} (the 4-bit draft head): accepted {acc_n} · mean {mean_acc:.2f} over "
        f"{len(full)} rounds")
    if N:
        g = {"gen_ids": torch.tensor(gen, dtype=torch.int32), "gen_pos": torch.arange(T, T + N, dtype=torch.int32),
             "gen_logits": torch.stack(gl), "gen_hidden": torch.stack(gh)}
        g.update({k_: torch.stack(v_) for k_, v_ in gt.items()})
        save(os.path.join(out, f"{name}.gen.safetensors"), g, hashes)
    dd = {"rows": torch.tensor(rounds["rows"], dtype=torch.int32), "bonus": torch.tensor(rounds["bonus"], dtype=torch.int32),
          "drafts": torch.tensor(rounds["drafts"], dtype=torch.int32), "logits": torch.stack(rounds["logits"]),
          "accepted": torch.tensor(acc_n, dtype=torch.int32)}
    dd.update(first)
    save(os.path.join(out, f"{name}.draft.safetensors"), dd, hashes)
    return {"tokens": T, "gen": gen, "drafts": rounds["drafts"], "accepted": acc_n, "mean_accepted": mean_acc,
            "nll": nll, "top1": acc, "seconds": round(time.time() - t0)}


def compare(da, db):
    ha, hb = json.load(open(os.path.join(da, "hashes.json"))), json.load(open(os.path.join(db, "hashes.json")))
    same = diff = 0
    first = []
    for f in sorted(set(ha) | set(hb)):
        for k_ in sorted(set(ha.get(f, {})) | set(hb.get(f, {}))):
            if ha.get(f, {}).get(k_) == hb.get(f, {}).get(k_):
                same += 1
            else:
                diff += 1
                first.append(f"{f}:{k_}")
    print(f"[ref] compare {da} {db}: {same} tensors identical, {diff} differ" + (f" — first {first[:8]}" if diff else ""))
    return diff == 0


def make_decoder(kind):
    if callable(kind):
        return kind
    return {"exl3": Exl3Decoder, "torch": TorchDecoder}[kind]()


def main(argv=None, decoder=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="/models")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--out", default="/work/ref/s1")
    ap.add_argument("--names", default="short")
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--tp", type=int, default=2, choices=(1, 2))
    ap.add_argument("--decoder", default="exl3", choices=("exl3", "torch"))
    ap.add_argument("--blocks", type=int, default=None, help="smoke runs: the first N blocks (no head: refused)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dev", default=os.environ.get("M5F_REF_DEV", "cuda"))
    ap.add_argument("--gdp-pf", choices=("recur", "frost"), default="recur",
                    help="the prompt pass's GDP core: recur = the fp32 token recurrence (the fork's decode), frost = the "
                         "fork's Blackwell server prefill, cuDNN Frost's chunked form (the engine's P2966)")
    ap.add_argument("--act", choices=("a16", "a8"), default="a16",
                    help="a FITQ 2.0 pack's route: a16 = the dequantized weights (fp32 trunk / head, fp16 experts — the "
                         "engine's default, Mia's reference A16), a8 = the engine's A8 (server.fitq_act a8: int8 activations per "
                         "(row, 128-block), FitqQ)")
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args(argv)
    if a.compare:
        return 0 if compare(*a.compare) else 1
    FWD.setup(deterministic=True)
    # an op of exllamav3's decode without a deterministic torch implementation warns instead of stopping the run (DSV4.1's
    # reference ran its decode without the flag); --compare of two runs is the determinism check
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[ref] {time.strftime('%H:%M:%S')} {msg}", flush=True)

    fitq = None
    if os.path.exists(os.path.join(a.pack, FITQ_MANIFEST)):     # the FITQ 2.0 pack (config.json, no params.json)
        pj = os.path.join(a.pack, "params.json")                # (a test's tiny pack carries its own)
        ck = PackCkpt([a.pack], index=FITQ_INDEX, params=json.load(open(pj if os.path.exists(pj) else CKPT_PARAMS)))
        fitq = FitqPack(ck, a.pack)
        qc = {}
    else:
        ck = PackCkpt([a.pack])
        qc = ck.params.get("quantization_config") or {}
        if qc.get("quant_method") != "exl3":
            raise SystemExit(f"{a.pack}: params.json has no EXL3 quantization_config (not our pack)")
        if a.act != "a16":
            raise SystemExit("--act a8: a FITQ 2.0 pack's route")
    prompts = json.load(open(a.prompts or os.path.join(a.out, "prompts.json")))
    try:
        from m5f_tok import Tekken
        tok = Tekken(a.pack)
    except Exception as ex:  # (decode only: a log line)
        log(f"no tokenizer ({ex}): ids only")
        tok = None
    dec = None if fitq else make_decoder(decoder or a.decoder)
    with torch.no_grad():
        M = PackModel(ck, dec, dev=a.dev, tp=a.tp, threads=a.threads, fitq=fitq, act=a.act, keep_layers=bool(fitq))
        log(f"pack {a.pack}: {len(M.enc)} {'FITQ 2.0' if fitq else 'EXL3'} linears · draft head "
            f"{'output_draft NVFP4 (drafter sidecar)' if 'output_draft' in M.nv else 'output_draft' if 'output_draft' in M.enc else 'the head'} · decoder "
            f"{('fitq2.py ' + a.act) if fitq else getattr(dec, 'version', 'given')} · TP{a.tp} rounding · {len(M.blocks)} blocks")
        hashes, res = {}, {}
        for name in a.names.split(","):
            res[name] = run(M, tok, name, prompts[name], a, a.out, hashes, log)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    meta = {"pack": a.pack, "pattern": ck.params.get("hybrid_layer_pattern"), "tp": a.tp, "decode": a.decode,
            "gdp_pf": a.gdp_pf,
            "drafts": a.drafts, "decoder": ("fitq2.py" if fitq else getattr(dec, "version", "given")), "act": a.act,
            "form": "fitq2" if fitq else "exl3", "widths": qc.get("widths", {}).get("trunk", {}).get("output"),
            "blocks": [[b.kind, b.ffn, b.mix_sub, b.ffn_sub] for b in M.blocks], "results": res,
            "read_gib": round(ck.bytes / 2**30, 1), "peak_gib": round(peak, 1), "seconds": round(time.time() - t0),
            "forward": "m5f_fwd.py (quant/m5f/model/m5f.py) · " + FWD.FORK}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    json.dump(hashes, open(os.path.join(a.out, "hashes.json"), "w"), indent=1)
    log(f"done · {ck.bytes / 2**30:.1f} GiB read · peak {meta['peak_gib']} GiB on the GPU · {time.time() - t0:.0f} s → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

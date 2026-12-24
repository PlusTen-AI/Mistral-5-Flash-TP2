# SPDX-License-Identifier: Apache-2.0
# Derived from FITQ (https://github.com/Morrowmake/fitq, Copyright 2026 Morrowmake, Apache License 2.0):
# the trellis decode, value arithmetic and rotation of FORMAT.md v1.0 §5.1, §5.5, §6.1-§6.3, §6.7, §7 and
# reader2/fitq_codec.py, rewritten in torch. "This product includes or is derived from FITQ trellis codebooks, quantization
# methods, or encoder/decoder software developed by Morrowmake (https://github.com/Morrowmake/fitq)." (FITQ NOTICE)
"""fitq2.py — decode a FITQ 2.0 ("2.0-dev", container v2) packed matrix to its fp32 original-basis weight, in torch
(CPU or GPU), bit for bit the reference reader's arithmetic (fp32 values, fp64 rotation rounded once to fp32).

FITQ 2.0 is not published (public FITQ = FORMAT.md v1.0, codes t2..t6, one .fitq container). What Mia-AiLab's
NemoChonk-Flash FITQ2 3.5bpw pack (HF @382e7a98, converter 2.0.0 commit 28325f30, not on GitHub) shows, read from its
fitq_manifest.json and safetensors headers and checked on three of its matrices against the original checkpoint (12-23,
plus/results/runs/2026-12-23-mia/prep-fitq2.md):
  - container v2: sharded safetensors + model.safetensors.index.json + fitq_manifest.json ("tensors": one record per
    tensor, its parts = safetensors names). packed parts: streams U32 [K/16, N/16, W] ("tile_order": "input_major":
    tile (i, j) at [j, i]; inside a tile row-major as 1.0), s_row F32 [N] (1.0: fp16), out_signs U32 (iff rot_out > 1);
    sign_in names a "signs" record (part "bits", 1.0 §5.5 layout).
  - codes: fq3p5 = t3p5 and fq5 = t5 (same constants, same decode); fq6 is new: the Q3 multiplies with all four nibbles
    summed (c = A_lo + A_hi + B_lo + B_hi, 0..60), r = 3 c + 4 f (f = t6's 4 fine bits), q 0..240, centre 120.0, unit
    0.0354977548122406. Found by regressing the original (rotated into the stored basis) on the decode's parts; with it
    the decoded matrices' relative MSE equals the pack's own fitq_stats.json "wmse" to 8 digits (fq5 wv 0.00218470481
    vs 0.00218470488; fq6 indexer wq_b 0.000526641824 vs 0.000526641845).
  - rotation and value arithmetic = 1.0 §6.7 / §7 (W = diag(s_out) had_out W~ had_in diag(s_in), fp64, once to fp32)."""
import math

import torch

M32 = 0xFFFFFFFF
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# name: (L, kS_c, f bits, coarse nibbles 2 | 3 | 4, sc, delta, centre, W words a tile)
CODES = {
    "fq3p5": (24, 6, 2, 2, 1, 4, 21.0, 28),
    "fq5": (32, 8, 3, 3, 4, 7, 114.5, 40),
    "fq6": (32, 8, 4, 4, 3, 4, 120.0, 48),
}


def code_check(meta_codes):
    """the manifest's code descriptions (meta.code, meta.signature_inputs.role_codes / head_code) against CODES"""
    for c in meta_codes:
        L, kSc, f, _, _, _, centre, W = CODES[c["code"]]
        assert (c["L"], c["kS"], c["V"], float(c["centre"])) == (L, kSc + 4 * f, 4, centre), c
        assert 2 * W * 16 == 64 * c["kS"], c


def _u32(t):
    """int32 storage (the safetensors U32 bits) -> int64 0..2^32-1"""
    return t.to(torch.int64) & M32


def _mul32(x, k):
    """x * k mod 2^32 in int64 without overflow (x < 2^32; k a python int < 2^32)"""
    kh, kl = k >> 16, k & 0xFFFF
    return (x * kl + (((x * kh) & 0xFFFF) << 16)) & M32


def _windows(w, ns, kS, L):
    """1.0 §6.1: the L-bit MSB-first tail-biting window of steps 0..ns-1 (w int64 [n, Wc], B = ns kS = 32 Wc)"""
    n, nw = w.shape
    B = ns * kS
    assert B == 32 * nw, (B, nw)
    t = torch.arange(ns, device=w.device)
    s0 = ((t + 1) * kS - L) % B
    j, off = s0 // 32, s0 % 32
    wext = torch.cat([w, w[:, :1]], 1)
    hi = (wext[:, j] << off) & M32
    lo = wext[:, j + 1] >> (32 - off)
    return ((hi | lo) & M32) >> (32 - L)


def _fine(wf, ns, f):
    """1.0 §6.3: the 4-lane planar fine words [n, ns] (wf int64 [n, Wf])"""
    t = torch.arange(ns, device=wf.device)
    if f == 2:
        return (wf[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
    if f == 4:
        return (wf[:, t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F
    assert f == 3, f
    g, s = t >> 3, t & 7
    u0, u1, u2 = wf[:, 3 * g], wf[:, 3 * g + 1], wf[:, 3 * g + 2]
    out = torch.empty_like(u0)
    sel = [u0 & 0x07070707, (u0 >> 3) & 0x07070707, u1 & 0x07070707, (u1 >> 3) & 0x07070707, u2 & 0x07070707,
           (u2 >> 3) & 0x07070707, ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404),
           ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)]
    for k in range(8):
        m = s == k
        out[:, m] = sel[k][:, m]
    return out


def decode_q(words, code):
    """tiles' streams (int64 [n, W]) -> q uint8 [n, 256] in tile value order (row p // 16, column p % 16)"""
    L, kSc, f, nib, sc, delta, _, W = CODES[code]
    n, nw = words.shape
    assert nw == W, (code, nw)
    ns = 64
    Wc = ns * kSc // 32
    x = _windows(words[:, :Wc], ns, kSc, L)
    fw = _fine(words[:, Wc:], ns, f)
    ph = torch.arange(ns, device=words.device) & 3
    c = torch.zeros_like(x)
    for p in range(4):
        m = ph == p
        xa = x[:, m]
        A = _mul32(xa, FITQ_K0[p])
        cp = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)
        if nib >= 3:
            Bm = _mul32(xa, FITQ_K1[p])
            cp = cp + (Bm & 0x0F0F0F0F)
            if nib == 4:
                cp = cp + ((Bm >> 4) & 0x0F0F0F0F)
        c[:, m] = cp
    r = sc * c + delta * fw
    q = torch.stack([(r >> (8 * v)) & 255 for v in range(4)], -1)
    return q.reshape(n, 256).to(torch.uint8)


def signs(bits_u32, n):
    """1.0 §5.5: int32 words -> bool [n] (True = multiply by -1)"""
    w = _u32(bits_u32.reshape(-1))
    i = torch.arange(n, device=w.device)
    return ((w[i // 32] >> (i % 32)) & 1).bool()


def _fwht(x, b):
    """had_b along the last axis of x [m, n] fp64: reader2's Sylvester butterflies in its order, then / sqrt(b)"""
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = torch.stack((a + c, a - c), dim=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def unrotate(wt, s_in, b_in, s_out, b_out):
    """1.0 §7.2 / §7.4: fp32 W~ [N, K] -> fp32 W (fp64 inside, rounded once); rows b_out-aligned"""
    x = wt.to(torch.float64)
    if b_in > 1:
        x = _fwht(x, b_in)
        x = x * torch.where(s_in, -1.0, 1.0).to(x)[None, :]
    if b_out > 1:
        x = _fwht(x.t().contiguous(), b_out).t()
        x = x * torch.where(s_out, -1.0, 1.0).to(x)[:, None]
    return x.to(torch.float32)


def decode(rec, streams, s_row, out_bits, in_bits, in_rec, dev, rows=4096):
    """one packed record -> fp32 [N, K] original basis on dev. streams int32 [K/16, N/16, W]; s_row fp32 [N]; out_bits
    int32 (None iff rot_out = 1); in_bits int32 + in_rec = the sign_in record (None iff rot_in = 1). Output rows in
    chunks of `rows` (a multiple of 128): the tile decode and the rotation of a chunk need only its rows."""
    assert rec["kind"] == "packed" and rec.get("tile_order", "input_major") == "input_major", rec
    N, K = rec["shape"]
    code = rec["code"]
    _, _, _, _, _, _, centre, W = CODES[code]
    b_in, b_out = rec["rot_in"], rec["rot_out"]
    assert tuple(streams.shape) == (K // 16, N // 16, W), (rec, tuple(streams.shape))
    assert tuple(s_row.shape) == (N,) and s_row.dtype == torch.float32, (rec, s_row.dtype)
    assert (b_in > 1) == (in_bits is not None) and (b_out > 1) == (out_bits is not None), rec
    s_in = None
    if b_in > 1:
        assert in_rec["n"] == K and in_rec["block"] == b_in and K % b_in == 0, (rec, in_rec)
        s_in = signs(in_bits.to(dev), K)
    s_out = signs(out_bits.to(dev), N) if b_out > 1 else None
    assert N % b_out == 0 and rows % 128 == 0
    unit = torch.tensor(rec["unit"], dtype=torch.float32)
    assert float(unit) == rec["unit"], rec                               # exactly an fp32 value (1.0 §5.1)
    cen = torch.tensor(centre, dtype=torch.float32)
    out = torch.empty(N, K, dtype=torch.float32, device=dev)
    Kt = K // 16
    for r0 in range(0, N, rows):
        r1 = min(N, r0 + rows)
        st = _u32(streams[:, r0 // 16:r1 // 16].to(dev)).reshape(-1, W)
        q = decode_q(st, code).reshape(Kt, (r1 - r0) // 16, 16, 16).permute(1, 2, 0, 3).reshape(r1 - r0, K)
        sr = s_row[r0:r1].to(dev)
        wt = ((q.to(torch.float32) - cen.to(dev)) * unit.to(dev)) * sr[:, None]           # 1.0 §6.7, left to right
        out[r0:r1] = unrotate(wt, s_in, b_in, None if s_out is None else s_out[r0:r1], b_out)
    return out

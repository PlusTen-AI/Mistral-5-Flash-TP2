# m5f_fwd.py — vendored copy of quant/m5f/model/m5f.py (the Mistral 5 Flash forward the EXL3 conversion and the sim run;
# written from Mistral's vLLM fork @16916ca8 — its own docstring below). This model folder is exported alone, so the
# reference (m5f_ref.py) carries it. Source: ~/Projects/engine/quant/m5f/model/m5f.py, sha256 8c539911b60595ecafa0f20f6cb0c7116aa854a179fa1fb96be7c9ba9272f2fd
# (12-23: expert width N_e — pruned experts; opt-in Rows(gdp_pf="frost"): the official GDP prefill form). Everything after the marker line is that file byte for byte (tools/test_pack_cpu.py checks it); do not edit
# here — change the source and copy it again.
# ---- vendored below ----
"""m5f.py — Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview @418b84aa) reference forward in plain PyTorch, driven
layer by layer by the EXL3 conversion (quant/m5f/convert) and the sim (quant/m5f/sim). API: API.md; report: ../fwd.md.

Numerics = the model maker's serving code, Mistral's vLLM fork @16916ca8 (plus/models/mistral-5-nano/ref/vllm-m5;
F/ = vllm/models/mistral/mistral_large5/nvidia/), on Flash's path `mistral_bf16_mxfp4_mxfp8_routed_experts`
(transformers_utils/configs/mistral.py:373-384: params.json has no `quantization` block, `converted.
PackMxfp4RoutedExperts` → F/mxfp4_routed_experts.py:534-563: every LinearBase / lm_head UnquantizedLinearMethod = BF16,
routed experts MXFP4 × MXFP8). Started from the verified Nano reference (plus/models/mistral-5-nano/tools/ref/
m5n_ref.py); the same code runs Nano's config (MXFP8 W8A8 for linears that ship a qscale_weight, score-space router
bias, no decay bound, MTP shortcut) — test_cpu.py checks it against m5n_ref on tiny weights. Flash differs in:
  · trunk BF16: every linear is a bf16 GEMM with fp32 sums → bf16 (no qscale_weight in the checkpoint)
  · router bias in logit space: keys = logit + bias (F/moe.py:79, 183), weights still σ(logit)/Σ · 3.16
  · GDP log decay clamped below at −20 (F/gdp.py:672-681 compute_log_decay; params gdp.decay.lower_bound)
  · MTP without the shortcut: router and latent down read the post-attention norm output (F/mtp.py:178-189,
    configs/mistral.py:898 latent_moe_shortcut = mtp.shortcut_moe, absent in Flash)
  · sizes: hidden 5632, GDP 40 heads, DSA 32 q heads, indexer 8 heads, latent 1536, expert hidden 7168, dense 22528,
    52 blocks (GDP 40, DSA 12; MoE 36, dense 4)
The rounding points (one bf16 stream dtype; fp32 inside the ops):
  · wide residual (F/wide_residual.py:58-237): three bf16 streams; read = bf16(σ(ρ)) factors, fp32 mix in stream
    order, RMSNorm of bf16(mix) in fp32, × w → bf16; write = bf16(fma(u, 2σ(ω), fl(x·(1 − 0.1·σ(−κ))))), u fp32
  · GDP (F/gdp.py): merged bf16 GEMM, causal conv 4 (fp32 products, oldest tap first, SiLU → bf16), the token
    recurrence in fp32 (decay once, three Householder updates in order, q̂ k̂ L2-normed, q̂ · 128^−½), gated RMSNorm
    per 64 (silu gate before the norm) → bf16, wo; opt-in Rows(gdp_pf="frost"): the core in the fork's Blackwell server
    prefill form (cuDNN Frost's chunked form and rounding points, frost_core) — the engine's prompt-step arithmetic
  · DSA (F/sparse_mqa*.py, F/indexer.py): q k v bf16 GEMM; KV rows FP8 (pow2 scale per 128 by the bit ceiling of
    amax/448), the attention on their values: logit = q·K · fl(256^−½·log2 e), p = exp2(logit − max) fp32,
    o = bf16(Σ bf16(p)·V / Σ p); indexer (only when a row passes 2048: below, every earlier token is selected):
    LayerNorm → wq_b, wk / weights_proj, key LayerNorm → bf16 → FP8 per token, q FP8 per head, score =
    s_k · Σ_h w_h q_s · 8^−½ 128^−½ · ReLU(q8_h·k8_j), top 2048 (higher score, then lower index)
  · MoE (F/moe.py, F/mxfp4_routed_experts.py, FlashInfer CuTe W4A8): router fp32 GEMM, top 10 by the kernel's packed
    key (bits order, ties → lower id), weights σ / Σσ · 3.16 (fp32); latent down bf16; experts mxfp8(z) × MXFP4 →
    fp32 → clamped ReLU² in fp32 → mxfp8 → × MXFP4 → fp32, × weight, summed in slot order in fp32 → bf16 (the epilogue
    Nano's stream read in FlashInfer @d91c6437); vLLM RMSNorm₁₅₃₆; latent up bf16; shared expert bf16; routed +
    shared in fp32 inside the write
  · head: fp32 logits of the bf16 hidden and bf16 weights (`unemb_logits_in_fp32` → head_dtype float32)
One computation (TP 1): no row-parallel partial is rounded (the official TP 4 rounds each rank's partial to bf16
before the all-reduce; that is a deployment choice, not the model).
Batch invariance: per-token work runs in fixed token chunks (Cfg.tok_chunk, zero-padded), expert GEMMs in fixed
chunks (Cfg.exp_chunk), the GDP recurrence in fixed row groups (Cfg.gdp_rows, empty rows padded), attention a row at a
time — a row's result does not depend on which rows share its call (1 node = the 4-node row split, bit for bit)."""
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
import torch.nn.functional as Fn

F32, BF, F16, F64 = torch.float32, torch.bfloat16, torch.float16, torch.float64
C448 = torch.tensor(1.0 / 448.0, dtype=F32).item()          # fl32(1/448), as the fork's kernels hold it
LOG2E = 1.4426950408889634
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
FORK = "github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d880553d3fa46e40715654c1b6d2f2c3"


def setup(deterministic=True):
    """process-wide numerics: no TF32, no reduced-precision reductions; deterministic cuBLAS (call before CUDA work)"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    if deterministic:
        torch.use_deterministic_algorithms(True)


# ====================================================================================================== numerics
def bf(x):
    return x.to(BF)


def e4m3(x):
    """e4m3fn round-to-nearest-even of clamp(x, ±448), as exact fp32 values"""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def mx8(x):
    """MXFP8 activation (F/wide_residual.py:86-101; FlashInfer mxfp8_quantize the same): per 32 along the last dim,
    e8 = biased exponent of fl(amax·fl(1/448)) + 1 when any mantissa bit is set (a subnormal: only above 2^-127), at
    most 254; q = e4m3_rne(clamp(x·2^(127−e8), ±448)) (e8 = 0: q = 0). → q·2^(e8−127), exact fp32."""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    p = y.abs().amax(-1, keepdim=True) * C448
    bits = p.view(torch.int32)
    ex, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((ex != 0) | (man > 0x400000))
    e8 = torch.clamp(ex + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(e8), (254 - e8) << 23).view(F32)
    q = e4m3(y * inv)
    return (q * (e8 << 23).view(F32)).reshape(shp)


def pow2_ceil(v):
    """the fork's KV / indexer scale: fp32 v rounded up to a power of two by its bits ((b + 0x7FFFFF) & 0x7F800000)"""
    b = v.contiguous().view(torch.int32)
    return ((b + 0x7FFFFF) & 0x7F800000).view(F32)


def fp8_rows(x, g):
    """FP8 with one pow2 scale per g along the last dim (F/sparse_mqa_fp8_cache.py, F/indexer.py _ue8m0_scale_from_amax):
    s = pow2_ceil(amax / 448), q = e4m3(clamp(x·(1/s))) (s = 0: q = 0). → (q values fp32, s fp32 [..., n/g])"""
    shp = x.shape
    y = x.float().reshape(*shp[:-1], shp[-1] // g, g)
    s = pow2_ceil(y.abs().amax(-1) / 448.0)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    return e4m3(y * inv.unsqueeze(-1)).reshape(shp), s


def fp8_deq(x, g):
    """x → the values an FP8 row of pow2 scales per g holds (q·s), fp32"""
    q, s = fp8_rows(x, g)
    shp = x.shape
    return (q.reshape(*shp[:-1], shp[-1] // g, g) * s.unsqueeze(-1)).reshape(shp)


def fma32(a, b, c):
    """fl32(a·b + c) (one rounding; fp64 stands in for the fma)"""
    return (a.double() * b.double() + c.double()).float()


def decode_mxfp4(codes, scales):
    """MXFP4 → exact fp32. codes u8 [..., R, C/2] (element 2j = the low nibble), scales E8M0 u8 [..., R, C/32] →
    fp32 [..., R, C] = e2m1 · 2^(s − 127) (s = 0: 2^-127, a subnormal; s = 255: NaN). Every value is exact in fp32
    (and in bf16)."""
    lut = torch.tensor(E2M1, dtype=F32, device=codes.device)
    b = torch.arange(256, device=codes.device)
    pair = torch.stack((lut[b & 15], lut[b >> 4]), -1)                 # [256, 2]: a byte → (low, high) values
    v = pair[codes.long()]                                              # [..., R, C/2, 2]
    s = scales.to(torch.int32)
    sv = torch.where(s == 0, torch.full_like(s, 0x00400000), s << 23).view(F32)
    sv = torch.where(s == 255, torch.full_like(sv, float("nan")), sv)
    shp = tuple(codes.shape[:-1]) + (codes.shape[-1] * 2,)
    return (v.reshape(*codes.shape[:-1], -1, 32) * sv.unsqueeze(-1)).reshape(shp)


def dq_qscale(w, s):
    """BF16 weight + F32 qscale [N, K/32] (powers of two) → the official MXFP8 load e4m3_rne(clamp(W/s, ±448))·s, bf16
    (exact) — only for checkpoints that ship qscale_weight (Nano); Flash has none"""
    sf = s.float().repeat_interleave(32, 1)
    assert torch.equal(sf, pow2_ceil(sf)) and (sf > 0).all(), "qscale_weight: not powers of two"
    q = e4m3(w.float() / sf) * sf
    out = bf(q)
    assert torch.equal(out.float(), q), "MXFP8 value not exact in bf16"
    return out


def act16(x, clamp):
    """clamped ReLU² of the dense / shared MLP (F/mlp.py:19-35): bf16(ReLU(c·tanh(x·fl(1/c)))²) on the bf16 GEMM output"""
    c = clamp * torch.tanh(x.float() * (1.0 / clamp))
    r = torch.relu(c)
    return bf(r * r)


def act32(g, clamp):
    """the routed experts' FlashInfer epilogue: ReLU(c·tanh(g·fl(1/c)))² on the fp32 GEMM1 output, kept fp32"""
    c = torch.relu(clamp * torch.tanh(g * (1.0 / clamp)))
    return c * c


# ====================================================================================================== checkpoint
# ---- the official GDP prefill (opt-in, Rows(gdp_pf="frost")): cuDNN Frost's chunked form with its rounding points — the
# same code as plus common/engine/tests/test_delta.py frost_scan / frost_inv / frost_core (the engine's P2966 unit test)
def frost_scan(x):
    """cuDNN Frost's chunk scan of [..., 64] fp32 values: two warp halves, Hillis–Steele shuffles (each step adds the
    value `off` lanes down, read before the step), then the first half's total added to the second half"""
    h = x.reshape(*x.shape[:-1], 2, 32)
    for off in (1, 2, 4, 8, 16):
        h = torch.cat([h[..., :off], h[..., off:] + h[..., :-off]], -1)
    lo, hi = h[..., 0, :], h[..., 1, :]
    return torch.cat([lo, hi + lo[..., 31:32]], -1)


def frost_inv(M):
    """(I + strict_lower(M))⁻¹ of M [H, 64, 64] bf16 in Frost's blockwise form (common/blockwise_inverse.py): the 8 × 8
    diagonal blocks by Gauss–Jordan rows in fp32 (each update a product then a sum, two roundings) → bf16, then
    8 → 16 → 32 → 64: C ← bf16(bf16(−(D⁻¹·C))·A⁻¹), C the raw M block; fp32 sums of bf16 operands"""
    Mf = M.float()
    X = torch.zeros_like(Mf)
    ar = torch.arange(8, device=M.device)
    for d in range(0, 64, 8):
        Rw = Mf[:, d:d + 8, d:d + 8].clone()
        Rw[:, ar, ar] = 1.0
        for s in range(7):
            sc = -Rw[:, :, s].clone()
            src = Rw[:, s, :s].clone()
            act = (ar > s)[None, :, None]
            Rw[:, :, :s] = torch.where(act, Rw[:, :, :s] + sc[:, :, None] * src[:, None, :], Rw[:, :, :s])
            Rw[:, :, s] = torch.where(act[:, :, 0], sc, Rw[:, :, s])
        X[:, d:d + 8, d:d + 8] = Rw.bfloat16().float()
    for n in (8, 16, 32):
        for d in range(0, 64, 2 * n):
            Di, Ai, C = X[:, d + n:d + 2 * n, d + n:d + 2 * n], X[:, d:d + n, d:d + n], Mf[:, d + n:d + 2 * n, d:d + n]
            Tm = (-(Di @ C)).bfloat16().float()
            X[:, d + n:d + 2 * n, d:d + n] = (Tm @ Ai).bfloat16().float()
    return X.bfloat16()


def frost_core(qn, kn, v, beta, g, S, pos0, scale=128 ** -0.5):
    """One sequence's GDP prefill core in cuDNN Frost's chunked form (the official Blackwell server path: the fork's
    F/gdp.py prefills_in_cudnn → gdp_engine.py's num_householder expansion of kernel/gdn_prefill_f16.py), with its
    rounding points: qn [T,H,128] / kn [T,H,U,128] the l2-normed q / k in fp32 (bf16 here: Frost's l2norm output),
    v [T,H,U,DV] the bf16 conv values, beta [T,H,U] fp32, g [T,H] the log decay (natural log), S [H,DV,128] fp32, pos0
    the absolute position of row 0 (the chunk grid: 64 expanded positions p = 3t + u, blocks of 64 tokens, from the
    sequence's position 0; positions outside the call neutral). Returns o [T,H,DV] bf16, S."""
    T, H, U, DK = kn.shape
    dev_, b16 = kn.device, torch.bfloat16
    qb, kb, vb = qn.bfloat16().float(), kn.bfloat16().float(), v.float()
    g2 = g.float() * LOG2E
    P0, P1 = 3 * pos0, 3 * (pos0 + T)
    S = S.clone().float()
    o = torch.zeros(T, H, v.shape[-1], device=dev_)
    low = torch.tril(torch.ones(64, 64, dtype=torch.bool, device=dev_))
    ar = torch.arange(64, device=dev_)
    blk_cur, Oacc, Qb, ct = None, None, None, None

    def store(blk):
        tok = 64 * blk + ar
        ok = (tok >= pos0) & (tok < pos0 + T)
        o[(tok - pos0)[ok]] = Oacc[:, ok].permute(1, 0, 2)

    for cg in range(P0 // 64, (P1 - 1) // 64 + 1):
        blk, cb = cg // 3, cg % 3
        p = 64 * cg + ar
        t, u = p // 3, p % 3
        ok = (t >= pos0) & (t < pos0 + T)
        ti = (t - pos0).clamp(0, T - 1)
        Kc = torch.where(ok[None, :, None], kb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,128]
        Vc = torch.where(ok[None, :, None], vb[ti, :, u].permute(1, 0, 2), 0.0)       # [H,64,DV]
        Bc = torch.where(ok[None, :], beta[ti, :, u].permute(1, 0), 0.0)               # [H,64]
        cs = frost_scan(torch.where((ok & (u == 0))[None, :], g2[ti].permute(1, 0), 0.0))
        cp = torch.exp2(cs)
        Sb = S.bfloat16().float()
        if blk != blk_cur:  # the block's first chunk in the call: Q·S_b once
            if Oacc is not None:
                store(blk_cur)
            blk_cur = blk
            tok = 64 * blk + ar
            tv = (tok >= pos0) & (tok < pos0 + T)
            tt = (tok - pos0).clamp(0, T - 1)
            Qb = torch.where(tv[None, :, None], qb[tt].permute(1, 0, 2), 0.0)
            ct = frost_scan(torch.where(tv[None, :], g2[tt].permute(1, 0), 0.0))
            Oacc = ((Qb @ Sb.transpose(-1, -2)) * torch.exp2(ct)[:, :, None]) * scale
        KK = Kc @ Kc.transpose(-1, -2)
        M = torch.where(low, (KK * torch.exp2(cs[:, :, None] - cs[:, None, :])) * Bc[:, :, None], 0.0).bfloat16()
        Tb = (frost_inv(M).float() * Bc[:, None, :]).bfloat16().float()
        Y = (Vc - ((Kc @ Sb.transpose(-1, -2)) * cp[:, :, None]).bfloat16().float()).bfloat16().float()
        Ua = Tb @ Y
        dU = (Ua * torch.exp2(cs[:, 63:64] - cs)[:, :, None]).bfloat16().float()
        S = S * cp[:, 63][:, None, None] + dU.transpose(-1, -2) @ Kc
        pre = ct[:, (64 * cb - 1) // 3:(64 * cb - 1) // 3 + 1] if cb > 0 else torch.zeros_like(ct[:, :1])
        jm = ar[None, :] <= (3 * ar + 2 - 64 * cb)[:, None]                              # [token, position]
        A = torch.where(jm, ((Qb @ Kc.transpose(-1, -2)) * torch.exp2((ct - pre)[:, :, None] - cs[:, None, :])) * scale,
                        0.0).bfloat16().float()
        Oacc = Oacc + A @ Ua.bfloat16().float()
    store(blk_cur)
    return o.bfloat16(), S


class Ckpt:
    """the checkpoint by tensor name: the index + each shard's safetensors header, a tensor read on demand into fresh
    memory with pread (no mmap; on Linux its file pages are dropped after the read — GB10 shares memory with the GPU).
    `dirs`: folders searched in order for a shard (staged copies first, the original last). Thread-safe."""
    DT = {"BF16": BF, "F32": F32, "F16": F16, "U8": torch.uint8, "I8": torch.int8, "I32": torch.int32,
          "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn}

    def __init__(self, dirs, index="consolidated.safetensors.index.json", params="params.json"):
        self.dirs = [dirs] if isinstance(dirs, str) else [d for d in dirs if d]
        self.map = json.load(open(self._find(index)))["weight_map"]
        self.params = params if isinstance(params, dict) else json.load(open(self._find(params)))
        self.hdr = {}
        self.lock = threading.Lock()
        self.bytes = 0

    def _find(self, f):
        if os.path.isabs(f):
            return f
        for d in self.dirs:
            p = os.path.join(d, f)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"{f} in {self.dirs}")

    def _h(self, f):
        with self.lock:
            if f not in self.hdr:
                path = self._find(f)
                fd = os.open(path, os.O_RDONLY)
                n = int.from_bytes(os.pread(fd, 8, 0), "little")
                self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n, path)
            return self.hdr[f]

    def has(self, name):
        return name in self.map

    def keys(self, prefix=""):
        return sorted(k for k in self.map if k.startswith(prefix))

    def meta(self, name):
        """→ (file path, absolute byte offset, nbytes, dtype str, shape)"""
        fd, h, base, path = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        return path, base + a, b - a, m["dtype"], list(m["shape"])

    def raw(self, name):
        """→ CPU tensor of the stored dtype and shape"""
        fd, h, base, _ = self._h(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        n = b - a
        buf = bytearray(n)
        mv, done = memoryview(buf), 0
        while done < n:
            if hasattr(os, "preadv"):
                k = os.preadv(fd, [mv[done:]], base + a + done)
            else:
                chunk = os.pread(fd, n - done, base + a + done)
                k = len(chunk)
                mv[done:done + k] = chunk
            if k <= 0:
                raise IOError(name)
            done += k
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, base + a, n, os.POSIX_FADV_DONTNEED)
        with self.lock:
            self.bytes += n
        return torch.frombuffer(buf, dtype=self.DT[m["dtype"]]).reshape(m["shape"])

    def get(self, name, dev, dtype=None):
        t = self.raw(name).to(dev)
        return t if dtype is None else t.to(dtype)

    def close(self):
        with self.lock:
            for fd, *_ in self.hdr.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self.hdr = {}


# ====================================================================================================== config
@dataclass
class Cfg:
    H: int
    NS: int
    MAX_FORGET: float
    EPS: float
    GH: int
    GK: int
    GV: int
    NHH: int
    CONV: int
    DECAY_LB: object        # float or None
    DH: int
    DD: int
    TOPK: int
    IH: int
    ID: int
    IEPS: float
    E: int
    K: int
    LAT: int
    EI: int
    NSH: int
    RSCALE: float
    BIAS_SPACE: str         # "logit" | "score"
    DI: int
    CLAMP: float
    V: int
    pattern: str
    mtp_n: int
    mtp_depth: int
    mtp_moe: bool
    mtp_shortcut: bool
    MIH: int
    MID: int
    head_fp32: bool
    # run-time choices (not the model): batch-invariant chunking, the MTP KV form, the experts' activation form
    tok_chunk: int = 2048
    exp_chunk: int = 128
    gdp_rows: int = 8
    gdp_tchunk: int = 2048
    attn_elems: int = 1 << 25
    mtp_kv_fp8: bool = True
    expert_act: str = "fi"

    @classmethod
    def from_params(cls, p, **kw):
        g, m, d = p["gdp"], p["moe"], p["dsa"]
        wr = p["residual"]["wide_residual"]
        decay = g.get("decay") or {"activation": "softplus", "lower_bound": g.get("decay_lower_bound")}
        # what this forward implements (configs/mistral.py:_remap_mistral_large5_args and the model files)
        assert p.get("nope") == "nope" and not d.get("rope_head_dim") and p.get("n_kv_heads", 1) == 1, "NoPE MQA only"
        assert p.get("ffn_type") == "squared_relu" and m.get("shortcut_moe_pos1") and m.get("expert_latent_rms_norm")
        assert m.get("renorm_strategy", "NORMALIZED_SIGMOID") == "NORMALIZED_SIGMOID"
        assert m.get("use_load_balancing_bias", True) and m.get("num_expert_groups", 1) == 1
        assert g["n_qk_heads"] == g["n_v_heads"] and g["output_gate"] == "mamba2" and decay["activation"] == "softplus"
        assert d.get("fp8_indexer", True) and d.get("fp8_kv_cache") and not d.get("ssmax_scaling")
        assert not (d.get("fp8_kv_cache_scale_floor") or d.get("fp8_indexer_k_amax_floor")
                    or d.get("fp8_indexer_q_amax_floor")), "amax / scale floors: not implemented"
        assert p.get("unemb_logits_in_fp32") and not p.get("tied_embeddings")
        sharing = d.get("sharing")
        if sharing:   # "full" on every '*' (own indexer, F/../common/layer_pattern.py:104-109), nothing shared
            sh = sharing.split(",")
            assert len(sh) == len(p["hybrid_layer_pattern"]), "sharing pattern length"
            for mode, ch in zip(sh, p["hybrid_layer_pattern"]):
                assert mode == ("full" if ch == "*" else "off") or ch not in "M*", (mode, ch)
        mt = p.get("mtp") or {}
        md = mt.get("dsa") or {}
        assert not mt or (mt.get("norm_strategy") == "megatron" and mt.get("n_layers") == 1
                          and md.get("topk") == d["topk"] and not md.get("sharing"))
        return cls(H=p["dim"], NS=wr["num_residuals"], MAX_FORGET=float(wr["retention"]["max_forget"]),
                   EPS=float(p["norm_eps"]), GH=g["n_qk_heads"], GK=g["qk_head_dim"], GV=g["v_head_dim"],
                   NHH=g["num_householder"], CONV=g["conv_kernel_size"], DECAY_LB=decay.get("lower_bound"),
                   DH=p["n_heads"], DD=p["head_dim"], TOPK=d["topk"], IH=d["n_heads"], ID=d["head_dim"],
                   IEPS=float(d.get("norm_eps", 1e-6)), E=m["num_experts"], K=m["num_experts_per_tok"],
                   LAT=m["expert_latent_dim"], EI=m["expert_hidden_dim"], NSH=m.get("num_shared_experts", 1),
                   RSCALE=float(m["routed_scale"]), BIAS_SPACE=m.get("router_bias_space", "score"),
                   DI=p["hidden_dim"], CLAMP=float(p["squared_relu_tanh_clamp_scale"]), V=p["vocab_size"],
                   pattern=p["hybrid_layer_pattern"], mtp_n=mt.get("n_layers", 0), mtp_depth=mt.get("depth", 0),
                   mtp_moe=bool(mt.get("is_moe", False)), mtp_shortcut=bool(mt.get("shortcut_moe", False)),
                   MIH=md.get("n_heads", 0), MID=md.get("head_dim", 0), head_fp32=True, **kw)


@dataclass
class Block:
    b: int
    kind: str          # "gdp" | "dsa" | "mtp"
    ffn: str           # "none" | "dense" | "moe"
    mix_sub: int
    ffn_sub: object    # int or None
    pmix: str          # checkpoint prefix of the mixer ("layers.N.")
    pffn: object       # checkpoint prefix of the FFN: dense under its own sublayer, MoE under the mixer's


def blocks_of(pattern):
    """hybrid_layer_pattern → [(kind, ffn, mix_sub, ffn_sub)] (configs: parse_hybrid_layer_pattern)"""
    out = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            out.append(["gdp" if ch == "M" else "dsa", "none", i, None])
        elif ch in "-E" and out and out[-1][1] == "none":
            out[-1][1], out[-1][3] = ("dense" if ch == "-" else "moe"), i
        else:
            raise ValueError(f"pattern {pattern!r}: {ch!r} at {i}")
    return out


class Rows:
    """rows (or row chunks) laid end to end: lens, cu offsets, start (first position of each), pos [N] long; gdp_pf:
    the GDP core's form for these rows — "recur" (default: the fp32 token recurrence, the fork's decode) or "frost"
    (opt-in, a prompt pass: the fork's Blackwell server prefill, cuDNN Frost's chunked form, frost_core)"""

    def __init__(self, lens, start=None, dev="cpu", gdp_pf="recur"):
        assert gdp_pf in ("recur", "frost")
        self.gdp_pf = gdp_pf
        self.lens = [int(x) for x in lens]
        self.n = len(self.lens)
        self.start = [0] * self.n if start is None else [int(x) for x in start]
        self.cu = [0]
        for x in self.lens:
            self.cu.append(self.cu[-1] + x)
        self.N = self.cu[-1]
        self.pos = (torch.cat([torch.arange(s, s + n) for s, n in zip(self.start, self.lens)]) if self.n
                    else torch.zeros(0, dtype=torch.long)).to(dev)


class State:
    """per-row mixer state carried across calls for rows cut into chunks (same row order every call): GDP state fp32
    [GH, GV, GK] + conv history bf16 [CONV−1, C]; DSA FP8-KV values, index keys and their scales. Keyed (block, row)."""

    def __init__(self):
        self.d = {}

    def get(self, key, r):
        return self.d.get((key, r))

    def set(self, key, r, v):
        self.d[(key, r)] = v


class Conn:
    """a wide-residual connection's scalars (F/wide_residual.py:177-203): read factors bf16(σ(ρ)) (div_rn(1, 1 + exp(−ρ))
    in fp32), write 2σ(ω) and retention fma(σ(−κ), −max_forget, 1) in fp32"""

    def __init__(self, ck, p, dev, max_forget, write=True, read_name=None):
        rho = ck.raw(read_name or p + "reader.read_logit").float()
        self.read = bf(1.0 / (1.0 + torch.exp(-rho))).float().to(dev)
        self.write = self.ret = None
        if write:
            om = ck.raw(p + "writer.write_logit").float()
            ka = ck.raw(p + "writer.discount.retention_logit").float()
            self.write = ((1.0 / (1.0 + torch.exp(-om))) * 2.0).to(dev)
            sig = 1.0 / (1.0 + torch.exp(ka))
            self.ret = fma32(sig, torch.tensor(-max_forget, dtype=F32), torch.tensor(1.0)).to(dev)


class Lin:
    """one linear as the official load leaves it: w = exact bf16 image [out, in]; mx = MXFP8 W8A8 (the checkpoint ships
    a qscale_weight: Nano) else BF16 (Flash). wT: the fp32 transpose, made once and kept while the layer lives."""

    def __init__(self, w, mx=False):
        self.w, self.mx, self._wT = w, mx, None

    def wT(self):
        if self._wT is None:
            self._wT = self.w.float().t()
        return self._wT


# ====================================================================================================== a layer
class Layer:
    """one block's weights (everything but the routed experts resident; experts read on demand, raw bytes kept on the
    device after the first read). Expert overrides: set_expert / set_expert_source (the quantized-stream flow)."""

    def __init__(self, model, blk):
        self.m, self.blk = model, blk
        self.W = {}
        self._raw = {}
        self.over = {}
        self.src, self.src_mode = None, "a16"
        self.cache_raw = True
        model._load(self)

    # ---- experts -----------------------------------------------------------------------------------------------
    @property
    def xp(self):
        return self.W.get("experts")

    def expert_names(self, e):
        p = f"{self.xp}{e}."
        return {"w1": p + "w1.weight", "w1_scale": p + "w1.weight_scale", "w2": p + "w2.weight",
                "w2_scale": p + "w2.weight_scale"}

    def expert_raw(self, e):
        """→ (w1 codes u8 [EI, LAT/2], w1 E8M0 u8 [EI, LAT/32], w2 codes u8 [LAT, EI/2], w2 E8M0 u8 [LAT, EI/32]), device"""
        r = self._raw.get(e)
        if r is None:
            n = self.expert_names(e)
            r = tuple(self.m.ck.get(n[k], self.m.dev) for k in ("w1", "w1_scale", "w2", "w2_scale"))
            if self.cache_raw:
                self._raw[e] = r
        return r

    def prefetch(self, ids):
        """read the raw bytes of experts ids on the model's pool (skips cached ones)"""
        need = [e for e in ids if e not in self._raw]
        if need and self.cache_raw:
            names = [self.expert_names(e) for e in need]
            raws = self.m.pool.map(lambda n: [self.m.ck.raw(n[k]) for k in ("w1", "w1_scale", "w2", "w2_scale")],
                                   names)
            for e, r in zip(need, raws):
                self._raw[e] = tuple(t.to(self.m.dev) for t in r)

    def expert_f32(self, e):
        """→ (w1 fp32 [EI, LAT], w2 fp32 [LAT, EI]): the stored MXFP4, decoded exactly"""
        w1, s1, w2, s2 = self.expert_raw(e)
        return decode_mxfp4(w1, s1), decode_mxfp4(w2, s2)

    def weights(self, e):
        """→ (w1, w2, mode) the forward uses for expert e: an override, the source's, or the stored MXFP4 (w4a8)"""
        if e in self.over:
            return self.over[e]
        if self.src is not None:
            r = self.src(e)
            if r is not None:
                return r[0], r[1], self.src_mode
        w1, w2 = self.expert_f32(e)
        return w1, w2, "w4a8"

    def set_expert(self, e, w1, w2, mode="a16"):
        """expert e computes with w1 [n, LAT], w2 [LAT, n] (float; fp16 = the EXL3 decode) in `mode` from now on; n = EI,
        or fewer for a pruned expert (its kept neurons, conv prune 12-20)"""
        n = w1.shape[0]
        assert 0 < n <= self.m.cfg.EI and tuple(w1.shape) == (n, self.m.cfg.LAT) and tuple(w2.shape) == (self.m.cfg.LAT, n), \
            (tuple(w1.shape), tuple(w2.shape))
        assert mode in ("w4a8", "a16", "f32")
        self.over[e] = (w1.to(self.m.dev), w2.to(self.m.dev), mode)

    def set_expert_source(self, fn, mode="a16"):
        """fn(e) → (w1, w2) or None (= the stored expert), called when expert e is computed"""
        assert mode in ("w4a8", "a16", "f32")
        self.src, self.src_mode = fn, mode

    def clear_experts(self):
        self.over, self.src = {}, None

    def free(self):
        self.W, self._raw, self.over, self.src = {}, {}, {}, None
        self.m._layers.pop(self.blk.b, None)


# ====================================================================================================== the model
class Model:
    def __init__(self, ck, dev="cuda", cfg=None, threads=8, **kw):
        self.ck = ck
        self.dev = torch.device(dev)
        self.cfg = cfg or Cfg.from_params(ck.params, **kw)
        c = self.cfg
        self.blocks = []
        for b, (kind, ffn, mi, fi) in enumerate(blocks_of(c.pattern)):
            pmix = f"layers.{mi}."
            pffn = None
            if ffn != "none":   # the FFN's tensors: under its own sublayer (dense) or under the mixer's (MoE)
                pffn = f"layers.{fi}." if ck.has(f"layers.{fi}.ffn_norm.weight") else pmix
            self.blocks.append(Block(b, kind, ffn, mi, fi, pmix, pffn))
        self.moe_blocks = [x.b for x in self.blocks if x.ffn == "moe"]
        self.pool = ThreadPoolExecutor(threads)
        self._layers = {}
        self._top = None
        self.QSCALE = torch.tensor(c.GK ** -0.5, dtype=F32).item()               # FLA's default, fl32(128^-½)
        self.SM_LOG2 = torch.tensor(c.DD ** -0.5 * LOG2E, dtype=F32).item()       # sm_scale · log2 e (the kernel's)
        self.WSCALE = torch.tensor(c.ID ** -0.5 * c.IH ** -0.5, dtype=F32).item()  # the indexer's weights_scale
        self.MWSCALE = (torch.tensor(c.MID ** -0.5 * c.MIH ** -0.5, dtype=F32).item() if c.MIH else None)
        self.RSCALE = torch.tensor(c.RSCALE, dtype=F32).item()
        setup(deterministic=False)

    # ---- loading -----------------------------------------------------------------------------------------------
    def top(self):
        """embedding, final norm, readout factors, head (bf16), read once"""
        if self._top is None:
            g, c = self.ck.get, self.cfg
            t = {"embed": g("tok_embeddings.weight", self.dev), "head": g("output.weight", self.dev),
                 "norm": g("norm.weight", self.dev),
                 "readout": Conn(self.ck, "", self.dev, c.MAX_FORGET, write=False,
                                 read_name="wide_residual_readout.read_logit")}
            assert t["head"].shape == (c.V, c.H) == t["embed"].shape
            self._top = t
        return self._top

    def _lin(self, names):
        """Lin of the row-concatenated weights `names` (no .weight); MXFP8 when they ship qscale_weight (all or none)"""
        g = self.ck.get
        qs = [self.ck.has(n + ".qscale_weight") for n in names]
        assert all(qs) or not any(qs), names
        if all(qs):
            return Lin(torch.cat([dq_qscale(g(n + ".weight", self.dev), g(n + ".qscale_weight", self.dev))
                                  for n in names]), mx=True)
        return Lin(torch.cat([g(n + ".weight", self.dev) for n in names]))

    def _dsa_w(self, a):
        g, i = self.ck.get, a + "indexer."
        return {"qkv": self._lin([a + "wq", a + "wk", a + "wv"]), "wo": self._lin([a + "wo"]),
                "iq": self._lin([i + "wq_b"]), "ikw": self._lin([i + "wk", i + "weights_proj"]),
                "iqn_w": g(i + "q_input_norm.weight", self.dev), "iqn_b": g(i + "q_input_norm.bias", self.dev),
                "ikn_w": g(i + "k_norm.weight", self.dev), "ikn_b": g(i + "k_norm.bias", self.dev)}

    def _moe_w(self, p, shortcut):
        g, d = self.ck.get, self.dev
        W = {"gate": Lin(g(p + "gate.weight", d)), "bias": g(p + "router_biases", d, F32),
             "down": self._lin([p + "routed_expert_down_proj"]), "up": self._lin([p + "routed_expert_up_proj"]),
             "lnorm": g(p + "routed_expert_norm.weight", d), "sh1": self._lin([p + "shared_experts.w1"]),
             "sh2": self._lin([p + "shared_experts.w2"]), "experts": p + "experts."}
        if shortcut:
            W["sc_norm"] = g(p + "shortcut_moe_pre_norm.weight", d)
        else:
            assert not self.ck.has(p + "shortcut_moe_pre_norm.weight"), \
                f"{p}: shortcut weights in the checkpoint but the config has no shortcut (F/mtp.py:61-65)"
        return W

    def _load(self, L):
        blk, g, ck, c, d = L.blk, self.ck.get, self.ck, self.cfg, self.dev
        W = L.W
        if blk.kind == "mtp":
            p = "mtp_layers.0."
            W.update({"lin": self._lin(["mtp_linear"]), "norm_e": g("mtp_norm_e.weight", d),
                      "norm_h": g("mtp_norm_h.weight", d), "norm": g("mtp_norm.weight", d),
                      "attn_norm": g(p + "attention_norm.weight", d), "ffn_norm": g(p + "ffn_norm.weight", d)})
            W.update(self._dsa_w(p + "attention."))
            assert c.mtp_moe, "dense MTP: not implemented"
            W.update(self._moe_w(p, c.mtp_shortcut))
            return
        p = blk.pmix
        W["attn_conn"] = Conn(ck, p + "attention_connection.", d, c.MAX_FORGET)
        W["attn_norm"] = g(p + "attention_norm.weight", d)
        a = p + "attention."
        if blk.kind == "gdp":
            W["qkvz"] = self._lin([a + "wq", a + "wk", a + "wv", a + "wo_gate"])
            W["db"] = self._lin([a + "w_decay", a + "w_beta"])
            W["conv"] = torch.cat([g(a + n + "_conv1d.weight", d) for n in ("q", "k", "v")]).float()
            W["a_log"] = g(a + "decay.A_log", d, F32)
            W["dt_bias"] = g(a + "decay.dt_bias", d, F32)
            W["onorm"] = g(a + "o_norm.weight", d)
            W["wo"] = self._lin([a + "wo"])
        else:
            W.update(self._dsa_w(a))
        if blk.ffn != "none":
            fp = blk.pffn
            W["ffn_conn"] = Conn(ck, fp + "ffn_connection.", d, c.MAX_FORGET)
            W["ffn_norm"] = g(fp + "ffn_norm.weight", d)
            if blk.ffn == "dense":
                W["w1"], W["w2"] = self._lin([fp + "ffn.ffn.w1"]), self._lin([fp + "ffn.ffn.w2"])
            else:
                W.update(self._moe_w(fp, True))
                W["sc_read"] = Conn(ck, fp + "shortcut_moe_", d, c.MAX_FORGET, write=False).read

    def layer(self, b):
        L = self._layers.get(b)
        if L is None:
            L = self._layers[b] = Layer(self, self.blocks[b])
        return L

    def mtp_layer(self):
        L = self._layers.get("mtp")
        if L is None:
            L = self._layers["mtp"] = Layer(self, Block("mtp", "mtp", "moe", None, None, "mtp_layers.0.",
                                                        "mtp_layers.0."))
        return L

    # ---- batch-invariant primitives ----------------------------------------------------------------------------
    def tokmap(self, fn, *xs, chunk=None):
        """fn over fixed-size token chunks (zero-padded): a token's result never depends on the call's other tokens"""
        C = chunk or self.cfg.tok_chunk
        N = xs[0].shape[0]
        outs, single = None, True
        for i in range(0, max(N, 1), C):
            n = min(C, N - i)
            if n <= 0:
                break
            parts = [x[i:i + n] for x in xs]
            if n < C:
                parts = [torch.cat([q, q.new_zeros((C - n,) + tuple(q.shape[1:]))]) for q in parts]
            r = fn(*parts)
            single = not isinstance(r, tuple)
            r = (r,) if single else r
            if outs is None:
                outs = [torch.empty((N,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device) for t in r]
            for o, t in zip(outs, r):
                o[i:i + n] = t[:n]
        if outs is None:
            r = fn(*[x.new_zeros((C,) + tuple(x.shape[1:])) for x in xs])
            single = not isinstance(r, tuple)
            outs = [t[:0] for t in ((r,) if single else r)]
        return outs[0] if single else tuple(outs)

    def lin(self, x, L_):
        """the linear as the official runs it: BF16 GEMM (fp32 sums of exact products) → bf16, or MXFP8 W8A8"""
        wT = L_.wT()

        def f(xc):
            return bf((mx8(xc) if L_.mx else xc.float()) @ wT)
        return self.tokmap(f, x)

    def read(self, S, factors, w, eps=None):
        """the fused read (F/wide_residual.py:59-80, 192-227): mix = Σ_s f_s·x_s in stream order (f_s bf16: exact
        products), RMSNorm of bf16(mix): bf16(x · rsqrt(Σx²/H + eps) · w)"""
        eps = self.cfg.EPS if eps is None else eps
        H = self.cfg.H

        def f(Sc):
            xs = Sc.float()
            mix = factors[0] * xs[:, 0]
            for s in range(1, self.cfg.NS):
                mix = mix + factors[s] * xs[:, s]
            x = bf(mix).float()
            r = torch.rsqrt(x.square().sum(-1, keepdim=True) / H + eps)
            return bf(x * r * w.float())
        return self.tokmap(f, S)

    def rms(self, x, w, eps=None):
        """vLLM RMSNorm (CUDA kernel, the latent and MTP norms): bf16(bf16(x·rsqrt(mean(x²) + eps)) · w)"""
        eps = self.cfg.EPS if eps is None else eps

        def f(xc):
            xf = xc.float()
            r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
            return bf(bf(xf * r).float() * w.float())
        return self.tokmap(f, x)

    def write(self, conn, S, u):
        """x_s' = bf16(fma(u, 2σ(ω_s), fl(x_s · ret_s))) (F/wide_residual.py:177-190); u fp32 [N, H]"""
        out = torch.empty_like(S)
        for s in range(self.cfg.NS):
            out[:, s] = bf(fma32(u, conn.write[s], S[:, s].float() * conn.ret[s]))
        return out

    # ---- the pieces ------------------------------------------------------------------------------------------------
    def embed(self, ids):
        """→ S [N, NS, H] bf16: the embedding in every stream (F/model.py:798, `hidden_states.repeat`)"""
        x = self.top()["embed"][ids.to(self.dev)]
        return x[:, None, :].expand(-1, self.cfg.NS, -1).contiguous()

    def mixer_in(self, L, S):
        return self.read(S, L.W["attn_conn"].read, L.W["attn_norm"])

    def moe_in(self, L, S):
        """the routed path's input: the shortcut read of the streams *before* the mixer (shortcut_moe_pos1) + its norm
        — the tensor the router and the latent down-projection read (F/model.py:439-447, F/moe.py:429-448)"""
        return self.read(S, L.W["sc_read"], L.W["sc_norm"])

    def ffn_in(self, L, S):
        return self.read(S, L.W["ffn_conn"].read, L.W["ffn_norm"])

    def mixer(self, L, a, rows, state=None, taps=None):
        if L.blk.kind == "gdp":
            return self._gdp(L, a, rows, state, taps)
        return self._dsa(L.blk.b, L.W, a, rows, state, taps, self.cfg.IH, self.cfg.ID, self.WSCALE, True)

    def mlp(self, f, w1, w2):
        """dense / shared expert: w1 → clamped ReLU² (bf16) → w2 (BF16 each; MXFP8 W8A8 for a qscale'd checkpoint)"""
        return self.lin(act16(self.lin(f, w1), self.cfg.CLAMP), w2)

    def dense(self, L, f):
        return self.mlp(f, L.W["w1"], L.W["w2"])

    def shared(self, L, f):
        return self.mlp(f, L.W["sh1"], L.W["sh2"])

    def route(self, L, cin):
        """→ (ids int64 [N, K], w fp32 [N, K], logits fp32 [N, E]): fp32 router GEMM (GateLinear force_fp32_compute),
        the fork's _sigmoid_bias_topk_kernel (F/moe.py:50-108): keys = logit + bias (logit space; score space:
        σ(logit) + bias), NaN → +inf, ordered by the fp32 bits with ties to the lower id (the packed int64 key), top K
        in descending order; w = σ(logit) / Σ · routed_scale"""
        c, W = self.cfg, L.W
        gT = W["gate"].wT()
        bias = W["bias"]
        BE = 1 << max(0, (c.E - 1).bit_length())
        low = (BE - 1 - torch.arange(c.E, device=cin.device)).long()

        def f(xc):
            lg = xc.float() @ gT
            keys = lg + bias if c.BIAS_SPACE == "logit" else torch.sigmoid(lg) + bias
            keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys).contiguous()
            bits = keys.view(torch.int32)
            ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long()
            top = (ordered * (1 << 32) + low).topk(c.K, dim=-1).values
            ids = BE - 1 - (top & 0x7FFFFFFF)
            ws = torch.sigmoid(lg.gather(1, ids))
            return ids, ws / ws.sum(-1, keepdim=True) * self.RSCALE, lg
        return self.tokmap(f, cin)

    def latent_down(self, L, cin):
        """the experts' input X: bf16 [N, LAT] (ReplicatedLinear routed_expert_down_proj, BF16)"""
        return self.lin(cin, L.W["down"])

    def emm(self, x, wT):
        """an expert GEMM: x [n, k] fp32 values @ wT [k, m] → fp32, in fixed chunks of exp_chunk rows"""
        return self.tokmap(lambda xc: xc @ wT, x, chunk=self.cfg.exp_chunk)

    def expert(self, L, e, z_rows, mode=None, w=None):
        """expert e on its rows' latent z_rows (bf16 [n, LAT]) → (h fp32 [n, EI] = act(GEMM1), the down input before any
        activation rounding; y fp32 [n, LAT] = GEMM2, before the routing weight). w = (w1, w2) given: those weights
        (mode default a16); else the layer's (override / source / stored MXFP4 in w4a8). Modes: w4a8 = the official
        MXFP8 activations; a16 = the EXL3 runtime's fp16 activations and fp16 weights, fp32 sums; f32 = no activation
        rounding."""
        if w is None:
            w1, w2, m0 = L.weights(e)
        else:
            (w1, w2), m0 = w, "a16"
        mode = mode or m0
        c = self.cfg
        if mode == "w4a8":
            x = mx8(z_rows)
        elif mode == "a16":
            x = z_rows.to(F16).float()
            w1, w2 = w1.to(F16), w2.to(F16)
        else:
            x = z_rows.float()
        g = self.emm(x, w1.float().t())
        h = act32(g, c.CLAMP) if c.expert_act == "fi" else act16(bf(g), c.CLAMP).float()
        h2 = mx8(h) if mode == "w4a8" else h.to(F16).float() if mode == "a16" else h
        return h, self.emm(h2, w2.float().t())

    def experts(self, L, z, ids, w, taps=None):
        """the routed experts on z (bf16 [N, LAT]) → lat bf16 [N, LAT] = bf16(Σ_k w_k·y_k) in slot order, fp32"""
        c = self.cfg
        N = z.shape[0]
        Y = torch.zeros(N, c.K, c.LAT, device=z.device)
        uniq = torch.unique(ids).tolist()
        if L.src is None:
            L.prefetch([e for e in uniq if e not in L.over])
        for e in uniq:
            tok, slot = (ids == e).nonzero(as_tuple=True)
            Y[tok, slot] = self.expert(L, e, z[tok])[1]
        acc = Y[:, 0] * w[:, 0:1]
        for k in range(1, c.K):
            acc = acc + Y[:, k] * w[:, k:k + 1]
        return bf(acc)

    def latent_up(self, L, lat):
        """vLLM RMSNorm over LAT, then routed_expert_up_proj (BF16) → bf16 [N, H]"""
        return self.lin(self.rms(lat, L.W["lnorm"]), L.W["up"])

    def moe(self, L, cin, f, taps=None):
        """→ (routed bf16 [N, H], shared bf16 [N, H]); cin = moe_in (pre-mixer shortcut; MTP: the FFN norm), f = ffn_in"""
        ids, w, lg = self.route(L, cin)
        z = self.latent_down(L, cin)
        lat = self.experts(L, z, ids, w)
        routed = self.latent_up(L, lat)
        shared = self.shared(L, f)
        if taps is not None:
            taps.update({"moe.ids": ids.to(torch.int16), "moe.w": w, "moe.logits": lg, "moe.z": z, "moe.lat": lat,
                         "moe.routed": routed, "moe.shared": shared})
        return routed, shared

    # ---- GDP -------------------------------------------------------------------------------------------------------
    def _gdp(self, L, a, rows, state, D):
        c, W = self.cfg, L.W
        GH, GK, GV, NHH = c.GH, c.GK, c.GV, c.NHH
        nq, nk, nv = GH * GK, GH * NHH * GK, GH * NHH * GV
        nc = nq + nk + nv
        N, dev = a.shape[0], a.device
        qkvz = self.lin(a, W["qkvz"])                               # one merged bf16 GEMM (F/gdp.py:731-745)
        db = self.lin(a, W["db"])                                   # decay | beta logits, bf16 (F/gdp.py:747-753)
        mixed, z = qkvz[:, :nc], qkvz[:, nc:]
        cw = W["conv"]
        u = torch.empty(N, nc, dtype=BF, device=dev)
        key = L.blk.b
        for r in range(rows.n):                                     # causal conv per row: fp32 products, oldest first
            s0, s1 = rows.cu[r], rows.cu[r + 1]
            st = state.get(key, r) if state is not None else None
            hist = st["hist"] if st is not None else torch.zeros(c.CONV - 1, nc, dtype=BF, device=dev)
            T = s1 - s0
            seq = torch.cat([hist, mixed[s0:s1]], 0)
            sf = seq.float()
            acc = sf[0:T] * cw[:, 0]
            for j in range(1, c.CONV):
                acc = acc + sf[j:j + T] * cw[:, j]
            u[s0:s1] = bf(acc / (1.0 + torch.exp(-acc)))            # SiLU → bf16 (causal_conv1d)
            if state is not None:
                state.set(key, r, {"hist": seq[-(c.CONV - 1):].clone(), "S": st["S"] if st is not None else None})

        def pre(uc, dbc):                                           # per token: gates and normalized q, k
            q = uc[:, :nq].reshape(-1, GH, GK).float()
            k = uc[:, nq:nq + nk].reshape(-1, GH, NHH, GK).float()
            v = uc[:, nq + nk:].reshape(-1, GH, NHH, GV).float()
            d, braw = dbc[:, :GH].float(), dbc[:, GH:].reshape(-1, GH, NHH).float()
            g = -torch.exp(W["a_log"]) * Fn.softplus(d + W["dt_bias"])  # compute_log_decay (F/gdp.py:672-681)
            if c.DECAY_LB is not None:
                g = g.clamp_min(c.DECAY_LB)                         # Flash: lower bound −20
            beta = torch.sigmoid(braw)                              # fp32 (F/gdp.py:930-936)
            qn = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) * self.QSCALE
            kn = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            return qn, kn, v, g, beta
        if rows.gdp_pf == "frost":                                  # the fork's Blackwell server prefill (F/gdp.py:705-707)
            def pre_f(uc, dbc):                                     # Frost's l2norm (bf16 inside frost_core), no 128^−½
                q = uc[:, :nq].reshape(-1, GH, GK).float()
                k = uc[:, nq:nq + nk].reshape(-1, GH, NHH, GK).float()
                v = uc[:, nq + nk:].reshape(-1, GH, NHH, GV).float()
                d, braw = dbc[:, :GH].float(), dbc[:, GH:].reshape(-1, GH, NHH).float()
                g = -torch.exp(W["a_log"]) * Fn.softplus(d + W["dt_bias"])
                if c.DECAY_LB is not None:
                    g = g.clamp_min(c.DECAY_LB)
                return (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6),
                        k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6), v, g, torch.sigmoid(braw))
            qn, kn, v, g, beta = self.tokmap(pre_f, u, db)
            o = torch.empty(N, GH, GV, dtype=BF, device=dev)
            for r in range(rows.n):                                 # each row alone, its chunk grid from position 0
                s0, s1 = rows.cu[r], rows.cu[r + 1]
                if s1 == s0:
                    continue
                st = state.get(key, r) if state is not None else None
                S0 = st["S"] if st is not None and st["S"] is not None else torch.zeros(GH, GV, GK, device=dev)
                o[s0:s1], S1 = frost_core(qn[s0:s1], kn[s0:s1], v[s0:s1], beta[s0:s1], g[s0:s1], S0, rows.start[r],
                                            float(self.QSCALE))
                if state is not None:
                    st["S"] = S1
        else:
            qn, kn, v, g, beta = self.tokmap(pre, u, db)
            o = torch.empty(N, GH, GV, dtype=BF, device=dev)
            B0, TW = c.gdp_rows, c.gdp_tchunk
            for g0 in range(0, rows.n, B0):                             # the token recurrence, fixed groups of rows,
                rs = list(range(g0, min(g0 + B0, rows.n)))              # windows of TW steps (memory only: every step
                Tm = max(rows.lens[r] for r in rs)                      # is the same [B0, GH, GV, GK] computation)
                if Tm == 0:
                    continue
                S = torch.zeros(B0, GH, GV, GK, device=dev)
                for i, r in enumerate(rs):
                    st = state.get(key, r) if state is not None else None
                    if st is not None and st["S"] is not None:
                        S[i] = st["S"]
                for t0 in range(0, Tm, TW):
                    Wn = min(TW, Tm - t0)
                    Q = torch.zeros(B0, Wn, GH, GK, device=dev)
                    Kt = torch.zeros(B0, Wn, GH, NHH, GK, device=dev)
                    Vt = torch.zeros(B0, Wn, GH, NHH, GV, device=dev)
                    G = torch.zeros(B0, Wn, GH, device=dev)
                    Bt = torch.zeros(B0, Wn, GH, NHH, device=dev)
                    valid = torch.zeros(B0, Wn, dtype=torch.bool, device=dev)
                    for i, r in enumerate(rs):
                        a0, a1 = rows.cu[r] + t0, min(rows.cu[r + 1], rows.cu[r] + t0 + Wn)
                        n_ = a1 - a0
                        if n_ <= 0:
                            continue
                        Q[i, :n_], Kt[i, :n_], Vt[i, :n_], G[i, :n_], Bt[i, :n_] = qn[a0:a1], kn[a0:a1], v[a0:a1], \
                            g[a0:a1], beta[a0:a1]
                        valid[i, :n_] = True
                    outs = []
                    for t in range(Wn):                                 # (FLA fused_recurrent.py:123-150, per token)
                        St = S * torch.exp(G[:, t]).view(B0, GH, 1, 1)
                        for j in range(NHH):
                            kj = Kt[:, t, :, j]                         # [B0, GH, GK]
                            vj = Vt[:, t, :, j] - (St * kj[:, :, None, :]).sum(-1)
                            vj = vj * Bt[:, t, :, j, None]
                            St = St + vj[..., None] * kj[:, :, None, :]
                        outs.append((St * Q[:, t][:, :, None, :]).sum(-1))
                        S = torch.where(valid[:, t].view(B0, 1, 1, 1), St, S)
                    Ob = bf(torch.stack(outs, 1))                       # [B0, Wn, GH, GV]
                    del Q, Kt, Vt, outs
                    for i, r in enumerate(rs):
                        a0, a1 = rows.cu[r] + t0, min(rows.cu[r + 1], rows.cu[r] + t0 + Wn)
                        if a1 > a0:
                            o[a0:a1] = Ob[i, :a1 - a0]
                if state is not None:
                    for i, r in enumerate(rs):
                        state.get(key, r)["S"] = S[i].clone()

        def post(oc, zc):                                           # gated RMSNorm per head (layernorm_guard.py)
            zf = zc.reshape(-1, GH, GV).float()
            x = oc.float() * (zf * torch.sigmoid(zf))
            rstd = torch.rsqrt(x.square().sum(-1, keepdim=True) / GV + c.EPS)
            return bf(x * rstd * W["onorm"].view(GH, GV).float()).reshape(-1, GH * GV)
        y = self.tokmap(post, o, z)
        if D is not None:
            D["gdp.o"], D["gdp.y"] = o, y
        return self.lin(y, W["wo"])

    # ---- DSA -------------------------------------------------------------------------------------------------------
    def _dsa(self, key, W, a, rows, state, D, IH, ID, WSCALE, kv_fp8):
        c = self.cfg
        DH, DD, TOPK = c.DH, c.DD, c.TOPK
        N, dev = a.shape[0], a.device
        qkv = self.lin(a, W["qkv"])
        q, k, v = qkv[:, :DH * DD].reshape(N, DH, DD), qkv[:, DH * DD:DH * DD + DD], qkv[:, DH * DD + DD:]
        if kv_fp8:                                                  # KV rows FP8 (F/sparse_mqa_fp8_cache.py)
            kq, vq = fp8_deq(k, 128), fp8_deq(v, 128)
        else:
            kq, vq = k.float(), v.float()
        # the indexer only matters past TOPK tokens (before, every earlier token is selected); a chunked row (state)
        # keeps its index keys for the chunks after
        long_rows = any(rows.start[r] + rows.lens[r] > TOPK for r in range(rows.n)) or state is not None
        if long_rows:                                               # the indexer (F/indexer.py:657-704, fused FP8)
            def idx(ac):
                qin = Fn.layer_norm(ac, (c.H,), W["iqn_w"], W["iqn_b"], c.IEPS)   # bf16 in / out
                iq = self._lin_c(qin, W["iq"]).reshape(-1, IH, ID)
                kw = self._lin_c(ac, W["ikw"])
                ik, wts = kw[:, :ID].float(), kw[:, ID:].float()
                mean = ik.mean(-1, keepdim=True)
                var = (ik - mean).square().mean(-1, keepdim=True)
                ikn = bf((ik - mean) * torch.rsqrt(var + c.IEPS) * W["ikn_w"].float() + W["ikn_b"].float())
                k8, sk = fp8_rows(ikn, ID)                          # keys: one scale a token
                q8, sq = fp8_rows(iq, ID)                           # q: one scale a head
                wq = wts * sq.reshape(-1, IH) * WSCALE              # (weight · q_scale) · weights_scale, fp32
                return q8, wq, k8, sk.reshape(-1)
            q8, wq, k8, sk = self.tokmap(idx, a)
        o = torch.empty(N, DH, DD, dtype=BF, device=dev)
        nsel = torch.empty(N, dtype=torch.int32, device=dev)
        for r in range(rows.n):
            s0, s1, p0 = rows.cu[r], rows.cu[r + 1], rows.start[r]
            T = s1 - s0
            if T == 0:
                continue
            st = state.get(key, r) if state is not None else None
            Kc, Vc = kq[s0:s1], vq[s0:s1]
            IK = ISK = None
            if st is not None:
                Kc, Vc = torch.cat([st["k"], Kc]), torch.cat([st["v"], Vc])
            if long_rows:
                IK, ISK = k8[s0:s1], sk[s0:s1]
                if st is not None and st.get("ik") is not None:
                    IK, ISK = torch.cat([st["ik"], IK]), torch.cat([st["isk"], ISK])
            n = Kc.shape[0]
            assert n == p0 + T, (n, p0, T)
            if state is not None:
                state.set(key, r, {"k": Kc, "v": Vc, "ik": IK, "isk": ISK})
            P = torch.arange(p0, p0 + T, device=dev)
            jj = torch.arange(n, device=dev)
            qc = max(1, c.attn_elems // max(1, DH * n))
            for q0 in range(0, T, qc):
                Pq = P[q0:q0 + qc]
                tq = Pq.shape[0]
                mask = jj[None, :] <= Pq[:, None]                   # every earlier token (p + 1 ≤ 2048)
                far = Pq + 1 > TOPK
                if bool(far.any()):                                 # the indexer's top 2048 for the rest
                    l8 = torch.relu(torch.einsum("qhd,nd->qhn", q8[s0 + q0:s0 + q0 + tq], IK))
                    lg = (wq[s0 + q0:s0 + q0 + tq][:, :, None] * l8).sum(1) * ISK[None, :]
                    lg = lg.masked_fill(~mask, float("-inf"))
                    top = torch.sort(lg, dim=-1, descending=True, stable=True).indices[:, :TOPK]
                    sel = torch.zeros(tq, n, dtype=torch.bool, device=dev)
                    sel[torch.arange(tq, device=dev)[:, None], top] = True
                    mask = torch.where(far[:, None], sel, mask)
                s = torch.einsum("qhd,nd->qhn", q[s0 + q0:s0 + q0 + tq].float(), Kc) * self.SM_LOG2
                s = s.masked_fill(~mask[:, None, :], float("-inf"))
                pr = torch.exp2(s - s.amax(-1, keepdim=True))       # base-2 softmax (sparse_mqa_triton.py:40-58)
                o[s0 + q0:s0 + q0 + tq] = bf(torch.einsum("qhn,nd->qhd", bf(pr).float(), Vc) / pr.sum(-1, keepdim=True))
                nsel[s0 + q0:s0 + q0 + tq] = mask.sum(-1).int()
        if D is not None:
            D["dsa.o"], D["idx.nsel"] = o.reshape(N, DH * DD), nsel
        return self.lin(o.reshape(N, DH * DD), W["wo"])

    def _lin_c(self, xc, L_):
        """lin inside a token chunk (already fixed-size)"""
        return bf((mx8(xc) if L_.mx else xc.float()) @ L_.wT())

    # ---- whole blocks ------------------------------------------------------------------------------------------------
    def block(self, L, S, rows, state=None, taps=None):
        """one block: read → mixer → write → (FFN read → dense | MoE → write) — F/model.py:420-679 at TP 1"""
        blk, W = L.blk, L.W
        D = taps
        a = self.mixer_in(L, S)
        cin = self.moe_in(L, S) if blk.ffn == "moe" else None      # the routed path reads S before the mixer
        m = self.mixer(L, a, rows, state, D)
        S = self.write(W["attn_conn"], S, m.float())
        if D is not None:
            D["mix.in"], D["mix.out"] = a, m
        if blk.ffn != "none":
            f = self.ffn_in(L, S)
            if blk.ffn == "dense":
                u = self.dense(L, f).float()
            else:
                routed, shared = self.moe(L, cin, f, D)
                u = routed.float() + shared.float()                # fp32, one rounding in the write
                if D is not None:
                    D["moe.c"] = cin
            S = self.write(W["ffn_conn"], S, u)
            if D is not None:
                D["ffn.in"], D["ffn.out"] = f, bf(u)
        if D is not None:
            D["res"] = S
        return S

    def final(self, S):
        """the final readout + norm (F/model.py:757-760) → bf16 [N, H]"""
        t = self.top()
        return self.read(S, t["readout"].read, t["norm"])

    def logits(self, h, piece=32768):
        """fp32 logits of the bf16 hidden and the bf16 lm_head (head_dtype float32), in vocabulary pieces"""
        W = self.top()["head"]
        V = W.shape[0]
        out = torch.empty(h.shape[0], V, device=h.device)
        for v0 in range(0, V, piece):
            wT = W[v0:v0 + piece].float().t()
            out[:, v0:v0 + piece] = self.tokmap(lambda xc: xc.float() @ wT, h)
        return out

    def forward(self, ids, rows, state=None, taps=None, blocks=None, keep=False, head=True):
        """the whole model over rows (ids [N]) → (hidden bf16 [N, H], logits fp32 [N, V] or None). taps: dict filled
        with "b{b}.<name>"; blocks: the first n (smoke). keep=False frees each layer after its block."""
        S = self.embed(ids)
        if taps is not None:
            taps["embed"] = S[:, 0]
        nb = len(self.blocks) if blocks is None else blocks
        for b in range(nb):
            L = self.layer(b)
            D = {} if taps is not None else None
            S = self.block(L, S, rows, state, D)
            if taps is not None:
                taps.update({f"b{b}.{k}": v for k, v in D.items()})
            if not keep:
                L.free()
        if nb < len(self.blocks):
            return S, None
        h = self.final(S)
        if taps is not None:
            taps["hidden"] = h
        return h, (self.logits(h) if head else None)

    # ---- the MTP drafter (F/mtp.py) ---------------------------------------------------------------------------------
    def mtp(self, L, ids, hprev, rows, state=None, taps=None):
        """one MTP pass (the layer is applied depth times by the caller): ids = the next tokens, hprev = the target's
        final hidden rows (or the previous pass's g) → g bf16 [N, H] (logits: M.logits(g), the target's head).
        Single residual stream, vLLM RMSNorm and fused add + norm (residual rounded first), own DSA + indexer;
        Flash: no shortcut — router and latent down read the post-attention norm (F/mtp.py:167-193)."""
        c, W = self.cfg, L.W
        e = self.top()["embed"][ids.to(self.dev)]
        en, hn = self.rms(e, W["norm_e"]), self.rms(hprev, W["norm_h"])
        u = self.lin(torch.cat([en, hn], -1), W["lin"])             # eagle_linear [e ‖ h] → H (one computation)
        D = taps
        att = self._dsa("mtp", W, self.rms(u, W["attn_norm"]), rows, state, D, c.MIH, c.MID, self.MWSCALE,
                        c.mtp_kv_fp8)
        r = bf(att.float() + u.float())                             # fused add + RMSNorm: the residual rounded first
        nf = self.rms(r, W["ffn_norm"])
        cin = self.rms(u, W["sc_norm"]) if c.mtp_shortcut else nf
        routed, shared = self.moe(L, cin, nf, D)
        ffn = bf(routed.float() + shared.float())
        g = self.rms(bf(ffn.float() + r.float()), W["norm"])
        if D is not None:
            D.update({"u": u, "att": att, "r": r, "moe.c": cin, "ffn.in": nf, "ffn": ffn, "g": g})
        return g


def load(model_dir, dev="cuda", **kw):
    """Ckpt + Model of a checkpoint folder (or a list of folders)"""
    return Model(Ckpt(model_dir), dev=dev, **kw)


if __name__ == "__main__":
    import sys
    ck = Ckpt(sys.argv[1] if len(sys.argv) > 1 else "/models")
    M = Model(ck, dev="cpu")
    c = M.cfg
    kinds = {}
    for blk in M.blocks:
        kinds[(blk.kind, blk.ffn)] = kinds.get((blk.kind, blk.ffn), 0) + 1
    print(f"blocks {len(M.blocks)}: {kinds}; MoE blocks {M.moe_blocks}")
    print(f"H {c.H} · GDP {c.GH}×{c.GK}/{c.GV} lb {c.DECAY_LB} · DSA {c.DH}×{c.DD} idx {c.IH}×{c.ID} top {c.TOPK} · "
          f"E {c.E} top {c.K} lat {c.LAT} hid {c.EI} bias {c.BIAS_SPACE} · dense {c.DI} · MTP shortcut {c.mtp_shortcut}")
    print(f"fp32 constants: QSCALE {M.QSCALE!r} SM_LOG2 {M.SM_LOG2!r} WSCALE {M.WSCALE!r} RSCALE {M.RSCALE!r} "
          f"= {math.ldexp(*math.frexp(M.RSCALE))}")

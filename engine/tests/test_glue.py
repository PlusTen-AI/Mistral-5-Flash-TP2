#!/usr/bin/env python3
"""test_glue.py — kernels/glue relu2c (the dense / shared FFN activation between its two EXL3 linears: y =
bf16(relu2c(x)), x the bf16 output of w1) against the fork's own kernel, one GPU, no checkpoint.

  R  relu2c vs Mistral's Triton _clamped_relu2_kernel (fork mlp.py:17-35 verbatim in fork_dsa.py, launched as its
     _clamped_relu2 does: clamp_scale 16, inv 1/16) on 37 rows × 11,264 columns (a dense w1 output half; row stride
     11,328: ld > n) of N(0, 3²) values with every bf16 class planted in row 0 (±0, subnormals, ±1e-30, ±16, ±1e4,
     ±max, ±inf, NaN) — bitwise: the same expression in the same order (fp32 x · fl(1/c), libdevice tanhf both — CUDA
     tanhf and Triton's tldevice.tanh are __nv_tanhf —, c · t, max(0, ·) NaN kept, the square, one RN rounding to
     bf16); out of place and in place. torch's relu(16·tanh(x/16))² is printed beside it (not judged: torch's tanh is
     its own build's).
  A  r1_apply (the ablit sidecar's rank-1 correction, model/load.h R1) at the four sites' shapes (GDP wo k 1280, DSA wo
     8192, latent up 1536, shared w2 3584 into SF's join row 7168), n 5632: against the fp64 y − c·q·(z·x) (within ½
     bf16 ulp + the fp32 dot's error bound k · 2^-24 · Σ|z x| carried by c·|q| — near-cancelling outputs may sit a few
     ulp from the fp64 value's bf16), batch invariance (row m of M = 37 bitwise its own M = 1 call), columns past n
     untouched; then the call's µs at M 1 / 16 / 8192 (cuda events, the decision numbers of result.md).
  python3 engine/tests/test_glue.py     (dev container, one GPU; ~1 min with the build)"""
import functools
import os
import sys
import time

import torch

print = functools.partial(print, flush=True)  # noqa: A001
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402
import fork_dsa as fk  # noqa: E402

dev = "cuda"
T0 = time.time()
m = ext.load("glue", ["src/kernels/glue/glue.cu", "src/model/patches.cc"],  # (glue.cu P4684: patch::on)
            log=os.environ.get("GLUE_BUILD_LOG"))
print(f"[glue] built ({time.time() - T0:.0f} s)")
torch.manual_seed(0)
M, N, LD = 37, 11264, 11328
C = float(m.c())
assert C == 16.0, C

xb = (torch.randn(M, LD, device=dev) * 3).to(torch.bfloat16)
sp = torch.tensor([0.0, -0.0, 1e-40, -1e-40, 1e-30, -1e-30, 16.0, -16.0, 1e4, -1e4, 3.3895e38, -3.3895e38,
                   float("inf"), float("-inf"), float("nan")], device=dev).to(torch.bfloat16)
xb[0, :sp.numel()] = sp
x = xb[:, :N]  # row stride LD

ref = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
xc = x.contiguous()
fk._clamped_relu2_kernel[((M * N + 1023) // 1024,)](xc, ref, M * N, C, 1.0 / C, BLOCK_SIZE=1024, launch_pdl=False,
                                                    num_warps=4)  # as _clamped_relu2 launches it (pdl off: no effect)
yo = torch.zeros(M, LD, dtype=torch.bfloat16, device=dev)
m.relu2c(x, yo, N)
yi = xb.clone()
m.relu2c(yi, yi, N)
torch.cuda.synchronize()
bad = 0
for tag, y in (("out of place", yo[:, :N]), ("in place", yi[:, :N])):
    nd = int((y.contiguous().view(torch.int16) != ref.view(torch.int16)).sum())
    bad += nd != 0
    print(f"[glue] {'ok  ' if nd == 0 else 'FAIL'} R relu2c {tag}: {M}×{N}, {nd} values differ from the fork's kernel")
pad = bool((yo[:, N:] == 0).all()) and torch.equal(yi[:, N:].view(torch.int16), xb[:, N:].view(torch.int16))
bad += not pad
print(f"[glue] {'ok  ' if pad else 'FAIL'} R columns past n untouched")
h = xc.float()
tr = (torch.relu(C * torch.tanh(h * (1.0 / C))) ** 2).to(torch.bfloat16)
nt = int((tr.view(torch.int16) != ref.view(torch.int16)).sum())
print(f"[glue] info torch relu(16·tanh(x/16))²: {nt} values differ from the fork's kernel (not judged)")
# ---- A: r1_apply
SITES = (("gdp.wo", 1280, 1280, 5632), ("dsa.wo", 8192, 8192, 5632), ("moe.up", 1536, 1536, 5632),
         ("sh.w2", 3584, 3584, 7168))
for tag, K, LDX, LDY in SITES:
    Nn, Mr = 5632, 37
    x = (torch.randn(Mr, LDX, device=dev) * 0.5).to(torch.bfloat16)
    z = torch.randn(K, device=dev); z /= z.norm()
    q = torch.randn(Nn, device=dev); q /= q.norm()
    cc = 0.9
    y0 = (torch.randn(Mr, LDY, device=dev) * 0.05).to(torch.bfloat16)
    y = y0.clone()
    m.r1_apply(x, K, z, q, cc, y, Nn)
    s_ = x[:, :K].double() @ z.double()
    ex = y0[:, :Nn].double() - cc * s_[:, None] * q.double()[None]     # the exact value
    ref_ = ex.to(torch.bfloat16)
    d = (y[:, :Nn].view(torch.int16).int() - ref_.view(torch.int16).int()).abs()
    # bound: ½ ulp of the kernel's bf16 + the fp32 dot's error carried by c·|q| (k · 2^-24 · Σ|z x|) + the fma's
    yk = y[:, :Nn].double()
    hu = torch.ldexp(torch.ones_like(yk), (torch.floor(torch.log2(yk.abs().clamp_min(1e-30))) - 8).int())
    dot_err = K * 2.0 ** -24 * (x[:, :K].double().abs() @ z.double().abs())
    tol = hu + cc * q.double().abs()[None] * dot_err[:, None] + ex.abs() * 2.0 ** -23
    ok = bool(((yk - ex).abs() <= tol).all()) and torch.equal(y[:, Nn:].view(torch.int16), y0[:, Nn:].view(torch.int16))
    y1 = y0[5:6].clone()
    m.r1_apply(x[5:6], K, z, q, cc, y1, Nn)
    inv = torch.equal(y1.view(torch.int16), y[5:6].view(torch.int16))
    bad += not (ok and inv)
    print(f"[glue] {'ok  ' if ok and inv else 'FAIL'} A r1_apply {tag} k {K}: {int((d > 0).sum())} of {Mr * Nn} values "
          f"off the fp64 value's bf16 (max {int(d.max())} ulp; all within ½ ulp + the fp32 dot's bound), "
          f"M 1 = row of M 37 {inv}")
    us = []
    for M_ in (1, 16, 8192):
        xs = (torch.randn(M_, LDX, device=dev) * 0.5).to(torch.bfloat16)
        ys = torch.zeros(M_, LDY, dtype=torch.bfloat16, device=dev)
        reps = 200 if M_ <= 16 else 10
        for _ in range(3):
            m.r1_apply(xs, K, z, q, cc, ys, Nn)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        for _ in range(reps):
            m.r1_apply(xs, K, z, q, cc, ys, Nn)
        e1.record()
        torch.cuda.synchronize()
        us.append(e0.elapsed_time(e1) * 1000 / reps)
    print(f"[glue] time A r1_apply {tag}: M 1 {us[0]:.1f} µs · M 16 {us[1]:.1f} µs · M 8192 {us[2]:.0f} µs")
print(f"[glue] {'FAIL' if bad else 'all ok'} ({time.time() - T0:.0f} s)")
sys.exit(1 if bad else 0)

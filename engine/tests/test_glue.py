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
m = ext.load("glue", ["src/kernels/glue/glue.cu"], log=os.environ.get("GLUE_BUILD_LOG"))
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
print(f"[glue] {'FAIL' if bad else 'all ok'} ({time.time() - T0:.0f} s)")
sys.exit(1 if bad else 0)

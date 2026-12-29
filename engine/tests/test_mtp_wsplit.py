#!/usr/bin/env python3
"""test_mtp_wsplit.py — P3242 mtp_wsplit's arithmetic on one GPU: the drafter sidecar's NVFP4 MTP wq [8192 × 5632] and
wo [5632 × 8192] (random codes / scales at those shapes, the common linear binding tests/bind/tune.cpp, as
test_lin_nvfp4.py):
  bits  the whole Lin's rows == its two row halves' (each built with the whole Lin's split and global scale — the bytes
        of the engine's views: NVFP4 16-row tiles are stored one after another, so rows [0, n/2) are the first n/32
        tiles), bf16 out, at M 1 2 3 4 8 16 32 64
  ms    weights cold (3 copies cycled), M 1 / 4: the whole Lin vs one half (what a rank reads with P3242 on)
  node, dev container:  python3 engine/tests/test_mtp_wsplit.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-tune.log")


def rnd(n, k, gen):
    codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(0x30, 0x41, (n, k // 16), dtype=torch.uint8, generator=gen)
    return codes, s


def main():
    gen = torch.Generator().manual_seed(11)
    bad = []
    for name, n, k in (("wq", 8192, 5632), ("wo", 5632, 8192)):
        c, s = rnd(n, k, gen)
        g = 0.00137
        hw = LM.load_nvfp4(c, s, g, 0)
        split = LM.info(hw)[2]
        h = n // 2
        hh = [LM.load_nvfp4(c[r * h:(r + 1) * h].contiguous(), s[r * h:(r + 1) * h].contiguous(), g, split)
              for r in range(2)]
        print(f"[mtpws] {name} {n}x{k}: split {split}, halves {[LM.info(x)[:4] for x in hh]}")
        x = (torch.randn(64, k, device="cuda") * 0.5).bfloat16().contiguous()
        for M in (1, 2, 3, 4, 8, 16, 32, 64):
            yw = LM.run([hw], x, M, False)[0]
            yh = torch.cat([LM.run([q], x, M, False)[0] for q in hh], 1)
            same = torch.equal(yw.view(torch.int16), yh.view(torch.int16))
            if not same:
                bad.append(f"{name} M {M}")
            print(f"[mtpws] bits {name} M {M}: {'same' if same else 'DIFFER'}")
        torch.cuda.synchronize()
        # cold: 3 copies each (26 MB a whole Lin — past L2 either way)
        cw = [hw] + [LM.load_nvfp4(c, s, g, 0) for _ in range(2)]
        ch = [hh[0]] + [LM.load_nvfp4(c[:h].contiguous(), s[:h].contiguous(), g, split) for _ in range(2)]
        for M in (1, 4):
            tw = LM.bench([[q] for q in cw], x, M, False, 200) * 1e3
            th = LM.bench([[q] for q in ch], x, M, False, 200) * 1e3
            print(f"[mtpws] us {name} M {M}: whole {tw:.1f} · half {th:.1f}")
        for q in cw + ch[1:] + [hh[1]]:
            LM.free_lin(q)
    print("PASS mtp_wsplit bits" if not bad else "FAIL mtp_wsplit bits: " + ", ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

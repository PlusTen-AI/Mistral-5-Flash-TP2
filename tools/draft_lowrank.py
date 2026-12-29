#!/usr/bin/env python3
"""draft_lowrank.py — P3241 mtp_lrhead's files: a rank-R factor of the drafter sidecar's NVFP4 draft head
(`output_draft`, model-drafter-nvfp4.safetensors; w = e2m1 · e4m3 · g, drafter_nvfp4.py's stored form), W ≈ A · B with
A = U·S [V, R], B = Vᵀ [R, 5632] (torch.svd_lowrank of the dequantized fp32 matrix on one GPU, R + 64 columns, 4
power iterations), written as raw bf16 row-major files the engine reads (M5F_DRAFT_LR=<dir>, test hook):
  lr_a.r0.bin  A rows [0, V/2)   (rank 0's vocabulary half)   [V/2][R]
  lr_a.r1.bin  A rows [V/2, V)                                [V/2][R]
  lr_b.bin     B                                              [R][5632]
  lr.json      {"rank": R, "vocab": V, "hidden": 5632, sha256 of each}
The engine scores A · (B · g) only to pick each rank's top candidates; their logits are the NVFP4 head's own rows (the
draft head's exact values for those tokens): the verify is unchanged, so the reply stays plain decoding's.
Also prints the energy kept (Σ S² of the R kept over ‖W‖²) and, on random rows of W used as probes, how often a row's
own token is in the top-K by the factor.
  node, dev container (GPU):  python3 tools/draft_lowrank.py <pack dir> <out dir> [--rank 256]"""
import argparse
import collections
import hashlib
import json
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drafter_nvfp4 import E2M1  # noqa: E402

DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}


def read(path, name):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
        e = h[name]
        a, b = e["data_offsets"]
        fh.seek(8 + n + a)
        buf = bytearray(b - a)  # (read in place: no second copy — the server runs this beside the loaded engine)
        fh.readinto(buf)
    return torch.frombuffer(buf, dtype=DT[e["dtype"]]).reshape(e["shape"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--states", default="", help="comma list of raw bf16 [rows][5632] files of draft-head inputs g "
                    "(M5F_PROF_GDUMP): the factor from their principal directions P (W ≈ (W·P) · Pᵀ) instead of W's SVD")
    ap.add_argument("--holdout", type=int, default=0, help="with --states: every N-th block of 1,024 rows (in the "
                    "files' order) left out of the factor and probed instead (out-of-sample); 0: in-sample probe")
    a = ap.parse_args()
    f = os.path.join(a.pack, "model-drafter-nvfp4.safetensors")
    codes, sc, g = read(f, "output_draft.weight"), read(f, "output_draft.weight_scale"), read(f, "output_draft.weight_scale_2")
    V, H = codes.shape[0], codes.shape[1] * 2
    W = torch.empty(V, H, device="cuda")
    gg = float(g.reshape(-1)[0])
    tab = torch.tensor(E2M1 + tuple(-x for x in E2M1), dtype=torch.float32, device="cuda")
    for r0 in range(0, V, 16384):  # (drafter_nvfp4.dequantize's values, in row chunks on the GPU)
        r1 = min(V, r0 + 16384)
        c = codes[r0:r1].cuda()
        v = torch.stack([c & 15, c >> 4], -1).view(r1 - r0, -1).long()
        W[r0:r1] = tab[v] * sc[r0:r1].cuda().float().repeat_interleave(16, 1) * gg
    del codes, sc, c, v
    torch.cuda.empty_cache()  # (memory only: the chunks' blocks back — server/lrbuild.py runs this beside the engine)
    torch.manual_seed(1)
    R = a.rank
    if a.states:
        def states(f):
            buf = bytearray(os.path.getsize(f))
            with open(f, "rb") as fh:
                fh.readinto(buf)
            return torch.frombuffer(buf, dtype=torch.bfloat16).view(-1, H)
        # (rows picked in bf16, then fp32 — the same values as picking them in fp32, a third of the memory: the server
        # runs this beside the loaded engine)
        G = torch.cat([states(f) for f in a.states.split(",")]).cuda()
        G = G[G.abs().sum(1) > 0]
        Gh = None
        if a.holdout:
            blk = torch.arange(G.shape[0], device="cuda") // 1024
            Gh, G = G[blk % a.holdout == a.holdout - 1].float(), G[blk % a.holdout != a.holdout - 1]
        G = G.float()
        if a.holdout:
            print(f"[lr] states: {G.shape[0]} rows for the factor, {Gh.shape[0]} held out (every {a.holdout}th block "
                  f"of 1,024)", flush=True)
        torch.cuda.empty_cache()  # (memory only)
        C = G.t() @ G / G.shape[0]  # (second moments: the score is linear in g, no centring)
        ev, P = torch.linalg.eigh(C.double())
        P = P[:, -R:].flip(1).float()  # [5632, R], the largest first
        print(f"[lr] states {G.shape[0]} rows · second-moment energy kept {float(ev[-R:].sum() / ev.sum()):.4f}", flush=True)
        A = (W @ P).bfloat16().contiguous()
        B = P.t().bfloat16().contiguous()
        S = torch.ones(R, device="cuda")
        Gp = G if Gh is None else Gh
        Gp = Gp[torch.randperm(Gp.shape[0], device="cuda")[:2048]]
        del G, C  # (memory only: not read again)
        torch.cuda.empty_cache()
        tag = "in-sample" if Gh is None else "held out"
        hit = collections.Counter()
        mass = 0.0
        for c0 in range(0, Gp.shape[0], 512):
            Gt = Gp[c0:c0 + 512]
            sf = Gt @ W.t()
            sl = (Gt.bfloat16().float() @ B.float().t()).bfloat16().float() @ A.float().t()
            for r in range(2):
                lo = r * (V // 2)
                am = sf[:, lo:lo + V // 2].argmax(1)
                for K in (256, 512, 1024):
                    top = sl[:, lo:lo + V // 2].topk(K, dim=1).indices
                    hit[K] += int((top == am[:, None]).any(1).sum())
                    if K == 1024:  # (the engine's kLrK: the half's softmax mass (T 1) the shortlist holds)
                        p = torch.softmax(sf[:, lo:lo + V // 2].double(), 1)
                        mass += float(p.gather(1, top).sum())
        n = 2 * Gp.shape[0]
        for K in (256, 512, 1024):
            print(f"[lr] states probe ({tag}, {Gp.shape[0]} rows × 2 halves): full argmax in the top {K}: "
                  f"{hit[K]}/{n} = {hit[K] / n:.4f}", flush=True)
        print(f"[lr] states probe ({tag}): softmax mass held by the top 1024: {mass / n:.4f}", flush=True)
        del sf, sl, p, top, am, Gt, Gp
        torch.cuda.empty_cache()  # (memory only)
    else:
        U, S, Vt = torch.svd_lowrank(W, q=a.rank + 64, niter=4)
        A = (U[:, :R] * S[:R]).bfloat16().contiguous()
        B = Vt[:, :R].t().bfloat16().contiguous()
    tot = float(sum((W[i:i + 16384].double() ** 2).sum() for i in range(0, V, 16384)))
    if not a.states:
        print(f"[lr] W {V}×{H} · rank {R} · energy kept {float((S[:R].double() ** 2).sum()) / tot:.4f}", flush=True)
    # probes: rows of W itself (a hidden state aligned with token t) — is t in the factor's top-K of its rank half?
    idx = torch.randint(0, V, (512,), device="cuda")
    x = W[idx] / W[idx].norm(dim=1, keepdim=True)
    s = (x.bfloat16().float() @ B.float().t()).bfloat16().float() @ A.float().t()  # [512, V]
    for K in (256, 512, 1024):
        hit = 0
        for r in range(2):
            lo = r * (V // 2)
            top = s[:, lo:lo + V // 2].topk(K, dim=1).indices + lo
            own = (idx >= lo) & (idx < lo + V // 2)
            hit += int(((top == idx[:, None]).any(1) & own).sum())
        print(f"[lr] probe (W rows): own token in its half's top {K}: {hit}/512", flush=True)
    os.makedirs(a.out, exist_ok=True)
    meta = {"rank": R, "vocab": V, "hidden": H}
    for name, t in (("lr_a.r0.bin", A[:V // 2]), ("lr_a.r1.bin", A[V // 2:]), ("lr_b.bin", B)):
        b = t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        with open(os.path.join(a.out, name), "wb") as fh:
            fh.write(b)
        meta[name] = hashlib.sha256(b).hexdigest()
    with open(os.path.join(a.out, "lr.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[lr] wrote {a.out}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()

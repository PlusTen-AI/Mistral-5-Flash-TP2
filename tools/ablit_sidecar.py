#!/usr/bin/env python3
"""ablit_sidecar.py OUT [--ckpt DIR] [--theirs FILE] — make the optional ablit sidecar of this engine
(model-ablit-r1.safetensors + ablit.json) yourself: Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked (their
Curvature-Weighted DWM; "Derisked" is their name) changes 80 BF16 matrices of mistralai/NemoChonk-Flash-422B-A24B-Preview
(blocks 18–49: GDP wo 24, DSA wo 8, routed_expert_up_proj 24, shared_experts.w2 24), each by a rank-1 term
W' = W − c·q·zᵀ. This tool reads only those 80 tensors of their repo by HTTP range reads (3.78 GB), the same 80 of the
original checkpoint (--ckpt: a local copy of mistralai/NemoChonk-Flash-422B-A24B-Preview; without it, range reads from
that repo, another 3.78 GB), and writes per matrix the top singular triple of ΔW = W' − W in FP64 as q (unit, [out]),
z (unit, [in]), c — the engine applies y −= c·q·(z·x) after the linear (model/layer.cc), the FITQ pack untouched.
Checked: their revision and the 9 rewritten shards' LFS sha256 (pinned below), the key list from their bake receipt
(its sha256 from their SHA256SUMS), the base revision; per matrix the residual ΔW + c·q·zᵀ at the level of BF16 rounding
of W' (‖R‖ ≤ 1.5 × the rms of uniform ½-ulp rounding) and σ2/σ1 < 0.2 — else it stops (not a rank-1 edit of this W).
--theirs: their 80 tensors already fetched into one safetensors file (the checkpoint's key names) — no range reads.
Needs python3 with torch + numpy (CPU is enough: ~1 min). HF_TOKEN in the environment is sent if set (public repos:
not needed). Put the two files into the serving folder beside the pack's (tools/tensor_table.py "Ablit sidecar");
the engine then logs "ablit sidecar: 80 rank-1 corrections" at load.
  python3 tools/ablit_sidecar.py /path/out --ckpt /models/NemoChonk-Flash-422B-A24B-Preview"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

import numpy as np
import torch

THEIRS = ("Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked", "8ab2dd9468352d043f3291d3dead4c53643c9bbc")
BASE = ("mistralai/NemoChonk-Flash-422B-A24B-Preview", "418b84aa0a1f4c912fe220f544f515a44b259389")
# (their base is @5941d164: every commit of the base repo since its squash carries the same 13 shard LFS sha256)
LFS_THEIRS = {  # their 9 rewritten shards
    "consolidated-00004-of-00013.safetensors": "5ed40e18d0a1218c7632f5b860d7ba0ac93cc55099daeadb4ad4ed6405d03388",
    "consolidated-00005-of-00013.safetensors": "bb5191f7a33829f41b5b6f76fe6e3dd229f45adf13954fd7cb44c7e7bb0228a2",
    "consolidated-00006-of-00013.safetensors": "261299907a8bc1c578977286aacd2df79c050ca63e885e8726054013dba797b4",
    "consolidated-00007-of-00013.safetensors": "db8baeaf9ab97e4f9e68ff5e89afcbf6b8063cfa0e8b203c38497ef92d4a7ea4",
    "consolidated-00008-of-00013.safetensors": "80fd03b314302c5f8f0f39147b9fdd8e56cb63de3710ea587712b544d39946e8",
    "consolidated-00009-of-00013.safetensors": "a0bb53e7ed769944c35ac37c1675d9239d34e7eeba96c460d0f8833145a430a6",
    "consolidated-00010-of-00013.safetensors": "b4f7b872e49fe411929234c3e0a874de8eaf5f384eabeef11a9e4d7a00bd769c",
    "consolidated-00011-of-00013.safetensors": "95a8f567e123c9d36e376b2edfc633b747c5918e7d923ce29ae107ca26d76083",
    "consolidated-00012-of-00013.safetensors": "70ad85f8f52b31d58210ba6037bb40ec88575d634be4d251788b5f247b58589e",
}
LFS_BASE = {
    "consolidated-00004-of-00013.safetensors": "82bb28084b716142204bcea8345834e0f32d2513c264dc0b8463209bf299d4e3",
    "consolidated-00005-of-00013.safetensors": "b060a2def6d09351e86be4cc6f5d825e10496bbb4bf1e7ca4e0235f1c5ac0ff5",
    "consolidated-00006-of-00013.safetensors": "199e3d71231aed76c3dab089927ace85f574696a0fa648f836f8a67e4622a1b8",
    "consolidated-00007-of-00013.safetensors": "1c51b1da42807a8ec62915c210636e09b2a0a392913455f57cc1cf8aee24f060",
    "consolidated-00008-of-00013.safetensors": "2775c751a9aaeea0150cb5a7033ddd75ebddad097caa0c70fc5d2a9e1c61cbbe",
    "consolidated-00009-of-00013.safetensors": "b18aa5d06a24a7df365d9b957cd93660c840e4cdabeddf1eade75278c38fa99e",
    "consolidated-00010-of-00013.safetensors": "48306818eb55eaaa8b45973f49a178cede8ea132bc85f7820865c8240a89bd33",
    "consolidated-00011-of-00013.safetensors": "b4aa6d438a0a2204f9e8879abab0c584c92dbfe43bbcbf3884378539e1e88788",
    "consolidated-00012-of-00013.safetensors": "7d5a8025d713aa7ebeab3a70b39e5c6c8631a15ec3c766af33daf6e4dee620ce",
}
RECEIPT = "DWM_RECIPE/evidence/bake_verify_receipt.json"
RECEIPT_SHA = "57092cda41af68af1c7e7d28dea8b11a71615bd0748fee94d41ed2a03e687c05"
INDEX = "consolidated.safetensors.index.json"
SHAPES = {"attention.wo.weight": ([5632, 2560], [5632, 8192]), "routed_expert_up_proj.weight": ([5632, 1536],),
          "shared_experts.w2.weight": ([5632, 7168],)}
OUT_FILE, OUT_JSON = "model-ablit-r1.safetensors", "ablit.json"


def hdrs():
    t = os.environ.get("HF_TOKEN")
    return {"Authorization": "Bearer " + t} if t else {}


def get(repo, f, a=None, b=None):
    h = dict(hdrs(), **({"Range": f"bytes={a}-{b}"} if a is not None else {}))
    q = urllib.request.Request(f"https://huggingface.co/{repo[0]}/resolve/{repo[1]}/{f}", headers=h)
    return urllib.request.urlopen(q, timeout=300).read()


def pin(repo, lfs_want):
    q = urllib.request.Request(f"https://huggingface.co/api/models/{repo[0]}/revision/{repo[1]}?blobs=true",
                               headers=hdrs())
    api = json.load(urllib.request.urlopen(q, timeout=120))
    if api.get("sha") != repo[1]:
        sys.exit(f"{repo[0]}@{repo[1]}: resolves to {api.get('sha')}")
    lfs = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in api["siblings"]}
    for f, h in lfs_want.items():
        if lfs.get(f) != h:
            sys.exit(f"{repo[0]} {f}: LFS sha256 {lfs.get(f)}, want {h}")
    print(f"pin ok {repo[0]}@{repo[1][:12]}", flush=True)


class Remote:
    """one repo's tensors by range reads (headers cached)"""

    def __init__(self, repo):
        self.repo, self.wm, self.h = repo, json.loads(get(repo, INDEX))["weight_map"], {}

    def info(self, k):
        f = self.wm[k]
        if f not in self.h:
            n = struct.unpack("<Q", get(self.repo, f, 0, 7))[0]
            self.h[f] = (8 + n, json.loads(get(self.repo, f, 8, 8 + n - 1)))
        base, h = self.h[f]
        return h[k], lambda a, b: get(self.repo, f, base + a, base + b - 1)


class Local:
    """a local safetensors folder (an index) or one file (--theirs)"""

    def __init__(self, path):
        if os.path.isdir(path):
            wm = json.load(open(os.path.join(path, INDEX)))["weight_map"]
            self.files = {k: os.path.join(path, f) for k, f in wm.items()}
        else:
            self.files = None
            self.one = path
        self.h = {}

    def info(self, k):
        f = self.files[k] if self.files is not None else self.one
        if f not in self.h:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.h[f] = (8 + n, json.loads(fh.read(n)))
        base, h = self.h[f]

        def rd(a, b):
            with open(f, "rb") as fh:
                fh.seek(base + a)
                return fh.read(b - a)
        return h[k], rd


def tensor(src, k):
    t, rd = src.info(k)
    if t["dtype"] != "BF16" or t["shape"] not in SHAPES[k.split(".", 2)[2]]:
        sys.exit(f"{k}: {t['dtype']} {t['shape']}")
    a, b = t["data_offsets"]
    u = np.frombuffer(rd(a, b), dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(u.view(np.float32).reshape(t["shape"]).astype(np.float64))


def rank1(D):
    """top singular triple of D (FP64): svd_lowrank (seeded), then power steps on D itself; sign z[argmax |z|] > 0"""
    torch.manual_seed(0)
    U, S, V = torch.svd_lowrank(D, q=6, niter=6)
    u, v = U[:, 0], V[:, 0]
    for _ in range(4):
        v = D.T @ u
        v = v / v.norm()
        u = D @ v
        s = u.norm()
        u = u / s
    q, z = -u, v
    if z[z.abs().argmax()] < 0:
        q, z = -q, -z
    return float(s), q, z, float(S[1])


def half_ulp(x):
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-38)))
    return torch.ldexp(torch.ones_like(x), (e - 8).to(torch.int32))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--ckpt", default="", help="a local copy of the original checkpoint (else range reads)")
    ap.add_argument("--theirs", default="", help="their 80 tensors already fetched (one safetensors file)")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)
    pin(THEIRS, {} if a.theirs else LFS_THEIRS)
    rc_b = get(THEIRS, RECEIPT)
    if hashlib.sha256(rc_b).hexdigest() != RECEIPT_SHA:
        sys.exit(f"{RECEIPT}: sha256 differs from their SHA256SUMS")
    keys = [t["key"] for t in json.loads(rc_b)["per_tensor"]]
    assert len(keys) == 80 == len(set(keys)), len(keys)
    if not a.ckpt:
        pin(BASE, LFS_BASE)
    theirs = Local(a.theirs) if a.theirs else Remote(THEIRS)
    base = Local(a.ckpt) if a.ckpt else Remote(BASE)
    os.makedirs(a.out, exist_ok=True)
    hdr, blobs, off, worst = {}, [], 0, 0.0
    for k in keys:
        W, Wp = tensor(base, k), tensor(theirs, k)
        if W.shape != Wp.shape:
            sys.exit(f"{k}: shapes {tuple(W.shape)} / {tuple(Wp.shape)}")
        D = Wp - W
        c, q, z, s2 = rank1(D)
        R = D + c * torch.outer(q, z)
        res = float(R.norm() / D.norm())
        rne = float((half_ulp(Wp).square().sum() / 3).sqrt() / D.norm())
        print(f"{k:42s} c {c:.5g}  ΔW {float(D.norm() / W.norm()) * 100:.3f} %  residual {res:.4f} (BF16 rounding "
              f"{rne:.4f})  σ2/σ1 {s2 / c:.2e}", flush=True)
        if res > 1.5 * rne or s2 / c > 0.2:
            sys.exit(f"{k}: not a rank-1 edit of this W (is --ckpt the original @{BASE[1][:8]}?)")
        worst = max(worst, res / rne)
        kk = k[:-len(".weight")]
        for leaf, v in (("r1_q", q), ("r1_z", z), ("r1_c", torch.tensor([c], dtype=torch.float64))):
            b = v.to(torch.float32).numpy().astype("<f4").tobytes()
            hdr[f"{kk}.{leaf}"] = {"dtype": "F32", "shape": [v.numel()], "data_offsets": [off, off + len(b)]}
            blobs.append(b)
            off += len(b)
    src = f"{THEIRS[0]}@{THEIRS[1]}"
    hdr["__metadata__"] = {"source": src, "form": "W' = W - c q z^T"}
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    raw = struct.pack("<Q", len(hj)) + hj + b"".join(blobs)
    with open(os.path.join(a.out, OUT_FILE), "wb") as fh:
        fh.write(raw)
    dj = {"format": "rank1", "form": "y -= c * q * (z . x) after the projection (W' = W - c q z^T)", "source": src,
          "base": f"{BASE[0]}@{BASE[1][:8]} (= 5941d164: same shard LFS sha256)", "file": OUT_FILE, "bytes": len(raw),
          "sha256": hashlib.sha256(raw).hexdigest(), "keys": [k[:-len(".weight")] for k in keys]}
    json.dump(dj, open(os.path.join(a.out, OUT_JSON), "w"), indent=1)
    print(f"wrote {OUT_FILE} ({len(raw)} B, sha256 {dj['sha256'][:16]}…) + {OUT_JSON} → {a.out}; worst residual "
          f"{worst:.3f} × BF16 rounding")


if __name__ == "__main__":
    main()

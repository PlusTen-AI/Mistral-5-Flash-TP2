// moe_mx.h — the MTP layer's routed experts as the checkpoint stores them (MXFP4: e2m1 codes + one e8m0 scale a 32-k
// group), for a pack whose MTP layer is kept as stored (finish.py --mtp keep: params.json quantization_config.mtp
// "keep", widths.mtp_experts "mxfp4"). The official arithmetic: the fork's MXFP4 routed experts (F/mxfp4_routed_experts.py,
// FlashInfer's CuTe W4A8 kernel — non-gated, clamped ReLU² limit 16, the routing weight after GEMM2): the latent z →
// MXFP8 (FlashInfer's rule), e2m1 × e4m3 block-scaled MMA, fp32 sums, h → MXFP8, w2, the slots' fp32 sum in slot order
// rounded once to bf16 — common kernels/expert/lat_a8.cuh (Mistral 5 Nano's verified path, model/mtp + kernels/moe) at
// Flash's shape Shape<512, 10, 1536, 3584> (TP2: this rank's half of every expert's 7168 hidden: w1 rows / w2 columns,
// whole 32-groups of h — a rank's h quantization is the unsplit one), CRelu2Fi<16>. Every output a fixed chain:
// deterministic, batch-invariant. Decode / draft rows only (M ≤ 64: the MTP layer runs its MoE on ≤ slots rows; lat_a8's
// prefill tiles not used). The routing and the latent norm are kernels/moe's (moe_route, moe_latent_norm).
// Byte scales (Nano's P1200 compact form not used: the same bits, fewer bytes — not needed for a drafter test).
#pragma once
#include <string>

#include "core/common.h"

namespace PLUS_NS {
class Weights;

// ---- weights: the 512 experts of the MTP layer on this rank (~3.0 GB: 5.85 MB an expert) ----------------------------
struct MoeMx;
MoeMx* moe_mx_alloc();
size_t moe_mx_bytes();  // device bytes of a layer (this rank)
// one expert from this rank's checkpoint bytes (host, row-major): w1 [3584][768] e2m1 pairs (low nibble = even k) + w1
// scales [3584][48] e8m0, w2 [1536][1792] + w2 scales [1536][112] — packed and copied to the device (thread-safe for
// distinct e)
void moe_mx_put(MoeMx* E, int e, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2);
// all 512 of "<prefix>experts.<e>.w1.weight" / ".w1.weight_scale" / ".w2.weight" / ".w2.weight_scale" (tensor table
// keep mode: w1 / w1 scale split d0, w2 / w2 scale split d1) — model/moe_load.cc
MoeMx* moe_mx_upload(const Weights& W, const std::string& prefix);
void moe_mx_free(MoeMx* E);

// ---- scratch for M ≤ max_rows (≤ 64) --------------------------------------------------------------------------------
struct MoeMxScratch;
size_t moe_mx_scratch_bytes(int max_rows);
MoeMxScratch* moe_mx_scratch(int max_rows);
void moe_mx_scratch_free(MoeMxScratch* s);

// z bf16 [M][ldz] (first 1536), ids / w [M][10] (slot order, moe_route's) → this rank's partial routed latent part
// [M][ld] (first 1536) bf16 (one rounding of the fp32 slot-order sum — the step's form before the bf16 all-reduce)
void moe_mx_experts(const MoeMx* E, MoeMxScratch* sc, const bf16* z, int ldz, const int* ids, const float* w, int M,
                    bf16* part, int ld, cudaStream_t s);

}  // namespace PLUS_NS

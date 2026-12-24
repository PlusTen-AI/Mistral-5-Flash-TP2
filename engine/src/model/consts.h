// consts.h — Mistral 5 Flash's part of core/common.h (included at its end, namespace PLUS_NS): params.json's text-model
// numbers the step assembly needs (checked at load: model/load.cc, kernels/* each check their own shapes). Formats (our
// EXL3 pack, docs/model.md "Precision"): every trunk linear (GDP wq / wk / wv / wo_gate / wo, DSA wq / wk / wv / wo,
// indexer wq_b, latent down / up, shared w1 / w2, dense w1 / w2), the routed experts, the head (6 bits), the drafter's
// layer and its head copy (4 bits) EXL3 A16 (bf16 / fp16 activations, fp32 sums); as stored: GDP w_decay / w_beta /
// conv / A_log / dt_bias / o_norm, the indexer's wk / weights_proj / norms, router gate (fp32 GEMM: bf16 MMA with fp32
// sums) + router_biases, every norm, the wide residual's scalars, the embedding, the vision tower; DSA KV and indexer
// keys FP8.
#pragma once

constexpr int kHidden = 5632;                    // dim
constexpr int kVocab = 262144, kVocabHalf = kVocab / 2;  // tekken v15 (1,000 special ids first; the same file as Nano's)
constexpr int kSubLayers = 92;                   // hybrid_layer_pattern's sublayers
constexpr int kBlocks = 52;                      // mixer + at most one FFN (F/common/layer_pattern.py)
constexpr int kGdpLayers = 40, kDsaLayers = 12, kMoeLayers = 36, kDenseLayers = 4;
constexpr int kStreams = 3;                      // residual.wide_residual.num_residuals
constexpr float kNormEps = 1e-5f;                // norm_eps
constexpr float kMaxForget = 0.1f;               // residual.wide_residual.retention.max_forget
constexpr int kBos = 1, kEos = 2, kImgTok = 10;  // <s>, </s>, [IMG]
constexpr int kSharedHidden = 7168;              // moe.expert_hidden_dim (the shared expert's hidden as the routed ones')
constexpr int kDenseHidden = 22528;              // hidden_dim (the dense `-` FFNs)
// params.json hybrid_layer_pattern: M GDP mixer, * DSA mixer, E MoE, - dense FFN
constexpr const char* kPattern =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

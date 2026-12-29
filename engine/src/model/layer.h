// layer.h — the step's activation buffers of Mistral 5 Flash on this rank and their program buffer ids (model.h has the
// forward; layer.cc the op table on core/program; the weights: model/load.h BlockW).
#pragma once
#include "model/model.h"

namespace PLUS_NS {

constexpr int kSfJoin = kHidden + kMoeLatent;  // SF's row (elements) while P4670 moe_join is on: shared ‖ latent partial
// P4870 moe_lat_mix steps (Engine::lat_mix_): a GDP + MoE block's U row = mixer output ‖ the experts' latent partial (its
// all-reduce carries both); SF's row = shared ‖ the latent up (this rank's 2816 columns, −0.0 in the peer's)
constexpr int kUJoin = kHidden + kMoeLatent;
constexpr int kSfUp = 2 * kHidden;
constexpr int kRwp = 96;                        // RWP's row (bytes): ids at 0, weights at 48
constexpr int kFfnHidR = kDenseHidden / 2;      // H1's row: the dense w1 output (the rank's 11264; the shared one 3584)

// [max_rows][…] each (row bytes in the comments); taps-only buffers are made at the first set_taps.
struct Engine::Bufs {
  bf16* S;               // the three residual streams [3][5632] 33 KiB (kernels/wres: in place)
  bf16* E;               // the input embedding 11 KiB (vocab half, then the all-reduce)
  bf16* A;               // the mixer read, normed 11 KiB (every mixer linear's input: EXL3 A16)
  bf16* C;               // the MoE shortcut read, normed 11 KiB (router, latent down)
  bf16* FN;              // the FFN read, normed 11 KiB (dense / shared w1's input)
  bf16* U;               // a mixer's output 11 KiB (after its all-reduce)
  // GDP
  bf16* Y;               // q | k | v | z [15360] (kernels/gdp kGdpYN: the four EXL3 outputs) 30 KiB
  bf16* DB;              // decay | β [80] (the bf16 [w_decay ‖ w_beta])
  bf16* CORE;            // the gated-norm output [1280] (this rank's 20 heads)
  // DSA
  bf16* QKV;             // q 8192 | k 256 | v 256
  bf16* QN;              // the indexer query's LayerNorm₅₆₃₂ 11 KiB
  bf16* IQ;              // indexer q [8][128]
  bf16* KW;              // [wk 128 | weights_proj 8] (bf16 linear)
  uint8_t* Q8;           // indexer q8 [8][128]
  float* WQ;             // indexer head weights [8]
  DsaCand* CAND;         // this rank's lists [2048] 16 KiB
  DsaCand* CAND2;        // both ranks' [2][rows][2048] (a lane's at 2·r0 rows)
  int *IDX, *CNT;        // the merged selection [2048] · its count
  float *PART, *LSE;     // this rank's partial [32][256] fp32 32 KiB · lse [32]
  float *PART2, *LSE2;   // both ranks' [2][8192] · [2][32] (rank order)
  bf16* O;               // the merged attention output [8192] (wo's input)
  // FFN
  bf16* H1;              // dense / shared w1 output, then its clamped ReLU² in place [11264] / [3584]
  bf16* F;               // dense w2 output (after its all-reduce) 11 KiB
  // the MoE's shared w2 output [5632] (after its all-reduce) — P4670 moe_join: [shared 5632 | the experts' latent
  // partial 1536] 14,336 B a row, both all-reduced in one call (the buffer's program rows re-typed per step)
  bf16* SF;
  float* RL;             // router logits [512] fp32
  float* RLT = nullptr;  // P4862: the router's halves' outputs [rows][256] each (decode: this rank's; else both, rows apart)
  int* RID;              // [10] expert ids (slot order)
  float* RW;             // [10] weights
  // the route's rows as the program moves them (SP steps: the route copies its rows here, the experts take every row
  // back into RID / RW — 40-byte rows are not a gather's 16-byte rows): ids [10] | 8 B | w [10] | 8 B = 96 B
  uint8_t* RWP;
  bf16* Z;               // latent [1536]
  bf16* RP;              // this rank's routed partial [1536] (all-reduced in place: the latent)
  bf16* RN;              // RMSNorm₁₅₃₆ of it
  bf16* RT;              // routed [5632] (up_proj)
  // head
  bf16* HN;              // final hidden 11 KiB (readout read + final norm)
  bf16* HR;              // the logit rows' hidden [logit_rows][5632]
  float *LOGH, *LOG;     // [logit_rows][131072] · [logit_rows][262144]
  // taps only (made at the first set_taps)
  bf16* GO = nullptr;    // GDP: the delta rule's output before the gated norm [1280]
  // program buffer ids
  int bS, bE, bA, bC, bFN, bU, bUL, bY, bDB, bCORE, bQKV, bQN, bIQ, bKW, bQ8, bWQ, bCAND, bCAND2, bIDX, bPART, bPART2, bO, bH1,
      bF, bSF, bRL, bRID, bRW, bRWP, bZ, bRP, bRN, bRT, bHN, bHEAD, bKV, bKEYS, bGDP, bHSP;
  // names only (no memory of their own): the side experts' latent partial — P4937's in SF's tail (SFT), P4949's in U's
  // tail / RP's slot (LAT); only those experts and the collectives that carry the partial name them
  int bSFT, bLAT;
};

}  // namespace PLUS_NS

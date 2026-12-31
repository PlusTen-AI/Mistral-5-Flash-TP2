// load.h — Mistral 5 Flash's weights on this rank: the FITQ 2.0 pack (served since 12-24: Mia FITQ2 3.5bpw — an encoded
// matrix `<key>.{streams, s_row, out_signs, sign_in}` in the table, fq3p5 experts, fq5 trunk, fq6 head / indexer wq_b,
// every other tensor as stored, the MTP layer as stored) or our EXL3 pack (docs/model.md "Precision": an encoded matrix is
// `<checkpoint key>.{trellis, suh, svh, mul1}`, the head `output.*`, every other tensor as stored) through the tensor
// table's placement (tools/tensor_table.py, TP2) in the forms the kernels take (docs/model.md "Precision"). The engine
// (model.cc) calls load_model() once at start; everything is allocated there and nothing later (no growth while
// serving). The page cache of the shards is dropped by the caller (weights_done) after its own reads (vision, drafter).
//   EXL3 linears (Exl3Lin, common kernels/exl3 exl3_dense.h — A16: bf16 activations, fp32 sums; each matrix's width as
//     the pack stores it, integer K 4 … 8 — the dense library's): GDP wq / wk / wv / wo_gate (the rank's 20 heads: out
//     halves 2560 / 7680 / 3840 / 1280), wo (its 1280 input columns: a partial); DSA wq / wk / wv (every head: 8192 /
//     256 / 256), wo [5632 ← 8192]; indexer wq_b [1024]; latent down [1536 ← 5632] / up [5632 ← 1536] (replicated);
//     shared w1 (the rank's 3584 rows) / w2 (its 3584 columns); dense w1 (11264 rows) / w2 (11264 columns); the head
//     (6 bits, the rank's 131,072 vocabulary rows, fp32 logits)
//   bf16 linears (Lin, kernels/linear — as stored): GDP [w_decay ‖ w_beta] (the rank's 20 + 60 rows); MoE router gate
//     [512] (fp32 output: lin_forward_f32 — the fork's fp32 GEMM); indexer [wk ‖ weights_proj] [136]
//   GDP core (kernels/gdp gdp_upload): conv filters, −exp(A_log), dt_bias, o_norm — one device block a layer
//   routed experts (kernels/moe moe_upload: EXL3 a width an expert, this rank's halves of the expert hidden)
//   small tensors: norms bf16, router_biases fp32, the wide residual's scalars (Conn)
// Vision: not here (model/vision.h). The drafter: model/mtp.h Mtp::upload (its layer and `output_draft`). Embedding:
// this rank's vocabulary half, bf16 rows.
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/gdp/gdp.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

// One trunk linear of the pack in its form: EXL3 (our packs: Exl3Lin, kernels/exl3) or FITQ 2.0 (the served Mia FITQ2
// pack: FitqLin, kernels/fitq — fq5 trunk, fq6 head / indexer wq_b) — one of the two set (qlin_upload picks it by the
// table's rows). Every call runs in its form's library, with that library's bits (the step kind values are shared).
struct QLin {
  Exl3Lin x;
  FitqLin f;
  bool fitq() const { return f.streams != nullptr; }
  bool empty() const { return !x.trellis && !f.streams; }
  int in() const { return fitq() ? f.in : x.in; }
  int out() const { return fitq() ? f.out : x.out; }
};
void qlinear(const QLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s, void* ws, int ldy = 0);
void qlinear(const QLin& w, int kind, const bf16* x, int M, int ldx, float* y, cudaStream_t s, void* ws, int ldy = 0);
size_t qws_bytes(const QLin& w, int M);
// P1413 fitq_relu2c: y = bf16(relu2c(bf16(x · Wᵀ))) in the FITQ A8 prompt GEMM's store (common fitq_linear_relu2c: the
// same bits as qlinear then glue relu2c) — false = not taken (EXL3, another kind or form, the cache does not take it):
// nothing launched, the caller runs qlinear + relu2c
bool qlinear_relu2c(const QLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, float c, cudaStream_t s, void* ws,
                    int ldy = 0);
// several linears of one form as one launch set (exl3_linear_n / fitq_linear_n: each y bitwise its own call's) — false
// = not taken (mixed forms, or the library declined): the caller runs them one by one
struct QCall {
  const QLin* w;
  const bf16* x;
  int ldx;
  bf16* y;
  int ldy;
};
bool qlinear_n(const QCall* c, int n, int kind, int M, cudaStream_t s, void* ws);
// P4860 (DsaW::split): w (FITQ, rot_out 128) re-laid as its output columns [0, cut) then [cut, out) — load.cc
void fitq_split_cols(const QLin& w, int cut, QLin h[2]);
size_t qws_bytes_n(const QLin* const* w, int n, int M);
// serve.toml server.fitq_act (init, before the engine makes its MoE scratch; kernels/fitq/fitq.cu): "a16" (default: the
// pack's values) · "a8" every FITQ linear (fitq_model().a8) and routed expert (moe_fitq_a8) in A8 · "a8_prefill" the
// prompt chunks' FITQ linears (fitq_model().a8_pf) and, kFitqMoePfA8, routed experts (moe_fitq_a8_prefill) in A8,
// verify / draft / decode A16 — both lossy
void fitq_set_act(const std::string& form);
// a8_prefill: the routed experts' prompt chunks A8 too (the faster of the A8 k_fq8 / A16 k_fpf prompt paths at the
// engine's prefill chunk — results/runs/2026-12-24-fitq/fitqe); else they stay A16 under a8_prefill
constexpr bool kFitqMoePfA8 = true;  // (test_moe_fitq M 8192 rank 0: A8 16.0 vs A16 21.0 ms the call — fitqe u7)
// the device bytes a decode step streams of w (its tiles; the scale and sign vectors are noise)
size_t qlin_stream_bytes(const QLin& w);
const void* qlin_stream(const QLin& w);

// the ablit sidecar's rank-1 correction of one trunk linear (tools/tensor_table.py "Ablit sidecar": ablit.json +
// model-ablit-r1.safetensors beside the pack's hard-linked files — Blackfrost's DWM edit W' = W − c·q·zᵀ of that
// matrix, its rows <key>.r1_q F32 [out] · .r1_z F32 [in] · .r1_c F32 [1]): after the projection y −= c·q·(z·x) on the
// bf16 input x (kernels/glue r1_apply). A row-parallel linear (GDP wo, shared w2) holds z's input half (tp d0: its
// partial's own share — the all-reduce sums the two), a replicated one (DSA wo, latent up) the whole z. Off (q null)
// when the folder has no sidecar: the base forward untouched.
struct R1 {
  const float* q = nullptr;  // device [n] fp32, then z [k] fp32 (one block: load.cc)
  const float* z = nullptr;
  float c = 0.f;
  int k = 0, n = 0;
  bool on() const { return q != nullptr; }
};

// one wide-residual connection's scalars (F/wide_residual.py): the stored logits (fp32, exact from BF16) — what
// kernels/wres wres_step takes (WresRead::rho, WresWrite::omega / kappa: rho(), omega(), kappa()) — and the factors
// made here in fp32 the fork's way (host reference values; the wres kernel makes its own): read f_s = bf16(1 / (1 +
// exp(−ρ_s))) (the bf16 value in fp32), write w_s = 2 · (1 / (1 + exp(−ω_s))), retention r_s = fma(1 / (1 + exp(κ_s)),
// −0.1, 1). One device block [18] = ρ 0–2 ‖ ω 3–5 ‖ κ 6–8 ‖ the factors 9–17 (a reader: ρ only, the rest 0).
struct Conn {
  float logit[9] = {};  // ρ ‖ ω ‖ κ as stored
  float f[9] = {};      // read ‖ write ‖ retention factors
  float* d = nullptr;   // device [18]: logit ‖ f
  const float* rho() const { return d; }
  const float* omega() const { return d + 3; }
  const float* kappa() const { return d + 6; }
};

// the GDP input's buffer columns (kernels/gdp gdp_in: Y = q | k | v | z, DB = decay | β)
constexpr int kGdpYq = 0, kGdpYk = kGdpQ, kGdpYv = kGdpQ + kGdpK, kGdpYz = kGdpQKV;

struct GdpLin {
  QLin wq, wk, wv, wz;     // EXL3 / FITQ out halves → Y columns kGdpYq / kGdpYk / kGdpYv / kGdpYz
  Lin db;                  // bf16 [w_decay ‖ w_beta] [80][5632] → DB (gdp.h kGdpDB)
  Lin dbf;                 // P4827: both ranks' [w_decay ‖ w_beta] [2][80][5632] (db's K splits) → DBF
  QLin wo;                 // [1280 → 5632]: the rank's input columns (a partial)
  // P4861 gdp_owo (loaded while the patch is on at load): the whole wo [2560 → 5632] (both ranks' input halves, the
  // pack's record as stored — Weights::raw); wo is then a view of this rank's half in it (the same bytes as its slice)
  QLin wof;
  R1 wo_r1;                // (ablit sidecar) wo's correction: z's 1280 columns of this rank
  GdpW core;               // kernels/gdp's block (conv taps, A, dt_bias, o_norm)
};
constexpr int kDsaQ = 8192;                   // 32 heads × 256 (q)
constexpr int kQkvN = kDsaQ + 256 + 256;      // QKV row: q 8192 | k 256 | v 256
constexpr int kIqN = 1024, kIkwN = 136;       // indexer q [8][128]; [wk 128 ‖ weights_proj 8]
struct DsaW {
  QLin wq, wk, wv;        // → QKV columns 0 / 8192 / 8448 (every head, replicated)
  QLin wo;                // [8192 → 5632] (replicated: no all-reduce)
  // P4860 dsa_wsplit (FITQ packs): wq and wo stored as two output-column halves one after the other (wq 4096 | 4096 =
  // heads 0–15 | 16–31, wo 2816 | 2816) — the same bytes; wq / wo above then own the device blocks and are never called
  // whole (every call takes the halves: a column's bits are the full call's — fitq_dense.h "Bits"). qh / oh: the views
  bool split = false;
  QLin qh[2], oh[2];
  R1 wo_r1;               // (ablit sidecar) wo's correction (whole z)
  QLin iq;                // indexer wq_b [5632 → 1024] (EXL3 6 bits / FITQ fq6)
  Lin ikw;                // bf16 [wk 128 ‖ weights_proj 8]
  bf16 *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
};
struct MoeW {
  Lin router;              // fp32 output (lin_forward_f32)
  QLin down, up;           // latent down [5632 → 1536], up [1536 → 5632] (replicated)
  // P4862 moe_rsplit (FITQ packs): the router as two Lins of 256 experts (the whole router's K splits: a column's bits
  // are the whole's — kernels/linear "S chosen at upload … never from M", here forced) and the latent down as two
  // column halves (fitq_split_cols); router then empty, down owns the block — every call takes the halves
  bool rsplit = false;
  Lin rh[2];
  QLin dh[2];
  // P4825 pf_router_whole: the whole router's bf16 copy (no 12-bit one: prompt steps only), the same split — rh[h].w are
  // views into it (rows 256·h …: the same bytes lin_make lays out for each half)
  Lin rall;
  // P4870 moe_lat_mix (FITQ packs): the latent up stored as its two output-column halves (fitq_split_cols: 2816 | 2816,
  // the same bytes) — up then owns the block and is never called whole: decode / verify steps with the patch run this
  // rank's half, every other call both (a column's bits are the whole call's). uh: the views
  bool usplit = false;
  QLin uh[2];
  float* bias = nullptr;   // router_biases [512] (logit space: Flash)
  bf16* lnorm = nullptr;   // routed_expert_norm [1536]
  bf16* sc_norm = nullptr; // shortcut_moe_pre_norm [5632] (the trunk's; the MTP has none)
  QLin sh1, sh2;           // shared expert (w1: the rank's 3584 rows, w2: its 3584 columns)
  R1 up_r1, sh2_r1;        // (ablit sidecar) latent up's (whole z) · shared w2's (z's 3584 columns of this rank)
  MoeExperts* ex = nullptr;  // the 512 routed experts (kernels/moe; null when LoadOpts::experts is false)
};
struct DenseW {
  QLin w1, w2;             // w1: the rank's 11264 rows, w2: its 11264 columns
};

// one block (docs/model.md "Block order"): a mixer (GDP or DSA) and at most one FFN (dense or MoE)
struct BlockW {
  int mix = -1, fsub = -1;        // sublayers of hybrid_layer_pattern (fsub −1: no FFN)
  bool dsa = false;
  char ffn = 0;                   // 0 · 'd' dense · 'm' MoE
  int gi = -1, di = -1;           // GDP / DSA layer index (0 … 39 / 0 … 11)
  Conn attn, ffnc;                // the mixer's and the FFN's connections
  Conn sc;                        // MoE: the shortcut's reader (read only)
  bf16 *attn_norm = nullptr, *ffn_norm = nullptr;
  GdpLin g;
  DsaW d;
  DenseW f;
  MoeW m;
};

struct ModelW {
  std::vector<BlockW> blocks;     // 52
  bf16* embed = nullptr;          // [131072][5632]: this rank's vocabulary half (rows rank · 131072 …)
  QLin head;                      // `output` (EXL3 6 bits / FITQ fq6): the same rows, fp32 logits
  bf16* norm = nullptr;           // final norm
  Conn readout;                   // final read (read only)
  size_t bytes = 0;               // device bytes this loader allocated
  std::vector<void*> dev;         // the EXL3 / FITQ parts' device blocks (free_model frees them)
};

// the linears the ablit sidecar corrects on this rank (load_model counts them: 0 without the sidecar)
int r1_count(const ModelW& M);

struct LoadOpts {
  bool experts = true;            // the routed experts (kernels/moe moe_upload; false: tests without them)
};

// One EXL3 linear's slice on this rank (`<key>.trellis / .suh / .svh / .mul1`, the table's split: out → trellis d1 +
// svh d0, in → trellis d0 + suh d0, rep / own: whole): checks the four parts, the local shape against in × out, the
// width (the dense library's integer K 4 … 8: a matrix of another width stops the load naming it) and the mul1
// constant; device memory appended to dev, its bytes added to *bytes. (The drafter's loader uses it too.)
Exl3Lin exl3_upload(const Weights& W, const std::string& key, int in, int out, std::vector<void*>& dev, size_t* bytes);
// One FITQ 2.0 linear's slice on this rank (tools/tensor_table.py FITQ rows `<key>.streams / .s_row / .out_signs /
// .sign_in`, the split: out → streams d1 + s_row d0 + out_signs d0, in → streams d0 + sign_in d0, rep: whole): the code
// from the tile words (fq3p5 / fq5 / fq6), the unit its code's (the table checked every record's), rot_out 1 iff no
// out_signs (the head); the signs made fp16 ±1 here (fitq_signs). Same contract as exl3_upload.
FitqLin fitq_upload(const Weights& W, const std::string& key, int in, int out, std::vector<void*>& dev, size_t* bytes);
// P4861: a row-parallel ("in") FITQ linear's whole record on this rank (in: the whole input; the pack's rows as stored),
// checked against this rank's slice (the slice's bytes at its offset in the whole: else it fails); half: the view of
// this rank's input half in it (streams, σ_in at the rank's offset; s_row / σ_out shared)
FitqLin fitq_upload_whole(const Weights& W, const std::string& key, int in, int out, std::vector<void*>& dev,
                          size_t* bytes, FitqLin* hv);
// the linear in the pack's form: `<key>.streams` in the table → FITQ, else EXL3
QLin qlin_upload(const Weights& W, const std::string& key, int in, int out, std::vector<void*>& dev, size_t* bytes);

ModelW load_model(const Weights& W, const LoadOpts& o);
void free_model(ModelW& M);       // every device allocation of load_model

}  // namespace PLUS_NS

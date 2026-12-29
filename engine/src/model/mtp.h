// mtp.h — the MTP drafter of Mistral 5 Flash on this rank (TP2): the pack's `mtp_*` (docs/model.md "MTP drafter";
// Mistral's vLLM fork @16916ca8 vllm/models/mistral/mistral_large5/nvidia/mtp.py; the reference tools/ref/m5f_ref.py).
// Its drafts only propose — the target verifies (core/spec) — so its formats are ours to pick (the drafter rule: 4 bits);
// the math is the fork's. Starting point: Mistral 5 Nano's drafter (its frame, chain, length rules and caches) with
// every linear the pack's EXL3 and Flash's MoE without the shortcut. One layer (DSA + latent MoE), applied `ndraft`
// times (params.json mtp.depth 3, the card's num_speculative_tokens 3). Per row (its position p = the hidden's
// position), single residual stream, no rope (every linear EXL3 4 bits A16 — common kernels/exl3):
//   e  = embed(x_{p+1})  (an image token: the vision tower's row)          the target's vocabulary-split table
//   u  = mtp_linear([rms(e; norm_e) ‖ rms(h_p; norm_h)])                   → bf16
//   a  = rms(u; attention_norm)
//   att = DSA(a)   own FP8 KV rows (528 B) + own indexer keys (132 B), top 2048, every step writes its row
//   r  = bf16(att + u);  nf = rms(r; ffn_norm)                             (the fused add + norm: the sum rounded first)
//   routed = MoE(nf)  router fp32 (bf16 as stored) → logit + bias top 10 → down → EXL3 experts → [AR] → RMSNorm₁₅₃₆ →
//                     up (kernels/moe) — Flash's MTP has no shortcut: the router and the down read nf (m5f.py mtp(),
//                     params.json mtp without shortcut_moe; F/mtp.py:61-65,178-189)
//   shared = w2 · relu2c(w1 · nf)
//   g  = rms(bf16(bf16(routed + shared) + r); mtp_norm)                    → the next step's h and the logits input
//   logits = head(g)    the drafter's own 4-bit EXL3 copy of the head (`output_draft`, MtpCfg::head) or the target's
//                       6-bit `output` (the fallback when the pack has no copy; fp32 logits either way)
// rms = vLLM's non-fused rms_norm: bf16(bf16(x · rsqrt(mean x² + 1e-5)) · w) (kernels/mtp/mtp_k.h). Indexer
// wk ‖ weights_proj, router, norms as stored.
// A pack whose MTP layer is kept as stored (quant/m5f/convert/finish.py --mtp keep: `mtp_linear.weight` in the table, no
// `mtp_linear.trellis`): the official drafter's forms — every linear above BF16 (common kernels/linear: bf16 MMA, fp32
// sums, bf16 out; wk ‖ wv one Lin), the routed experts MXFP4 W4A8 (kernels/moe/moe_mx.h: Mistral 5 Nano's lat_a8 path
// at Flash's shape); the same steps, caches and rules. Picked at upload from the table, logged.
// The served FITQ pack (Mia FITQ2) holds the layer that way; its drafter sidecar (tools/drafter_nvfp4.py: drafter.json +
// model-drafter-nvfp4.safetensors beside the pack's hard-linked files, tools/tensor_table.py "Drafter sidecar") gives
// those BF16 linears as NVFP4 (modelopt stored form, RTN, lin_make_nvfp4's quantizer) and the draft head `output_draft`
// as NVFP4 from the checkpoint's BF16 head: the same calls on NVFP4 W4A16 Lins (common kernels/linear — bf16
// activations, fp32 sums, × the global scale; the head lin_forward_f32), the experts still MXFP4 W4A8 (Mistral 5 Nano's
// P3320 drafter form, there made at upload).
// h_p is the target's lm_head input of row p: the readout read + final norm (model.md "Wide residual" final).
//
// Chain (the fork's sequential MTP, m5f_ref.py draft_round): step 0 runs over a sequence's new rows (prefill: the
// prompt rows; decode: the rows a round kept) at their target positions — every row writes the drafter's caches (KV
// row, index key); the last row (position q.pos − 1, next token q.last) gives draft 1. Step k ≥ 1 feeds (d_k, g of step
// k − 1) at position q.pos − 1 + k: it writes its own KV row and key there and selects / attends over positions ≤ its
// own (its own indexer query each step — no index sharing). No rollback: rows are addressed by position, and the next
// round's step 0 rewrites positions from q.pos on before any later row reads them. Only each sequence's last step-0
// row runs the rest of the layer (the other rows' outputs are never read; row-wise kernels: the same values).
//
// What the target gives (S3's binding):
//   · h: its final-norm rows of the step that produced them (prefill chunk / verify), bf16 [rows][ldh]: every row of
//     the step, not only the logit rows.
//   · per sequence the new rows (MtpRows): slot, first position, count, first row in h (rows consecutive), the next
//     tokens, and the image rows of next tokens that are image tokens (a step's rows: the all-reduced embedding rows on
//     rank 0; a held row: the tower's staging row on rank 1, a zero row on rank 0). After a prefill chunk: feed() (caches
//     only; the prompt's last row, whose next token is the first sampled one, is held — its hidden copied — until the
//     sequence's first draft()). After a round (SpecTarget commit → draft): draft() with the kept rows of the verify
//     (pos0 = p0, n = keep, row = the sequence's first verify row, next = the verified tokens after each kept row but
//     the last: ids[row + 1 … row + keep − 1]; the last row's next token is q.last). n = 0: the held row (the first
//     draft after the prompt). A copy round's commit is the same.
//   · the shared pieces (MtpShared): this rank's tok_embeddings rows (vocabulary half), the target's lm_head half, the
//     PComm, the stream. Caches: declare() before Caches::ready, bind() after; reset(slot) when the slot starts over
//     (with Caches::reset), reset(slot, q) when it takes over another slot's checkpoint at q (Caches::ckpt_share),
//     rewind(slot, q) after a prefix-checkpoint restore. The target's Caches::reserve covers the rows: step 0 writes
//     positions < q.pos (reserved by the step that made them); the chain writes q.pos … q.pos + ndraft − 2, past the
//     verify's reservation — inside the Caches slack (≥ ndraft − 1 positions: Caches(…, slack, …); the constructor's
//     MtpCfg::slack is checked). A sequence whose chain would pass max_pos drafts none (its step-0 rows still written).
//   · core/spec's Spec built with ndraft ≥ MtpCfg::ndraft; SpecTarget::lengths = this drafter's lengths() (the round's
//     verify lengths: model/mtp_len.h).
// What it gives core/spec: q.drafts, q.qp (each draft's own q probability; greedy: its argmax's probability at
// temperature 1 — always, the length rule's input; q.conf empty); temp > 0: the drafts drawn from the draft logits with
// the sequence's temp / top_k / top_p / min_p (sample_rows, seed q.seed, counter = position | nonce << 32 — a per-slot
// draw count ≥ 1), spec.qd[slot] = {prob, t, tp, mp, tk}, spec.qs[slot] = those fp32 logit rows (full vocabulary).
// Draft counts (CLAUDE.md §4 drafter rule, 12-13): P684 spec_adapt (+ P809 spec_greedy: one rule for every temperature) —
// in calls of ≤ spec.rule.solo sequences the chain stops by SpecRule (core/spec.h); larger calls and a sequence's first
// drafts after its prompt draft the whole chain when a cost table is set (set_cost: the verify lengths then come from
// lengths(), the round's real row cost), else rule.fixed — with the table and P3006 mtp_len_cut (not a first draft after
// a prompt) step by step instead: chain step k only while lengths() could verify some sequence's draft k + 1 (the same
// lengths, the steps no round verifies not drawn). Every rank makes the same drafts (same logits rows after the
// gather, same host decisions).
//
// TP2 (tools/tensor_table.py): mtp_linear by input columns — rank 0 the e half, rank 1 the h half → bf16 partials
// all-reduced (the fork's RowParallel input_is_parallel); the embedding vocab half → all-reduce (exact); DSA weights,
// indexer, norms, router, latent down / up replicated; KV rows and keys split by position (kernels/dsa: 256-token pages,
// candidates all-gathered + idx_merge, the attention partials all-gathered + dsa_merge); experts by their hidden →
// the latent partial and the shared expert's partial (w1 rows / w2 columns) in ONE bf16 all-reduce of [1536 ‖ 5632] a
// row (elementwise: the same sums as two); lm_head vocab half → the fp32 logit rows all-gathered.
// Collectives a step (both ranks in the same order): embed AR, u AR, [candidates AG], partials AG, MoE AR, logits AG
// ([…]: a row past 2048 positions). feed(): embed AR, u AR.
#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/weights.h"
#include "kernels/exl3/exl3_dense.h"
#include "model/load.h"  // QLin
#include "kernels/linear/linear.h"
#include "model/mtp_len.h"

namespace PLUS_NS {

constexpr int kMtpHidden = kHidden;  // dim (5632)
constexpr int kMtpTrainedDraft = 3;  // params.json mtp.depth (the chain it was trained to; the card's
                                     // num_speculative_tokens 3)
constexpr int kMtpMaxDraft = 6;  // chain steps at most: the layer applied past its trained depth (the fork's own
                                 // recursion, its warning "may result in lower acceptance") — each round's count is
                                 // the stopping rules' (P684 / P809 one sequence, P3006 + lengths() more), so a
                                 // draft 4 … 6 is drawn only when the drafts before it are confident (model.h kMtpDrafts)
constexpr int kMtpMaxRows = 128;  // step-0 rows of one draft call at most (Σ kept rows: a round's ≤ 4 a sequence, a
                                  // copy round's ≤ 16 — the GDP records)

enum MtpHead : int {
  kMtpHeadTarget = 0,  // the target's head half (`output`, EXL3 6 bits, fp32 logits)
  kMtpHeadDraft = 1,   // the pack's draft-only 4-bit copy (`output_draft`, EXL3 4 bits on the head's Hessian — the
                       // converter's draft_head_copy; ≈ 0.34 GiB a rank) — or the drafter sidecar's NVFP4 copy of the
                       // checkpoint's BF16 head (`output_draft.weight`, ≈ 0.39 GiB a rank)
};

struct MtpCfg {
  int rank = 0, tp = 2;        // this rank of the pair
  int slots = 16;              // sequence slots (the target's); ≤ 64
  long max_pos = 1 << 20;      // positions a slot holds (the target's context)
  long slack = 256;            // the target Caches' slack positions (≥ ndraft − 1: the chain's rows past q.pos − 1)
  int ndraft = kMtpMaxDraft;   // chain steps (≤ kMtpMaxDraft); Spec's ndraft ≥ it (buffers; set_chain caps the chain)
  int max_rows = kMtpMaxRows;  // step-0 rows a draft() call at most
  int feed_rows = 1024;        // feed(): rows a pass (longer calls run in passes; rows are independent)
  int head = kMtpHeadDraft;    // draft logits (no `output_draft` in the pack: the target's head, logged)
  bool t_all = false;          // tests: upload both heads
  bool graphs = true;          // draft(): one CUDA graph per shape (GraphCache)
  size_t graph_cap = 64;       // graphs kept (least recently used out)
};

// What the target lends (owned by the model; valid while the drafter lives).
struct MtpShared {
  const bf16* embed = nullptr;        // this rank's tok_embeddings rows [vocab_rows][5632] bf16
  int vocab_off = 0, vocab_rows = 0;  // first id of those rows, how many (131,072)
  int vocab = 262144;                 // full vocabulary (logit rows after the gather)
  const QLin* head = nullptr;         // this rank's head half (`output` EXL3 6 bits / FITQ fq6, rows vocab_off …; fp32
                                      // logits)
  PComm* comm = nullptr;              // collectives (rank / world from MtpCfg; a one-GPU stand-in in tests)
  cudaStream_t s = nullptr;           // the stream every call runs on (the target's main stream)
};

// One sequence's new rows: positions pos0 … pos0 + n − 1, their hidden at h rows row … row + n − 1.
// next: the token after each row (host). feed(): n tokens, the last may be −1 (not known yet: that row is held);
// draft(): n − 1 tokens (the last row's is q.last), or n = 0 (the held row). e (rank 0, optional: empty = none): per
// row the device bf16 [5632] row that replaces the lookup of next[i] (an image token's vision row) or null.
struct MtpRows {
  int slot = 0, pos0 = 0, n = 0, row = 0;
  std::vector<int> next;
  std::vector<const bf16*> e;
};

class Mtp {
 public:
  Mtp(const MtpCfg& c, const MtpShared& sh);
  ~Mtp();
  Mtp(const Mtp&) = delete;
  Mtp& operator=(const Mtp&) = delete;

  // ---- load ------------------------------------------------------------------------------------------------------
  // the drafter's cache kinds (before Caches::ready): KV rows (528 B a token) and index keys (8448 B a 64-token block),
  // both split by position as the target's DSA layers; the selection and attention workspaces
  void declare(Caches& c);
  // `mtp_*` (+ the pack's `output_draft`): everything the drafter reads, its own — the target's loader does not read
  // the MTP layer; its routed experts through kernels/moe moe_upload; its EXL3 workspace sized here for its calls
  void upload(const Weights& W);
  void bind(const Caches& c);  // after Caches::ready: the cache views
  size_t weight_bytes() const;  // device bytes of the drafter's own weights (+ head copy)
  size_t work_bytes() const;    // its activation / logit buffers (+ graphs: not counted)

  // ---- per step ------------------------------------------------------------------------------------------------
  // After a prefill chunk (same stream, before h is overwritten): the drafter's caches for these rows. prefill: the
  // target step's kind (true: a prompt chunk — the prefill GEMM kind).
  void feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill = true);
  // The drafts of every sequence at its anchor (q.last at q.pos): step 0 over rows[b] (or its held row), then the
  // chain. Writes q.drafts, q.qp (q.conf cleared) and, temp > 0, spec.qd / spec.qs. seqs[b] ↔ rows[b] (same slot).
  // ke > 0: the whole chain to ke drafts for every sequence (a test's count).
  void draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows, Spec& spec,
             int ke = 0);
  // SpecTarget::lengths: the verify lengths of the round (model/mtp_len.h) from the sequences' drafts, q.qp, caps
  std::vector<int> lengths(const std::vector<SpecSeq*>& seqs) const;
  // the cost model of lengths() and of whole chains in calls of more than rule.solo sequences (MODEL: S5's table)
  void set_cost(const MtpCost& c);
  // the chain's most drafts a round from now on (draft_init's depth; 1 … MtpCfg::ndraft, 0 = ndraft): every rule's
  // ceiling — a smaller one is the same drafter with its later steps never drawn (the drafts it keeps are the same)
  void set_chain(int n);
  // draft() calls that drafted and the steps they drew (step 0 + chain steps) since the last reset
  void counts(long* calls, long* steps, bool reset);
  // the slot starts over (with Caches::reset): held row dropped, draw nonce back to 0, positions forgotten — or, q > 0,
  // takes over another slot's checkpoint at q (Caches::ckpt_share)
  void reset(int slot, long q = 0);
  // a prefix checkpoint restored the slot to history q: the drafter's rows ≥ q are gone (a held row is dropped)
  void rewind(int slot, long q);
  // server.checkpoint_resend (Engine::last_load): the slot's prompt row at pos held again with hidden h (device bf16
  // [5632]) — as feed() leaves a prompt's last row whose next token is not known yet
  void hold(int slot, long pos, const bf16* h);
  // the draft graphs (nothing in flight): keep_pinned false every one destroyed, true all but the warm-up's (pin_graphs)
  void drop_graphs(bool keep_pinned = false);
  void pin_graphs();            // the draft graphs held now: the warm-up set drop_graphs(true) keeps
  size_t graphs_held() const;   // draft graphs held
  size_t graph_cap() const;     // … at most (MtpCfg::graph_cap)
  // P3241 mtp_lrhead's factor (tools/draft_lowrank.py's files in dir: lr_b.bin, lr_a.r<rank>.bin): commit false — the
  // files' sizes checked only, true — read and attached (draft graphs captured before it: drop them). → "" or why not
  std::string lr_load(const std::string& dir, bool commit);
  bool lr_on() const;  // a factor attached

  // ---- tests -----------------------------------------------------------------------------------------------------
  // The last draft() call's device buffers, step k < ndraft: logits [B][vocab] fp32, and [B][5632] bf16 u, att (the
  // DSA output after wo), r, g
  const float* t_logits(int k) const;
  const bf16* t_u(int k) const;
  const bf16* t_att(int k) const;
  const bf16* t_r(int k) const;
  const bf16* t_g(int k) const;
  void t_eager(bool on);  // force eager draft() (no graph) — the pair test drives two ranks on one GPU
  void t_head(int head);  // switch the draft head (kMtpHeadDraft needs the copy: MtpCfg::head or t_all at upload)
  double t_last_ms() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

// P3241's draft states for its factor (test-only M5F_PROF_GDUMP's ring — server/lrbuild.py sets it at run time): prefix
// non-empty — the draft head's inputs from now on into a ring of cap rows (cap ≤ 0: as before), appended to
// <prefix>.r<rank>.bin as M5F_PROF_GDUMP does; "" — off: the ring's rows not yet written appended, the ring freed (draft graphs captured meanwhile hold its
// kernel: drop them). mtp_gdump_rows: rows in the ring (≤ cap; synchronizes the device)
void mtp_gdump(const std::string& prefix, int cap);
long mtp_gdump_rows();

}  // namespace PLUS_NS

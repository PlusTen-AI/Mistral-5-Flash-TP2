// mtp.cc — the MTP drafter (contract and math: mtp.h; docs/model.md "MTP drafter").
//
// One draft() call = one stream-ordered program, captured as one CUDA graph per shape (GraphCache: first sight eager,
// then captured, then replayed; the call's host inputs go up first as one pinned copy, StepInputs):
//   front  (M step-0 rows) embed (vocab half; image rows on rank 0) → AR → rank 0 rms(e; norm_e) | rank 1 rms(h; norm_h)
//          → mtp_linear (the rank's half of [e ‖ h]: an input split, a partial) → AR → u → rms(attention_norm) → a →
//          wk, wv → dsa_kv_store · indexer [wk ‖ weights_proj] (bf16) → idx_kstore
//   layer  (B rows: step 0's last rows / a chain step's) wq · dsa_qnorm → wq_b → idx_query →
//          [idx_select → candidates AG] → idx_merge → dsa_attn → partials AG → dsa_merge → wo → att · r = bf16(att + u),
//          nf = rms(r; ffn_norm) → router (fp32) → moe_route → down → EXL3 experts (latent partials [B][1536]) ‖ shared
//          w1 → relu2c → w2 (partials [B][5632] behind them) → ONE AR of the B·7168 values → latent norm → up →
//          g = rms(bf16(bf16(routed + shared) + r); mtp_norm) → head (the 4-bit copy / the target's) → logits AG →
//          sample_rows (+ greedy_conf_rows)
//   chain  (B rows, k = 1 … ndraft − 1) embed(d_k) → AR → rank 0 rms(e) | rank 1 rms(g_{k−1}; norm_h) → mtp_linear → AR
//          → u → a → the row's KV / key at q.pos − 1 + k → layer
// Every linear is the pack's EXL3 (4 bits; common kernels/exl3, the drafter's own workspace on the target's stream):
// feed() runs the front alone with the prompt chunk's kind (kExl3Prefill) or the decode kind, in passes of
// MtpCfg::feed_rows rows; draft() the decode kind. (Nano's P3320 NVFP4 copies are gone: the pack's layer is already
// 4-bit.) A pack with the layer as stored (--mtp keep, mtp.h): the same calls on the BF16 Lins (lx / kvx) and the MXFP4
// experts (moe_mx_experts) — or, with the drafter sidecar (tools/drafter_nvfp4.py: the FITQ pack's folder + NVFP4 copies
// of those linears and of the head, mtp.h), the same calls on NVFP4 W4A16 Lins (common kernels/linear: every M, the
// draft head lin_forward_f32).
// P684 spec_adapt (core/spec.h SpecRule, + P809 spec_greedy): step 0 and each chain step as their own pieces (graphs),
// each piece's drafts and q probabilities read back, the next chain step run only while some sequence's stopping rule
// continues; each sequence keeps the drafts its rule reached (the same draws, counters and kernels as the whole chain:
// a kept draft is bitwise the whole chain's). The pieces run in calls of ≤ rule.solo sequences that are not a first
// draft after a prompt; other calls draft the whole chain — to ndraft with a cost table (set_cost: the round's lengths
// are then lengths()'), else to rule.fixed.
// P3006 mtp_len_cut (with a cost table): those other calls (not a first draft after a prompt) in the same pieces, chain
// step k drawn only while lengths() could verify some sequence's draft k + 1 (model/mtp_len.h mtp_len_more, from the
// drafts' q probabilities so far): every verify length and draft as the whole chain's — a step no round verifies (c 4:
// the third draft in most rounds, ~1.9 ms) is not drawn; the cost a round, one read-back a drawn step.
#include "model/mtp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/names.h"
#include "core/stage.h"
#include "core/step.h"
#include "kernels/dsa/dsa.h"
#include "kernels/dsk/dsk.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_mx.h"
#include "kernels/mtp/mtp_k.h"
#include "kernels/sample/sample.h"
#include "model/load.h"  // exl3_upload
#include "model/patches.h"

namespace PLUS_NS {

namespace {

constexpr int kH = kMtpHidden;
constexpr int kQ = kDsaHeads * kDsaDim;              // 8192: q (32 heads × 256), the attention output
constexpr int kIq = kIdxHeads * kIdxDim;             // 1024: indexer wq_b
constexpr int kKw = kIdxDim + kIdxHeads;             // 136: indexer [wk ‖ weights_proj]
constexpr int kSh = kSharedHidden / 2;               // 3584: shared expert hidden a rank
constexpr int kMb = kMoeLatent + kH;                 // 7168: a row's values in the one MoE all-reduce (latent + shared)
constexpr float kEps = 1e-5f;                        // norm_eps
constexpr int kKeyBlock = 64 * kIdxKeyRow;           // 8448: 64 index keys (codes in MMA order, then 64 fp32 scales)
const std::string kP = "mtp_layers.0.";
#define MTP_CHK(s, what) chk_stage(s, what, 7168 + __LINE__)

template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
template <typename T>
T* up(const std::vector<T>& v) {
  T* d = dmalloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
bf16* up_bf16(const Weights& W, const std::string& n, size_t len) {
  const auto& ti = W.info(n);
  auto b = W.slice(n);
  if (ti.dtype != "BF16" || b.size() != len * 2)
    qlog::fail("mtp", "%s: %s %zu B (bf16 × %zu expected)", n.c_str(), ti.dtype.c_str(), b.size(), len);
  return reinterpret_cast<bf16*>(up(b));
}

// device inputs of a call (StepInputs block order)
enum { I_IDS, I_POS, I_RSLOT, I_HP, I_EP, I_SEQ, I_LROW, I_LSLOT, I_CPOS, I_TEMP, I_TOPK, I_TOPP, I_MINP, I_SEED, I_CTR, I_N };

}  // namespace

struct Mtp::Impl {
  MtpCfg c;
  MtpShared sh;
  int V = 0, VH = 0, S = 0, ND = 0, FR = 0, R = 0;
  int NC = 0;  // the chain's most drafts a round (set_chain; ≤ ND — ND sizes the buffers and the position checks)
  long n_calls = 0, n_steps = 0;  // draft() calls that drafted, and the steps they drew (step 0 + chain steps; counts())

  // ---- weights (this rank; all owned) ----
  QLin lin, wq, wk, wv, wo, iq, sh1, sh2, down, upl, hd;  // EXL3 4 bits (lin: the rank's input half; hd: output_draft)
  std::vector<void*> xdev;                                  // their device blocks
  Lin ikw, router;                                          // bf16 as stored (router: fp32 out)
  // a pack with the MTP layer kept as stored (finish.py --mtp keep): its linears BF16 (kv = wk ‖ wv along N) and its
  // experts MXFP4 W4A8 — the official drafter's forms (the EXL3 members above then empty, except hd)
  bool keep = false;
  Lin blin, bwq, bkv, bwo, biq, bsh1, bsh2, bdown, bupl;  // BF16 as stored, or NVFP4 (the drafter sidecar: nv4)
  bool nv4 = false;
  // P3242 mtp_wsplit: bwq / bwo's output-row halves as views of the whole Lins (NVFP4: rows [0, n/2) are the first n/32
  // 16-row tiles — the same bytes, split and global scale), and this rank's half outputs before their row gathers
  Lin hq[2], ho[2];
  bool hv = false;
  bf16 *QH = nullptr, *OH = nullptr;  // [S][4096], [S][2816]
  // P3271 mtp_mx8: the same linears as MXFP8 W8A16 (quantized at load from the pack's BF16 records — kernels/mtp
  // mx8_quant), in blin … bupl's order, and mwq / mwo's output-row halves (P3242's views of the MXFP8 layout: rows
  // [0, n/2) are the first n/32 16-row tiles)
  Lin mlin, mwq, mkv, mwo, miq, msh1, msh2, mdown, mupl, mhq[2], mho[2];
  bool mhv = false;
  bool mx() const { return mlin.w && (patch::on(patch::mtp_mx8) || !blin.w); }  // (no NVFP4 copies: MXFP8 always)
  const Lin& sel(const Lin& b) const {  // b (an NVFP4 / BF16 member above) or, P3271, its MXFP8 copy
    if (!mx()) return b;
    const Lin* nv[9] = {&blin, &bwq, &bkv, &bwo, &biq, &bsh1, &bsh2, &bdown, &bupl};
    const Lin* m8[9] = {&mlin, &mwq, &mkv, &mwo, &miq, &msh1, &msh2, &mdown, &mupl};
    for (int i = 0; i < 9; i++)
      if (&b == nv[i]) return *m8[i];
    return b;
  }
  const Lin& qh(int r) const { return mx() ? mhq[r] : hq[r]; }
  const Lin& oh(int r) const { return mx() ? mho[r] : ho[r]; }
  bool wsp() const { return (mx() ? mhv : hv) && patch::on(patch::mtp_wsplit); }
  // P3272 mtp_fq6rr: the target head's code bytes as a row-major copy (common fitq_rows_make, [VH][5632]) and the draft
  // rows rotated for it (fitq_rotate, [S][5632] fp16)
  uint8_t* hrows = nullptr;
  half* XH = nullptr;
  Lin hdn;  // the drafter sidecar's NVFP4 draft head (`output_draft.weight`, this rank's vocabulary half; fp32 logits)
  // P3241 mtp_lrhead: the head's rank-R factor (tools/draft_lowrank.py; M5F_DRAFT_LR=<dir>): lrb [R][5632], lra this
  // rank's [VH][R] (bf16 Lins); per step u = bf16(lrb · g), scores = lra · u, the top kLrK of this rank's part, their
  // logits from hdn's rows (lr_rerank), every other logit −inf
  Lin lra, lrb, lra4;  // (lra4: P3262 mtp_lr4's NVFP4 copy of lra)
  bool lr_have = false;  // (a factor attached: lra4 alone when P3262 was on at attach — lr_load)
  float* SCR = nullptr;
  int* LRI = nullptr;
  bf16* UB = nullptr;
  // P3244 mtp_lrcomp: the shortlist's logits in its order [S][kLrK] (LRV), both ranks' lists and logits after their
  // row gather [S][2][kLrK] (CGI, CGV) — lr_expand writes the full logit rows from them
  float *LRV = nullptr, *CGV = nullptr;
  int* CGI = nullptr;
  static constexpr int kLrK = 1024;
  MoeMx* exm = nullptr;
  MoeMxScratch* mxsc = nullptr;
  bf16 *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
  bf16 *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr, *lnorm = nullptr;
  float* rbias = nullptr;
  MoeExperts* ex = nullptr;
  int head = kMtpHeadTarget;
  size_t wbytes = 0;

  // ---- caches ----
  int k_kv = -1, k_keys = -1, w_idx = -1, w_dsa = -1;
  DsaKv kv;
  DsaKeys keys;
  void *idx_ws = nullptr, *dsa_ws = nullptr;
  size_t idx_wsb = 0;

  // ---- per slot ----
  struct Slot {
    long next = 0;      // first drafter position not written yet
    bool held = false;  // its row next − … (hidden in pend) waits for its token
    uint32_t nonce = 0;
  };
  std::vector<Slot> sl;
  bf16* pend = nullptr;  // [S][5632]

  // ---- work ----
  bf16 *E, *X, *U, *A, *KV, *KW;                                   // front rows [FR]
  bf16 *AL, *KWL, *Q, *Y, *IQ, *O, *NF, *Z, *MB, *SH1, *LN, *RT;  // layer rows [S]
  bf16 *UC, *ATT, *RR, *G;                                         // [ND][S][5632]: u, att, r, g per step
  uint8_t* Q8;
  float *WQ, *PART, *LSE, *PX, *LX, *LG, *WT, *LH, *LF, *PRB;
  DsaCand *CAND, *C2;
  int *IDX, *CNT, *IDS, *TOK;
  int* htok = nullptr;    // pinned [ND][S]
  float* hprb = nullptr;  // pinned [ND][S]
  int* LV = nullptr;      // P3372: a chain step's live rows [S] (device; uploaded from hlv before the step)
  int* hlv = nullptr;     // pinned [S]
  bool lanes = false;     // P3372: this piece's routed ids aliased for its dead rows (layer, k ≥ 1)
  int k_end = 0;          // forward(): chain steps 1 … k_end − 1
  bool gconf = false;     // this call's greedy rows get their argmax's probability in PRB
  void* ws = nullptr;     // the drafter's EXL3 workspace (upload: its largest call)
  size_t wsb = 0;
  MoeScratch* msc = nullptr;
  StepInputs in;
  GraphCache graphs;
  cudaEvent_t ev0, ev1;
  bool eager = false;
  double last_ms = 0;
  size_t wkb = 0;
  MtpCost cost;

  // per call (host)
  std::vector<int> h_ids, h_pos, h_rslot, h_lrow, h_lslot, h_cpos, h_topk;
  std::vector<const bf16*> h_hp, h_ep;
  std::vector<DsaSeq> h_seq;
  std::vector<float> h_temp, h_topp, h_minp;
  std::vector<uint64_t> h_seed, h_ctr;

  template <typename T>
  T* at(int i) const { return reinterpret_cast<T*>(in.at(i)); }
  cudaStream_t st() const { return sh.s; }
  void ar(bf16* b, size_t n) { sh.comm->all_reduce(b, n, false, st(), false); }
  bf16* step(bf16* base, int k) const { return base + size_t(k) * S * kH; }
  void send();
  void front(int M, int kind);
  // an EXL3 call of the drafter (kind: kExl3Dec, or the prompt feed's kExl3Prefill)
  void x3(const QLin& w, int kind, const bf16* x, int M, int ldx, bf16* y, int ldy = 0) {
    qlinear(w, kind, x, M, ldx, y, st(), ws, ldy);
  }
  // a linear of the layer: the pack's EXL3 (x3) or, keep, the stored BF16 (common kernels/linear: bf16 MMA, fp32 sums,
  // bf16 out — the fork's BF16 path; x [M][ldx = k] and y [M][n] contiguous at every call site)
  void lx(const QLin& w, const Lin& b, int kind, const bf16* x, int M, int ldx, bf16* y) {
    if (!keep) return x3(w, kind, x, M, ldx, y);
    const Lin& L = sel(b);  // (P3271: its MXFP8 copy)
    if (ldx != L.k) qlog::fail("mtp", "bf16 linear %d×%d: input stride %d", L.n, L.k, ldx);
    lin_forward(L, x, y, M, st());
  }
  // the KV rows' k ‖ v ([M][512]): wk and wv (EXL3, two calls into the interleaved rows) or the fused BF16 Lin
  void kvx(int kind, const bf16* a, int M) {
    if (keep) return lin_forward(sel(bkv), a, KV, M, st());
    x3(wk, kind, a, M, kH, KV, 2 * kDsaDim);
    x3(wv, kind, a, M, kH, KV + kDsaDim, 2 * kDsaDim);
  }
  void back(int B, bool sel, int bucket);
  void chain_step(int k, int B, bool sel, int bucket);
  void layer(int k, int B, bool sel, int bucket);
  void head_step(int k, int B);
  void forward(int M, int B, bool sel, int bucket);
  void get_step(int k, int B);
  void clear_host() {
    h_ids.clear(), h_pos.clear(), h_rslot.clear(), h_hp.clear(), h_ep.clear(), h_seq.clear(), h_lrow.clear();
    h_lslot.clear(), h_temp.clear(), h_topk.clear(), h_topp.clear(), h_minp.clear(), h_seed.clear();
    h_cpos.assign(size_t(ND) * S, 0), h_ctr.assign(size_t(ND) * S, 0);
    h_seq.assign(size_t(ND) * S, DsaSeq{0, 0, 0, 0});
  }
};

Mtp::Mtp(const MtpCfg& c, const MtpShared& sh) : p_(std::make_unique<Impl>()) {
  auto& P = *p_;
  P.c = c, P.sh = sh;
  if (c.ndraft < 1 || c.ndraft > kMtpMaxDraft || c.max_rows < 1 || c.max_rows > kMtpMaxRows || c.slots < 1 ||
      c.slots > 64 || c.tp != 2 || c.rank < 0 || c.rank >= c.tp || c.slack < c.ndraft - 1 || !sh.embed || !sh.head ||
      !sh.comm || !sh.s)
    qlog::fail("mtp", "config: ndraft %d (1…%d) · max_rows %d (1…%d) · slots %d (1…64) · tp %d (2) rank %d · slack %ld "
               "· shared pieces", c.ndraft, kMtpMaxDraft, c.max_rows, kMtpMaxRows, c.slots, c.tp, c.rank, c.slack);
  P.V = sh.vocab, P.VH = sh.vocab_rows, P.S = c.slots, P.ND = c.ndraft, P.NC = c.ndraft, P.R = c.rank;
  P.FR = std::max(c.max_rows, c.feed_rows);
  if (P.VH * c.tp != P.V || sh.head->out() != P.VH || sh.head->in() != kH || P.VH % 4)
    qlog::fail("mtp", "vocab %d · half %d · head %d×%d", P.V, P.VH, sh.head->out(), sh.head->in());
  P.head = c.head;
  P.sl.assign(P.S, Impl::Slot{});
  const size_t FR = P.FR, S = P.S, ND = P.ND;
  size_t b = 0;
  auto bf = [&](size_t n) { b += n * 2; return dmalloc<bf16>(n); };
  auto f32 = [&](size_t n) { b += n * 4; return dmalloc<float>(n); };
  auto i32 = [&](size_t n) { b += n * 4; return dmalloc<int>(n); };
  P.E = bf(FR * kH), P.X = bf(FR * kH), P.U = bf(FR * kH), P.A = bf(FR * kH), P.KV = bf(FR * 2 * kDsaDim);
  P.KW = bf(FR * kKw);
  P.AL = bf(S * kH), P.KWL = bf(S * kKw), P.Q = bf(S * kQ), P.Y = bf(S * kH), P.IQ = bf(S * kIq), P.O = bf(S * kQ);
  P.NF = bf(S * kH), P.Z = bf(S * kMoeLatent), P.MB = bf(S * kMb), P.SH1 = bf(S * kSh);
  P.LN = bf(S * kMoeLatent), P.RT = bf(S * kH);
  P.QH = bf(S * kQ / 2), P.OH = bf(S * kH / 2);  // (P3242)
  P.UC = bf(ND * S * kH), P.ATT = bf(ND * S * kH), P.RR = bf(ND * S * kH), P.G = bf(ND * S * kH), P.pend = bf(S * kH);
  P.Q8 = dmalloc<uint8_t>(S * kIq), b += S * kIq;
  P.WQ = f32(S * kIdxHeads), P.PART = f32(S * kQ), P.LSE = f32(S * kDsaHeads), P.PX = f32(2 * S * kQ);
  P.LX = f32(2 * S * kDsaHeads), P.LG = f32(S * kMoeExperts), P.WT = f32(S * kMoeTopK), P.LH = f32(S * P.VH);
  P.LF = f32(ND * S * P.V), P.PRB = f32(ND * S);
  P.CAND = dmalloc<DsaCand>(S * kDsaTop), P.C2 = dmalloc<DsaCand>(2 * S * kDsaTop), b += 3 * S * kDsaTop * sizeof(DsaCand);
  P.IDX = i32(S * kDsaLd), P.CNT = i32(S), P.IDS = i32(S * kMoeTopK), P.TOK = i32(ND * S), P.LV = i32(S);
  CUDA_CHECK(cudaHostAlloc(&P.hlv, S * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&P.htok, ND * S * sizeof(int), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&P.hprb, ND * S * sizeof(float), cudaHostAllocDefault));
  P.msc = moe_scratch(int(S));
  b += moe_scratch_bytes(int(S));
  P.in.init({FR * 4, FR * 4, FR * 4, FR * 8, FR * 8, ND * S * sizeof(DsaSeq), S * 4, S * 4, ND * S * 4, S * 4, S * 4,
             S * 4, S * 4, S * 8, ND * S * 8});
  CUDA_CHECK(cudaEventCreate(&P.ev0));
  CUDA_CHECK(cudaEventCreate(&P.ev1));
  P.wkb = b;
}

Mtp::~Mtp() {
  auto& P = *p_;
  cudaStreamSynchronize(P.sh.s);
  P.graphs.clear();
  for (void* x : {(void*)P.E, (void*)P.X, (void*)P.U, (void*)P.A, (void*)P.KV, (void*)P.KW, (void*)P.AL, (void*)P.KWL,
                  (void*)P.Q, (void*)P.Y, (void*)P.IQ, (void*)P.O, (void*)P.NF, (void*)P.Z, (void*)P.MB,
                  (void*)P.SH1, (void*)P.LN, (void*)P.RT, (void*)P.UC, (void*)P.ATT, (void*)P.RR, (void*)P.G,
                  (void*)P.pend, (void*)P.Q8, (void*)P.WQ, (void*)P.PART, (void*)P.LSE, (void*)P.PX, (void*)P.LX,
                  (void*)P.LG, (void*)P.WT, (void*)P.LH, (void*)P.LF, (void*)P.PRB, (void*)P.CAND, (void*)P.C2,
                  (void*)P.IDX, (void*)P.CNT, (void*)P.IDS, (void*)P.TOK, (void*)P.LV, (void*)P.norm_e, (void*)P.norm_h,
                  (void*)P.norm, (void*)P.attn_norm, (void*)P.ffn_norm, (void*)P.iqn_w, (void*)P.iqn_b, (void*)P.ikn_w,
                  (void*)P.ikn_b, (void*)P.lnorm, (void*)P.rbias, P.ws, (void*)P.SCR, (void*)P.LRI, (void*)P.UB,
                  (void*)P.QH, (void*)P.OH, (void*)P.LRV, (void*)P.CGV, (void*)P.CGI, (void*)P.hrows, (void*)P.XH})
    if (x) cudaFree(x);
  if (P.htok) cudaFreeHost(P.htok);
  if (P.hprb) cudaFreeHost(P.hprb);
  if (P.hlv) cudaFreeHost(P.hlv);
  for (void* x : P.xdev) cudaFree(x);
  for (Lin* L : {&P.ikw, &P.router, &P.blin, &P.bwq, &P.bkv, &P.bwo, &P.biq, &P.bsh1, &P.bsh2, &P.bdown, &P.bupl, &P.hdn, &P.lra, &P.lrb, &P.lra4,
                 &P.mlin, &P.mwq, &P.mkv, &P.mwo, &P.miq, &P.msh1, &P.msh2, &P.mdown, &P.mupl})
    lin_free(*L);  // (an empty Lin: nothing)
  if (P.ex) moe_free(P.ex);
  if (P.exm) moe_mx_free(P.exm);
  if (P.mxsc) moe_mx_scratch_free(P.mxsc);
  if (P.msc) moe_scratch_free(P.msc);
  P.in.destroy();
  cudaEventDestroy(P.ev0), cudaEventDestroy(P.ev1);
}

// ---- load ------------------------------------------------------------------------------------------------------------
void Mtp::declare(Caches& c) {
  auto& P = *p_;
  // KV rows (528 B a token) and index keys (one 8448-byte row a 64-token block), 256-token pages round the ranks — the
  // target DSA layers' placement (kernels/dsa: dsa_owner / dsa_local)
  P.k_kv = c.pos_kind("mtp.kv", kDsaRow, 1, 1, kDsaPage, P.c.tp);
  P.k_keys = c.pos_kind("mtp.keys", kKeyBlock, 1, 64, kDsaPage / 64, P.c.tp);
  const int mp = int(std::min<long>(P.c.max_pos, INT32_MAX));
  P.idx_wsb = idx_ws_bytes(P.S, mp, P.c.tp, false);
  P.w_idx = c.workspace("mtp.idx_ws", P.idx_wsb, 1);
  P.w_dsa = c.workspace("mtp.dsa_ws", dsa_ws_bytes(), 1);
}

void Mtp::bind(const Caches& c) {
  auto& P = *p_;
  if (P.k_kv < 0) qlog::fail("mtp", "bind before declare");
  const long p0 = long(kDsaPage) * P.R;  // this rank's first position: its local row / block 0
  uint8_t* k0 = c.row_at(P.k_kv, 0, 0, p0);
  uint8_t* b0 = c.row_at(P.k_keys, 0, 0, p0);
  if (!k0 || !b0) qlog::fail("mtp", "cache rows of rank %d missing", P.R);
  const long local = (P.c.max_pos + 2L * kDsaPage - 1) / (2L * kDsaPage) * kDsaPage;  // a slot's local rows
  long long sk = local * kDsaRow, sb = local / 64 * kKeyBlock;
  if (P.S > 1) sk = c.row_at(P.k_kv, 0, 1, p0) - k0, sb = c.row_at(P.k_keys, 0, 1, p0) - b0;
  if (sk <= 0 || sk % kDsaRow || sb <= 0 || sb % kKeyBlock)
    qlog::fail("mtp", "cache slot strides %lld / %lld not whole rows (%d / %d B)", sk, sb, kDsaRow, kKeyBlock);
  P.kv = DsaKv{};
  P.kv.kv = k0, P.kv.slot_rows = long(sk / kDsaRow), P.kv.rank = P.R, P.kv.nrank = P.c.tp;
  P.keys = DsaKeys{};
  P.keys.keys = b0, P.keys.slot_blocks = long(sb / kKeyBlock), P.keys.rank = P.R, P.keys.nrank = P.c.tp;
  P.idx_ws = c.ws(P.w_idx), P.dsa_ws = c.ws(P.w_dsa);
}

void Mtp::upload(const Weights& W) {
  auto& P = *p_;
  const std::string a = kP + "attention.", i = a + "indexer.";
  size_t b = 0;
  auto x3 = [&](const std::string& k, int in, int out) { return qlin_upload(W, k, in, out, P.xdev, &b); };
  // fmt: WMat::BF16 (as stored) or, the kept layer's linears with the drafter sidecar, WMat::NVFP4 (lin_upload: U8 codes
  // + e4m3 block scales + the fp32 global scale; wk ‖ wv share one)
  auto lb = [&](const std::vector<std::string>& n, int rows, int k, int fmt = WMat::BF16) {
    Lin L = lin_upload(W, n);
    if (L.fmt != fmt || L.n != rows || L.k != k)
      qlog::fail("mtp", "%s: %s %d×%d (%s %d×%d expected)", n[0].c_str(), L.fmt == WMat::NVFP4 ? "nvfp4" : "bf16", L.n,
                 L.k, fmt == WMat::NVFP4 ? "nvfp4" : "bf16", rows, k);
    b += fmt == WMat::NVFP4 ? size_t(L.npad) * L.k / 2 + size_t(L.npad) * L.k / 16 : size_t(L.npad) * L.k * 2;
    return L;
  };
  // the layer's form: the pack's EXL3 (mtp_linear.trellis) or kept as stored (mtp_linear.weight BF16 + MXFP4 experts;
  // with the drafter sidecar its linears NVFP4: mtp_linear.weight U8)
  P.keep = W.has("mtp_linear.weight");
  if (P.keep == (W.has("mtp_linear.trellis") || W.has("mtp_linear.streams")))
    qlog::fail("mtp", "mtp_linear: %s", P.keep ? "both EXL3 and as stored in the table" : "not in the table");
  P.nv4 = P.keep && W.info("mtp_linear.weight").dtype == "U8";
  // P3271 / P3272 at load: the arm's copies made when the patch is on (M5F_DRAFT_ARMS=1: every arm's and the base's —
  // a measuring load that switches them per round), the base's not made when the arm is on
  const bool arms = std::getenv(PLUS_ENV("DRAFT_ARMS")) != nullptr;
  const bool mx8 = P.nv4 && W.has("mtp_linear.bf16") && (arms || patch::on(patch::mtp_mx8));
  if (P.nv4 && patch::on(patch::mtp_mx8) && !W.has("mtp_linear.bf16"))
    qlog::warn("mtp", "P3271: the table has no <key>.bf16 records (tools/tensor_table.py before P3271): NVFP4 layer");
  if (P.keep && !(mx8 && !arms && patch::on(patch::mtp_mx8))) {
    const int f = P.nv4 ? int(WMat::NVFP4) : int(WMat::BF16);
    P.blin = lb({"mtp_linear.weight"}, kH, kH, f);  // this rank's half of [e ‖ h] (tensor table: d1 — rank 0 e, rank 1 h)
    P.bwq = lb({a + "wq.weight"}, kQ, kH, f);
    P.bkv = lb({a + "wk.weight", a + "wv.weight"}, 2 * kDsaDim, kH, f);
    P.bwo = lb({a + "wo.weight"}, kH, kQ, f);
    P.biq = lb({i + "wq_b.weight"}, kIq, kH, f);
    P.bsh1 = lb({kP + "shared_experts.w1.weight"}, kSh, kH, f);
    P.bsh2 = lb({kP + "shared_experts.w2.weight"}, kH, kSh, f);
    P.bdown = lb({kP + "routed_expert_down_proj.weight"}, kMoeLatent, kH, f);
    P.bupl = lb({kP + "routed_expert_up_proj.weight"}, kH, kMoeLatent, f);
    if (P.nv4) {  // P3242 (the layout always; the patch picks the calls): views of the halves, never freed themselves
      auto half = [](const Lin& L, int r, Lin& h) {
        const size_t KB = size_t(L.k) / 32, t = size_t(L.n) / 32;  // (t: a half's 16-row tiles)
        if (L.fmt != WMat::NVFP4 || L.npad != L.n || (L.n / 2) % 64 || L.nv_dec || L.pk || L.q8)
          qlog::fail("mtp", "P3242: %d×%d (npad %d, form %d) has no row halves", L.n, L.k, L.npad, L.nv_dec);
        h = L;
        h.n = h.npad = L.n / 2;
        h.w = static_cast<uint8_t*>(L.w) + r * t * KB * 256;
        h.s = L.s + r * t * KB * 32;
      };
      for (int r = 0; r < 2; r++) half(P.bwq, r, P.hq[r]), half(P.bwo, r, P.ho[r]);
      P.hv = true;
    }
  }
  if (mx8) {  // P3271: the MXFP8 copies from the BF16 records (this rank's slices, the NVFP4 rows' rules)
    const size_t b0 = b;
    auto mb = [&](const std::vector<std::string>& n, int rows, int k) {
      std::vector<bf16> w;
      w.reserve(size_t(rows) * k);
      for (const std::string& x : n) {
        std::vector<int64_t> sh;
        const std::vector<uint8_t> v = W.slice(x, &sh);
        if (W.info(x).dtype != "BF16" || sh.size() != 2 || sh[1] != k || v.size() != size_t(sh[0]) * k * 2)
          qlog::fail("mtp", "P3271: %s %s, not bf16 [·][%d]", x.c_str(), W.info(x).dtype.c_str(), k);
        const bf16* p = reinterpret_cast<const bf16*>(v.data());
        w.insert(w.end(), p, p + size_t(sh[0]) * k);
      }
      if (w.size() != size_t(rows) * k) qlog::fail("mtp", "P3271: %s %zu values (%d×%d)", n[0].c_str(), w.size(), rows, k);
      std::vector<uint8_t> q(w.size()), sc(w.size() / 32);
      mx8_quant(w.data(), rows, k, q.data(), sc.data());
      Lin L = lin_make(WMat::MXFP8, rows, k, q.data(), sc.data());
      b += size_t(L.npad) * k + size_t(L.npad) * (k / 32);
      return L;
    };
    P.mlin = mb({"mtp_linear.bf16"}, kH, kH);
    P.mwq = mb({a + "wq.bf16"}, kQ, kH);
    P.mkv = mb({a + "wk.bf16", a + "wv.bf16"}, 2 * kDsaDim, kH);
    P.mwo = mb({a + "wo.bf16"}, kH, kQ);
    P.miq = mb({i + "wq_b.bf16"}, kIq, kH);
    P.msh1 = mb({kP + "shared_experts.w1.bf16"}, kSh, kH);
    P.msh2 = mb({kP + "shared_experts.w2.bf16"}, kH, kSh);
    P.mdown = mb({kP + "routed_expert_down_proj.bf16"}, kMoeLatent, kH);
    P.mupl = mb({kP + "routed_expert_up_proj.bf16"}, kH, kMoeLatent);
    auto half8 = [](const Lin& L, int r, Lin& h) {  // (P3242's views on the MXFP8 layout: 512 + 16 B a tile and k32)
      const size_t KB = size_t(L.k) / 32, t = size_t(L.n) / 32;
      if (L.fmt != WMat::MXFP8 || L.npad != L.n || (L.n / 2) % 64 || L.pk || L.q8)
        qlog::fail("mtp", "P3271: %d×%d (npad %d) has no row halves", L.n, L.k, L.npad);
      h = L;
      h.n = h.npad = L.n / 2;
      h.w = static_cast<uint8_t*>(L.w) + r * t * KB * 512;
      h.s = L.s + r * t * KB * 16;
    };
    for (int r = 0; r < 2; r++) half8(P.mwq, r, P.mhq[r]), half8(P.mwo, r, P.mho[r]);
    P.mhv = true;
    qlog::info("mtp", "P3271: the MTP layer's linears as MXFP8 W8A16 from the BF16 records · %.1f MB a rank%s",
               (b - b0) / 1e6, P.blin.w ? " (the NVFP4 copies kept: M5F_DRAFT_ARMS)" : "");
  }
  if (!P.keep) {
    P.lin = x3("mtp_linear", kH, kH);  // this rank's half of [e ‖ h] (tensor table: in — rank 0 e, rank 1 h)
    P.wq = x3(a + "wq", kH, kQ);
    P.wk = x3(a + "wk", kH, kDsaDim);
    P.wv = x3(a + "wv", kH, kDsaDim);
    P.wo = x3(a + "wo", kQ, kH);
    P.iq = x3(i + "wq_b", kH, kIq);
    P.sh1 = x3(kP + "shared_experts.w1", kH, kSh);
    P.sh2 = x3(kP + "shared_experts.w2", kSh, kH);
    P.down = x3(kP + "routed_expert_down_proj", kH, kMoeLatent);
    P.upl = x3(kP + "routed_expert_up_proj", kMoeLatent, kH);
  }
  P.ikw = lb({i + "wk.weight", i + "weights_proj.weight"}, kKw, kH);
  P.router = lb({kP + "gate.weight"}, kMoeExperts, kH);
  P.norm_e = up_bf16(W, "mtp_norm_e.weight", kH), P.norm_h = up_bf16(W, "mtp_norm_h.weight", kH);
  P.norm = up_bf16(W, "mtp_norm.weight", kH);
  P.attn_norm = up_bf16(W, kP + "attention_norm.weight", kH), P.ffn_norm = up_bf16(W, kP + "ffn_norm.weight", kH);
  P.iqn_w = up_bf16(W, i + "q_input_norm.weight", kH), P.iqn_b = up_bf16(W, i + "q_input_norm.bias", kH);
  P.ikn_w = up_bf16(W, i + "k_norm.weight", kIdxDim), P.ikn_b = up_bf16(W, i + "k_norm.bias", kIdxDim);
  P.lnorm = up_bf16(W, kP + "routed_expert_norm.weight", kMoeLatent);
  if (W.has(kP + "shortcut_moe_pre_norm.weight"))
    qlog::fail("mtp", "%sshortcut_moe_pre_norm in the pack: Flash's MTP has no shortcut (a Nano checkpoint?)", kP.c_str());
  b += size_t(7 * kH + 2 * kIdxDim + kMoeLatent) * 2;
  {
    auto v = W.slice(kP + "router_biases");
    if (W.info(kP + "router_biases").dtype != "F32" || v.size() != size_t(kMoeExperts) * 4)
      qlog::fail("mtp", "router_biases: %zu B", v.size());
    P.rbias = reinterpret_cast<float*>(up(v)), b += v.size();
  }
  if (P.keep) {
    P.exm = moe_mx_upload(W, kP), b += moe_mx_bytes();
    P.mxsc = moe_mx_scratch(P.S), P.wkb += moe_mx_scratch_bytes(P.S);
    if (P.nv4)
      qlog::info("mtp", "the MTP layer: %s linears, MXFP4 W4A8 experts as stored",
                 P.blin.w ? "NVFP4 W4A16 (the drafter sidecar)" : "MXFP8 W8A16 (P3271)");
    else
      qlog::info("mtp", "the MTP layer as stored: BF16 linears, MXFP4 W4A8 experts (the official drafter's forms)");
  } else {
    P.ex = moe_upload(W, kP), b += moe_expert_bytes(P.ex);
  }
  // the draft head: the pack's 4-bit copy (`output_draft`, this rank's vocabulary half) — a pack without it (the
  // converter before draft_head_copy) drafts with the target's 6-bit head
  if (P.c.head == kMtpHeadDraft || P.c.t_all) {
    if (W.has("output_draft.trellis") || W.has("output_draft.streams")) {
      P.hd = x3("output_draft", kH, P.VH);
    } else if (W.has("output_draft.weight")) {  // the drafter sidecar's NVFP4 copy of the checkpoint's BF16 head
      // P3272 on at load (not M5F_DRAFT_ARMS): the shortlist reranked from the target's head — no NVFP4 copy
      const bool f6 = patch::on(patch::mtp_fq6rr) && P.sh.head->fitq();
      if (!f6 || arms) {
        P.hdn = lb({"output_draft.weight"}, P.VH, kH, WMat::NVFP4);
        qlog::info("mtp", "draft head: NVFP4 W4A16 output_draft (the drafter sidecar)");
      }
      if ((f6 || arms) && P.sh.head->fitq()) {  // P3272: the target head's code bytes row-major
        const size_t rb = fitq_rows_bytes(P.sh.head->f);
        P.hrows = dmalloc<uint8_t>(rb);
        P.XH = dmalloc<half>(size_t(P.S) * kH);
        fitq_rows_make(P.sh.head->f, P.hrows, P.sh.s);
        CUDA_CHECK(cudaStreamSynchronize(P.sh.s));
        b += rb + size_t(P.S) * kH * 2;
        qlog::info("mtp", "P3272: the shortlist's logits from the target's fq6 head (its rows copy %.2f GiB a rank)%s",
                   rb / double(1 << 30), P.hdn.w ? " · output_draft kept (M5F_DRAFT_ARMS)" : "");
      }
    } else {
      qlog::warn("mtp", "the pack has no output_draft (the drafter's 4-bit head copy): drafts use the target's head");
      P.head = kMtpHeadTarget;
    }
  }
  // the workspace: the largest call — the feed's prompt passes (FR rows, the prefill kind) over the front's linears,
  // the layer's at the slots' rows, the heads at the slots' rows
  {
    const int FRi = P.FR, Si = P.S;
    size_t w = std::max(qws_bytes(*P.sh.head, Si), !P.hd.empty() ? qws_bytes(P.hd, Si) : size_t(0));
    if (!P.keep) {  // (keep: the layer's linears are BF16 — no EXL3 workspace of theirs)
      for (const QLin* x : {&P.lin, &P.wk, &P.wv}) w = std::max(w, qws_bytes(*x, FRi));
      for (const QLin* x : {&P.wq, &P.wo, &P.iq, &P.sh1, &P.sh2, &P.down, &P.upl})
        w = std::max(w, qws_bytes(*x, Si));
    }
    P.wsb = w, P.ws = dmalloc<uint8_t>(w);
    P.wkb += w;
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes = b;
  // P3241 (the test hook M5F_DRAFT_LR=<dir>): the factor's files at load — the server's own factor comes later
  // (lr_load from Engine::draft_lr, server/lrbuild.py)
  const char* lr = std::getenv(PLUS_ENV("DRAFT_LR"));
  if ((P.hdn.w || P.hrows) && lr && *lr && patch::on(patch::mtp_lrhead)) {
    const std::string why = lr_load(lr, true);
    if (!why.empty()) qlog::fail("mtp", "P3241: %s", why.c_str());
  }
}

std::string Mtp::lr_load(const std::string& dir, bool commit) {
  auto& P = *p_;
  if (!P.hdn.w && !P.hrows) return "no NVFP4 draft head (the drafter sidecar's output_draft) and no P3272 rows copy";
  if (P.lr_have) return "a factor is attached already";
  auto size_of = [&](const std::string& f) {
    FILE* fh = std::fopen((dir + "/" + f).c_str(), "rb");
    if (!fh) return -1L;
    std::fseek(fh, 0, SEEK_END);
    const long n = std::ftell(fh);
    std::fclose(fh);
    return n;
  };
  int R = 0;
  const long nb = size_of("lr_b.bin");
  for (int r : {128, 192, 256, 320, 384, 512})
    if (nb == long(r) * kH * 2) R = r;
  if (!R) return dir + "/lr_b.bin: " + (nb < 0 ? std::string("missing") : "not [R][" + std::to_string(kH) + "] bf16");
  const std::string fa = "lr_a.r" + std::to_string(P.R) + ".bin";
  if (size_of(fa) != long(P.VH) * R * 2) return dir + "/" + fa + ": not [" + std::to_string(P.VH) + "][" +
                                                 std::to_string(R) + "] bf16";
  if (!commit) return "";
  std::string bad;
  auto rd = [&](const std::string& f, size_t want) {
    std::vector<uint8_t> v(want);
    FILE* fh = std::fopen((dir + "/" + f).c_str(), "rb");
    if (!fh || std::fread(v.data(), 1, want, fh) != want || std::fgetc(fh) != EOF) bad = dir + "/" + f + ": not read";
    if (fh) std::fclose(fh);
    return v;
  };
  auto bv = rd("lr_b.bin", size_t(R) * kH * 2);
  auto av = rd(fa, size_t(P.VH) * R * 2);
  if (!bad.empty()) return bad;
  P.lrb = lin_make(WMat::BF16, R, kH, bv.data(), nullptr);
  // P3262 mtp_lr4: the scores' factor as an NVFP4 W4A16 copy quantized here (kernels/linear lin_make_nvfp4, the
  // draft-only 4-bit form: 16.6 of 64 MiB a rank read a draft step) — the shortlist may differ, the drafts' logits stay
  // output_draft's rows (lr_rerank); the target verifies every draft
  // (both copies kept: the patch picks one a step — a measuring arm; 18 MiB a rank more)
  // (memory, 12-31 m5f-mem: with P3262 on at attach only the NVFP4 copy is made — the bf16 lra, 64 MiB a rank, was
  // read only by the patch's off arm; M5F_DRAFT_ARMS keeps both, the patch at run time picking one as before)
  const bool both = !patch::on(patch::mtp_lr4) || std::getenv(PLUS_ENV("DRAFT_ARMS")) != nullptr;
  if (both) P.lra = lin_make(WMat::BF16, P.VH, R, av.data(), nullptr);
  P.lra4 = lin_make_nvfp4(P.VH, R, reinterpret_cast<const bf16*>(av.data()), 0);
  if (!P.lra.w && !P.lra4.w) return dir + "/" + fa + ": the factor not made";
  P.lr_have = true;
  P.SCR = dmalloc<float>(size_t(P.S) * P.VH), P.LRI = dmalloc<int>(size_t(P.S) * Impl::kLrK);
  P.UB = dmalloc<bf16>(size_t(P.S) * R);
  P.LRV = dmalloc<float>(size_t(P.S) * Impl::kLrK);  // (P3257 / P3258: the shortlist's values, the row gather's pieces)
  P.CGV = dmalloc<float>(size_t(P.S) * 2 * Impl::kLrK), P.CGI = dmalloc<int>(size_t(P.S) * 2 * Impl::kLrK);
  CUDA_CHECK(cudaDeviceSynchronize());
  P.wbytes += size_t(R) * kH * 2 + (P.lra.w ? size_t(P.VH) * R * 2 : 0) + size_t(P.VH) * R * 9 / 16 +
              size_t(P.S) * (P.VH * 4 + Impl::kLrK * 4 * 6 + R * 2);
  qlog::info("mtp", "P3241 draft head shortlist: rank-%d factor (%s%s), top %d a rank, logits from output_draft's rows",
             R, dir.c_str(), patch::on(patch::mtp_lr4) ? ", scores NVFP4: P3262" : "", Impl::kLrK);
  return "";
}

bool Mtp::lr_on() const { return p_->lr_have; }

size_t Mtp::weight_bytes() const { return p_->wbytes; }
size_t Mtp::work_bytes() const { return p_->wkb; }

// ---- the program -------------------------------------------------------------------------------------------------
void Mtp::Impl::send() {
  const size_t M = h_ids.size(), B = h_lrow.size();
  StepInputs::Up u[I_N] = {
      {at<int>(I_IDS), h_ids.data(), M * 4},
      {at<int>(I_POS), h_pos.data(), M * 4},
      {at<int>(I_RSLOT), h_rslot.data(), M * 4},
      {at<void*>(I_HP), h_hp.data(), h_hp.size() * 8},
      {at<void*>(I_EP), h_ep.data(), h_ep.size() * 8},
      {at<DsaSeq>(I_SEQ), h_seq.data(), h_seq.size() * sizeof(DsaSeq)},
      {at<int>(I_LROW), h_lrow.data(), B * 4},
      {at<int>(I_LSLOT), h_lslot.data(), B * 4},
      {at<int>(I_CPOS), h_cpos.data(), h_cpos.size() * 4},
      {at<float>(I_TEMP), h_temp.data(), h_temp.size() * 4},
      {at<int>(I_TOPK), h_topk.data(), h_topk.size() * 4},
      {at<float>(I_TOPP), h_topp.data(), h_topp.size() * 4},
      {at<float>(I_MINP), h_minp.data(), h_minp.size() * 4},
      {at<uint64_t>(I_SEED), h_seed.data(), h_seed.size() * 8},
      {at<uint64_t>(I_CTR), h_ctr.data(), h_ctr.size() * 8}};
  const size_t end = size_t(in.at(I_CTR) - in.base()) + size_t(ND) * S * 8;
  in.send_pinned(u, I_N, end, st());
}

// step-0 rows [0, M): u, a and the caches of every row
void Mtp::Impl::front(int M, int kind) {
  cudaStream_t s = st();
  mtp_embed(sh.embed, sh.vocab_off, sh.vocab_rows, at<int>(I_IDS), at<const bf16*>(I_EP), M, kH, E, s);
  ar(E, size_t(M) * kH);
  MTP_CHK(s, "mtp.embed");
  if (R == 0) dsk::rms_rows(E, kH, M, kH, norm_e, kEps, X, kH, s);
  else mtp_rms_ptr(at<const bf16*>(I_HP), M, kH, norm_h, kEps, X, kH, s);
  lx(lin, blin, kind, X, M, kH, U);  // (a partial: the rank's input half)
  ar(U, size_t(M) * kH);
  MTP_CHK(s, "mtp.u");
  dsk::rms_rows(U, kH, M, kH, attn_norm, kEps, A, kH, s);
  kvx(kind, A, M);
  dsa_kv_store(KV, 2 * kDsaDim, KV + kDsaDim, 2 * kDsaDim, at<int>(I_RSLOT), at<int>(I_POS), M, kv, s);
  lin_forward(ikw, A, KW, M, s);
  idx_kstore(KW, kKw, IdxNorm{ikn_w, ikn_b}, at<int>(I_RSLOT), at<int>(I_POS), M, keys, s);
  MTP_CHK(s, "mtp.caches");
}

// (test-only, M5F_PROF_GDUMP=<path prefix>: the draft head's inputs g into a device ring of gd_cap() rows
// (M5F_PROF_GDUMP_CAP, default 16,384) — draft() appends the rows since its last write to <prefix>.r<rank>.bin every 256
// calls; rows for a PCA of the draft states, tools/draft_lowrank.py --states)
// — or set at run time by mtp_gdump (server/lrbuild.py: P3241's factor built at the first start; "" stops it and frees
// the ring)
static bf16* g_gring = nullptr;
static unsigned* g_gcnt = nullptr;
static unsigned g_gwr = 0;  // (rows already in the file)
static int g_gcap = -1;     // (-1: not read yet)
static int g_grank = 0;     // (the ring's rank: its file name)
static std::string g_gpath;
static void gd_env() {
  if (g_gcap >= 0) return;
  const char* e = std::getenv(PLUS_ENV("PROF_GDUMP_CAP"));
  g_gcap = e && *e ? std::max(1, std::atoi(e)) : 16384;
  const char* p = std::getenv(PLUS_ENV("PROF_GDUMP"));
  g_gpath = p && *p ? p : "";
}
static int gd_cap() {
  gd_env();
  return g_gcap;
}
static const char* gdump_path() {
  gd_env();
  return g_gpath.empty() ? nullptr : g_gpath.c_str();
}

long mtp_gdump_rows() {
  if (!g_gcnt) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&n, g_gcnt, 4, cudaMemcpyDeviceToHost));
  return std::min<long>(n, gd_cap());
}

void mtp_gdump(const std::string& prefix, int cap) {
  gd_env();
  CUDA_CHECK(cudaDeviceSynchronize());  // (no draft call in flight)
  if (prefix.empty() && g_gring && !g_gpath.empty()) {  // off: the ring's rows not yet in the file appended first
    const unsigned n = unsigned(mtp_gdump_rows());
    if (n > g_gwr) {
      std::vector<bf16> h(size_t(n - g_gwr) * kH);
      CUDA_CHECK(cudaMemcpy(h.data(), g_gring + size_t(g_gwr) * kH, h.size() * 2, cudaMemcpyDeviceToHost));
      const std::string f = g_gpath + ".r" + std::to_string(g_grank) + ".bin";
      if (FILE* fh = std::fopen(f.c_str(), g_gwr ? "ab" : "wb")) std::fwrite(h.data(), 2, h.size(), fh), std::fclose(fh);
    }
  }
  if (g_gring) CUDA_CHECK(cudaFree(g_gring));
  if (g_gcnt) CUDA_CHECK(cudaFree(g_gcnt));
  g_gring = nullptr, g_gcnt = nullptr, g_gwr = 0;
  g_gpath = prefix;
  if (cap > 0) g_gcap = cap;
}


void Mtp::Impl::head_step(int k, int B) {
  cudaStream_t s = st();
  const bf16* g = step(G, k);
  if (gdump_path()) {
    if (!g_gring) {
      CUDA_CHECK(cudaMalloc(&g_gring, size_t(gd_cap()) * kH * 2));
      CUDA_CHECK(cudaMalloc(&g_gcnt, 4));
      CUDA_CHECK(cudaMemset(g_gcnt, 0, 4));
      g_grank = R;
    }
    gdump_rows(g, B, kH, g_gring, g_gcnt, gd_cap(), s);
  }
  // (test-only, M5F_PROF_LRCHK in synchronized steps: the full head's rows beside the shortlist — the share of rows
  // whose full argmax is in the shortlist, the full softmax mass the shortlist holds (T 1), and the largest logit
  // difference at the shortlist relative to the row's largest |logit|; a [lrchk] line every 64 rows — reads LH: not with
  // P3244)
  static const bool chk = std::getenv(PLUS_ENV("PROF_LRCHK")) != nullptr;
  const bool lr = head == kMtpHeadDraft && (hdn.w || hrows) && lr_have && patch::on(patch::mtp_lrhead);
  const bool comp = lr && patch::on(patch::mtp_lrcomp) && !(chk && sync_mode() && hdn.w);  // P3244
  const bool f6 = lr && hrows && (patch::on(patch::mtp_fq6rr) || !hdn.w);  // P3272: the target head's own logits
  if (lr) {  // P3241: the shortlist's logits
    lin_forward(lrb, g, UB, B, s);
    lin_forward_f32(lra4.w && (patch::on(patch::mtp_lr4) || !lra.w) ? lra4 : lra, UB, SCR, B, s);  // (P3262: the 4-bit copy;
    // the only one when it was on at attach)
    lr_topsel(SCR, B, VH, kLrK, LRI, comp ? nullptr : LH, s, patch::on(patch::mtp_lrsel));  // (P3243: on a cluster)
    if (f6) {  // (each listed logit bitwise the target head's fp32 one; comp: then picked in the list's order)
      fitq_rotate(sh.head->f, g, B, kH, XH, s);
      fitq_rerank(sh.head->f, hrows, XH, B, 1, 0, LRI, kLrK, LH, VH, s);
      if (comp) lr_pick(LH, VH, LRI, kLrK, B, LRV, s);
    } else {
      lr_rerank(hdn.w, hdn.s, hdn.gs, kH, g, kH, LRI, kLrK, B, LH, VH, s, comp ? LRV : nullptr);
    }
    if (chk && sync_mode() && hdn.w) {
      static double n_rows = 0, hit = 0, mass = 0, dmax = 0;
      std::vector<float> full(size_t(B) * VH), mine(size_t(B) * VH);
      float* tmp = SCR;  // (the scores are spent)
      lin_forward_f32(hdn, g, tmp, B, s);
      CUDA_CHECK(cudaMemcpyAsync(full.data(), tmp, full.size() * 4, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaMemcpyAsync(mine.data(), LH, mine.size() * 4, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      for (int bb = 0; bb < B; bb++) {
        const float* f = full.data() + size_t(bb) * VH;
        const float* m = mine.data() + size_t(bb) * VH;
        int am = 0;
        float mx = f[0], amx = 0.f;
        for (int i = 0; i < VH; i++) {
          if (f[i] > mx) mx = f[i], am = i;
          amx = std::max(amx, std::fabs(f[i]));
        }
        double z = 0, zin = 0, d = 0;
        for (int i = 0; i < VH; i++) {
          const double e = std::exp(double(f[i]) - mx);
          z += e;
          if (std::isfinite(m[i])) zin += e, d = std::max(d, double(std::fabs(m[i] - f[i])) / std::max(1e-6f, amx));
        }
        n_rows++, hit += std::isfinite(m[am]), mass += zin / z, dmax = std::max(dmax, d);
      }
      if (R == 0 && long(n_rows) % 64 < B)
        qlog::info("lrchk", "rank 0's half · %.0f rows · full argmax in the shortlist %.4f · softmax mass held %.4f · "
                   "max |Δ logit| / max |logit| %.2e", n_rows, hit / n_rows, mass / n_rows, dmax);
    }
  } else if (head == kMtpHeadDraft && hdn.w) lin_forward_f32(hdn, g, LH, B, s);  // (the sidecar's NVFP4 head)
  else qlinear(head == kMtpHeadDraft && !hd.empty() ? hd : *sh.head, kExl3Dec, g, B, kH, LH, s, ws);
  MTP_CHK(s, "mtp.head");
  float* lf = LF + size_t(k) * S * V;
  if (comp) {  // P3244: both ranks' lists and logits (8 KiB a row a rank), the full rows written here — the same bytes
    const long long kb = (long long)kLrK * 4;
    const AgPiece pc[2] = {AgPiece{LRI, CGI, kb, 2 * kb, 0, kb, int(kb)}, AgPiece{LRV, CGV, kb, 2 * kb, 0, kb, int(kb)}};
    sh.comm->gather_rows(pc, 2, B, s, false);
    lr_expand(CGI, CGV, kLrK, 2, B, VH, lf, V, s);
  } else {
    const AgPiece pc{LH, lf, (long long)VH * 4, (long long)V * 4, 0, (long long)VH * 4, VH * 4};
    sh.comm->gather_rows(&pc, 1, B, s, false);
  }
  MTP_CHK(s, "mtp.logits_ag");
  sample_rows(lf, B, V, at<float>(I_TEMP), at<int>(I_TOPK), at<float>(I_TOPP), at<float>(I_MINP), at<uint64_t>(I_SEED),
              at<uint64_t>(I_CTR) + size_t(k) * S, TOK + size_t(k) * S, PRB + size_t(k) * S, s);
  if (gconf) greedy_conf_rows(lf, B, V, at<float>(I_TEMP), TOK + size_t(k) * S, PRB + size_t(k) * S, s);
  MTP_CHK(s, "mtp.sample");
}

// the layer's rest for B rows: a in AL (step k's u in UC[k], its KV / key written), → G[k] and the step's drafts
void Mtp::Impl::layer(int k, int B, bool sel, int bucket) {
  cudaStream_t s = st();
  const bf16* u = step(UC, k);
  const bool ws = wsp();  // P3242: this rank's 16 heads of q (into QH, gathered into Q below)
  if (ws) lin_forward(qh(R), AL, QH, B, s);
  else lx(wq, bwq, kExl3Dec, AL, B, kH, Q);
  dsa_qnorm(AL, kH, IdxNorm{iqn_w, iqn_b}, B, Y, kH, s);
  lx(iq, biq, kExl3Dec, Y, B, kH, IQ);
  idx_query(IQ, kIq, KWL + kIdxDim, kKw, B, Q8, WQ, s);
  MTP_CHK(s, "mtp.q");
  const DsaSeq* sq = at<DsaSeq>(I_SEQ) + size_t(k) * S;
  // (P3242: both ranks' q halves → Q, in the candidates' gather when the step selects)
  const AgPiece qp{QH, Q, (long long)kQ, (long long)kQ * 2, 0, (long long)kQ, kQ};
  if (sel) {
    idx_select(Q8, WQ, sq, B, B, bucket, false, keys, CAND, idx_ws, idx_wsb, s);
    const AgPiece pc[2] = {AgPiece{CAND, C2, (long long)kDsaTop * 8, (long long)kDsaTop * 8, 0,
                                   (long long)B * kDsaTop * 8, kDsaTop * 8}, qp};
    sh.comm->gather_rows(pc, ws ? 2 : 1, B, s, false);
  } else if (ws) {
    sh.comm->gather_rows(&qp, 1, B, s, false);
  }
  idx_merge(C2, c.tp, sq, B, B, IDX, CNT, s);  // (no selection: every row dense — the lists are not read)
  MTP_CHK(s, "mtp.select");
  DsaOut out;
  out.part = PART, out.part_bf16 = false, out.ldp = kQ, out.lse = LSE, out.ldl = kDsaHeads;
  dsa_attn(Q, kQ, IDX, CNT, at<int>(I_LSLOT), B, kv, out, dsa_ws, false, s);
  {  // the two ranks' partials (fp32, all 32 heads): rank r's at PX row + r · 8192, LX row + r · 32
    const AgPiece x[2] = {AgPiece{PART, PX, (long long)kQ * 4, (long long)kQ * 8, 0, (long long)kQ * 4, kQ * 4},
                          AgPiece{LSE, LX, kDsaHeads * 4, kDsaHeads * 8, 0, kDsaHeads * 4, kDsaHeads * 4}};
    sh.comm->gather_rows(x, 2, B, s, false);
  }
  dsa_merge(PX, LX, PX + kQ, LX + kDsaHeads, 2 * kQ, 2 * kDsaHeads, false, B, 0, kDsaHeads, O, kQ, s);
  MTP_CHK(s, "mtp.attn");
  bf16* att = step(ATT, k);
  bf16* r = step(RR, k);
  if (ws) {  // P3242: this rank's 2,816 outputs (OH), both ranks' → att
    lin_forward(oh(R), O, OH, B, s);
    const AgPiece op{OH, att, (long long)kH, (long long)kH * 2, 0, (long long)kH, kH};
    sh.comm->gather_rows(&op, 1, B, s, false);
  } else {
    lx(wo, bwo, kExl3Dec, O, B, kQ, att);
  }
  CUDA_CHECK(cudaMemcpyAsync(r, u, size_t(B) * kH * 2, cudaMemcpyDeviceToDevice, s));
  dsk::add_norm(r, att, ffn_norm, B, kH, kEps, NF, s);  // r = bf16(att + u), nf = rms(r)
  MTP_CHK(s, "mtp.o");
  // no shortcut (Flash): the router and the latent down read nf, as the shared expert does
  lin_forward_f32(router, NF, LG, B, s);
  moe_route(LG, kMoeExperts, rbias, B, IDS, WT, s);
  if (k > 0 && lanes) mtp_lane_ids(IDS, kMoeTopK, B, LV, s);  // P3372: the dead rows read the live rows' experts
  lx(down, bdown, kExl3Dec, NF, B, kH, Z);
  bf16* shp = MB + size_t(B) * kMoeLatent;  // the shared partials [B][5632] behind the latent partials [B][1536]
  if (keep) moe_mx_experts(exm, mxsc, Z, kMoeLatent, IDS, WT, B, MB, kMoeLatent, s);
  else moe_experts(ex, msc, Z, kMoeLatent, IDS, WT, B, true, MB, kMoeLatent, s);
  lx(sh1, bsh1, kExl3Dec, NF, B, kH, SH1);
  relu2c(SH1, kSh, SH1, kSh, B, kSh, s);
  lx(sh2, bsh2, kExl3Dec, SH1, B, kSh, shp);  // (a partial: the rank's hidden half)
  MTP_CHK(s, "mtp.moe");
  ar(MB, size_t(B) * kMb);  // (elementwise: one call over both parts)
  MTP_CHK(s, "mtp.moe_ar");
  moe_latent_norm(MB, kMoeLatent, lnorm, B, LN, kMoeLatent, s);
  lx(upl, bupl, kExl3Dec, LN, B, kMoeLatent, RT);
  mtp_out_norm(RT, kH, shp, kH, r, kH, B, kH, norm, kEps, step(G, k), kH, s);
  MTP_CHK(s, "mtp.g");
  head_step(k, B);
}

void Mtp::Impl::back(int B, bool sel, int bucket) {
  cudaStream_t s = st();
  const int* lrow = at<int>(I_LROW);
  gather_rows(A, long(kH) * 2, lrow, B, AL, long(kH) * 2, kH * 2, s);
  gather_rows(U, long(kH) * 2, lrow, B, UC, long(kH) * 2, kH * 2, s);
  gather_rows(KW, long(kKw) * 2, lrow, B, KWL, long(kKw) * 2, kKw * 2, s);
  layer(0, B, sel, bucket);
}

void Mtp::Impl::chain_step(int k, int B, bool sel, int bucket) {
  cudaStream_t s = st();
  mtp_embed(sh.embed, sh.vocab_off, sh.vocab_rows, TOK + size_t(k - 1) * S, nullptr, B, kH, E, s);
  ar(E, size_t(B) * kH);
  MTP_CHK(s, "mtp.c_embed");
  if (R == 0) dsk::rms_rows(E, kH, B, kH, norm_e, kEps, X, kH, s);
  else dsk::rms_rows(step(G, k - 1), kH, B, kH, norm_h, kEps, X, kH, s);
  bf16* u = step(UC, k);
  lx(lin, blin, kExl3Dec, X, B, kH, u);
  ar(u, size_t(B) * kH);
  dsk::rms_rows(u, kH, B, kH, attn_norm, kEps, AL, kH, s);
  const int* cpos = at<int>(I_CPOS) + size_t(k) * S;
  kvx(kExl3Dec, AL, B);
  dsa_kv_store(KV, 2 * kDsaDim, KV + kDsaDim, 2 * kDsaDim, at<int>(I_LSLOT), cpos, B, kv, s);
  lin_forward(ikw, AL, KWL, B, s);
  idx_kstore(KWL, kKw, IdxNorm{ikn_w, ikn_b}, at<int>(I_LSLOT), cpos, B, keys, s);
  MTP_CHK(s, "mtp.c_caches");
  layer(k, B, sel, bucket);
}

void Mtp::Impl::forward(int M, int B, bool sel, int bucket) {
  front(M, kExl3Dec);
  back(B, sel, bucket);
  for (int k = 1; k < k_end; k++) chain_step(k, B, sel, bucket);
}

void Mtp::Impl::get_step(int k, int B) {
  cudaStream_t s = st();
  CUDA_CHECK(cudaMemcpyAsync(htok + size_t(k) * S, TOK + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(hprb + size_t(k) * S, PRB + size_t(k) * S, size_t(B) * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// ---- calls ---------------------------------------------------------------------------------------------------------
void Mtp::feed(const bf16* h, long ldh, const std::vector<MtpRows>& rows, bool prefill) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  struct Seg {
    int slot, pos0, n;
    const bf16* h0;
    const int* next;
    const bf16* const* e;
  };
  std::vector<Seg> segs;
  for (const auto& r : rows) {
    if (r.slot < 0 || r.slot >= P.S || r.n < 0 || r.pos0 < 0 || int(r.next.size()) != r.n ||
        (!r.e.empty() && int(r.e.size()) != r.n) || r.pos0 + r.n > P.c.max_pos)
      qlog::fail("mtp", "feed: slot %d · positions %d + %d · %zu next tokens · %zu image rows", r.slot, r.pos0, r.n,
                 r.next.size(), r.e.size());
    if (!r.n) continue;
    auto& q = P.sl[r.slot];
    int n = r.n;
    if (r.next[n - 1] < 0) {  // the prompt's last row: held
      CUDA_CHECK(cudaMemcpyAsync(P.pend + size_t(r.slot) * kH, h + size_t(r.row + n - 1) * ldh, kH * 2,
                                 cudaMemcpyDeviceToDevice, s));
      n--;
      q.held = true;
    } else {
      q.held = false;
    }
    for (int i = 0; i < n; i++)
      if (r.next[i] < 0) qlog::fail("mtp", "feed: slot %d row %d has no next token", r.slot, i);
    if (r.pos0 > q.next) qlog::warn("mtp", "feed: slot %d rows from %d, drafter rows end at %ld (gap)", r.slot, r.pos0, q.next);
    q.next = r.pos0 + n;
    if (n) segs.push_back({r.slot, r.pos0, n, h + size_t(r.row) * ldh, r.next.data(), r.e.empty() ? nullptr : r.e.data()});
  }
  size_t si = 0;
  int off = 0;
  while (si < segs.size()) {
    P.clear_host();
    int M = 0;
    while (si < segs.size() && M < P.FR) {
      const Seg& g = segs[si];
      const int n = std::min(g.n - off, P.FR - M);
      for (int i = 0; i < n; i++) {
        P.h_ids.push_back(g.next[off + i]), P.h_pos.push_back(g.pos0 + off + i), P.h_rslot.push_back(g.slot);
        P.h_hp.push_back(g.h0 + size_t(off + i) * ldh), P.h_ep.push_back(g.e ? g.e[off + i] : nullptr);
      }
      M += n, off += n;
      if (off == g.n) si++, off = 0;
    }
    P.send();
    P.front(M, prefill ? kExl3Prefill : kExl3Dec);  // (the target step's kind)
  }
}

void Mtp::draft(const std::vector<SpecSeq*>& seqs, const bf16* h, long ldh, const std::vector<MtpRows>& rows,
                Spec& spec, int kov) {
  auto& P = *p_;
  cudaStream_t s = P.st();
  if (seqs.size() != rows.size()) qlog::fail("mtp", "draft: %zu sequences, %zu row sets", seqs.size(), rows.size());
  // sequences whose chain would pass the context: their rows into the caches only, no drafts
  std::vector<MtpRows> cache_only;
  for (size_t b = 0; b < seqs.size(); b++) {
    SpecSeq& q = *seqs[b];
    const MtpRows& r = rows[b];
    if (q.slot < 0 || q.slot >= P.S || r.slot != q.slot) qlog::fail("mtp", "draft: slot %d / rows of slot %d", q.slot, r.slot);
    if (long(q.pos) + P.ND - 1 <= P.c.max_pos) continue;
    if (r.n) {
      MtpRows f = r;
      f.next.push_back(q.last);
      cache_only.push_back(std::move(f));
    }
  }
  if (!cache_only.empty()) feed(h, ldh, cache_only, false);
  P.clear_host();
  std::vector<SpecSeq*> on;  // the sequences that draft (a source row exists)
  std::vector<int> on_ix;    // … their index in seqs
  int maxp = 0;
  bool held = false;  // some sequence drafts from its held prompt row (its first drafts)
  std::vector<char> hseq;  // (P3264: which of `on` draft from their held prompt row)
  for (size_t b = 0; b < seqs.size(); b++) {
    SpecSeq& q = *seqs[b];
    const MtpRows& r = rows[b];
    q.drafts.clear(), q.conf.clear(), q.qp.clear();
    auto& z = P.sl[q.slot];
    if (long(q.pos) + P.ND - 1 > P.c.max_pos) {
      z.held = false, z.next = q.pos;
      spec.qd[q.slot].prob = false;
      continue;
    }
    const int M0 = int(P.h_ids.size());
    if (r.n == 0) {
      if (!z.held || z.next != q.pos - 1) {
        spec.qd[q.slot].prob = false;
        continue;  // no source row: no drafts this round
      }
      P.h_ids.push_back(q.last), P.h_pos.push_back(q.pos - 1), P.h_rslot.push_back(q.slot);
      P.h_hp.push_back(P.pend + size_t(q.slot) * kH), P.h_ep.push_back(nullptr);
      held = true;
      z.nonce = 0;  // a request's first drafts: its draft randomness counts from here
    } else {
      if (r.pos0 + r.n != q.pos || int(r.next.size()) != r.n - 1 || r.pos0 < 0 ||
          (!r.e.empty() && int(r.e.size()) != r.n))
        qlog::fail("mtp", "draft: slot %d rows %d + %d end ≠ q.pos − 1 = %d (or %zu next tokens, %zu image rows)",
                   q.slot, r.pos0, r.n, q.pos - 1, r.next.size(), r.e.size());
      if (r.pos0 > z.next) qlog::warn("mtp", "draft: slot %d rows from %d, drafter rows end at %ld (gap)", q.slot, r.pos0, z.next);
      for (int i = 0; i < r.n; i++) {
        P.h_ids.push_back(i + 1 < r.n ? r.next[i] : q.last), P.h_pos.push_back(r.pos0 + i), P.h_rslot.push_back(q.slot);
        P.h_hp.push_back(h + size_t(r.row + i) * ldh), P.h_ep.push_back(r.e.empty() ? nullptr : r.e[i]);
      }
    }
    z.held = false, z.next = q.pos;
    const int n = int(P.h_ids.size()) - M0, bi = int(on.size());
    for (int k = 0; k < P.ND; k++) {
      P.h_seq[size_t(k) * P.S + bi] = DsaSeq{q.slot, q.pos - 1 + k, bi, 1};
      P.h_cpos[size_t(k) * P.S + bi] = q.pos - 1 + k;
    }
    P.h_lrow.push_back(M0 + n - 1), P.h_lslot.push_back(q.slot);
    P.h_temp.push_back(q.temp), P.h_topk.push_back(q.top_k), P.h_topp.push_back(q.top_p), P.h_minp.push_back(q.min_p);
    P.h_seed.push_back(q.seed);
    const uint64_t nonce = ++z.nonce;
    for (int k = 0; k < P.ND; k++) P.h_ctr[size_t(k) * P.S + bi] = (uint64_t(uint32_t(q.pos + 1 + k))) | (nonce << 32);
    maxp = std::max(maxp, q.pos - 1);
    on.push_back(&q), on_ix.push_back(int(b));
    hseq.push_back(char(r.n == 0));  // (a held prompt row: this request's first drafts)
  }
  const int B = int(on.size()), M = int(P.h_ids.size());
  if (!B) return;
  if (M > P.c.max_rows) qlog::fail("mtp", "draft: %d step-0 rows > %d", M, P.c.max_rows);
  // the selection runs when some row of the call sees more than 2048 positions (else every row is dense)
  const long last = long(maxp) + P.ND - 1;  // the call's largest row position
  const bool sel = last + 1 > kDsaTop;
  int bucket = 0;
  if (sel) {
    long bk = 4096;
    while (bk < last + 1) bk <<= 1;
    bucket = int(std::min<long>(bk, std::max<long>(P.c.max_pos, last + 1)));
  }
  bool anyq = false, anyg = false;
  for (int b = 0; b < B; b++) anyq |= on[b]->temp > 0.f, anyg |= !(on[b]->temp > 0.f);
  if (anyq) spec.qs_alloc();
  if (spec.ndraft() < P.ND) qlog::fail("mtp", "draft: the round loop holds %d drafts a round, the chain %d", spec.ndraft(), P.ND);
  const int qnd = spec.ndraft();
  CUDA_CHECK(cudaEventRecord(P.ev0, s));
  // (test-only profiling, model.h M5F_PROF_GAPS: each piece's stream time between two events — a [gaps] line a 64 calls)
  static const bool kGaps = std::getenv(PLUS_ENV("PROF_GAPS")) != nullptr;
  static cudaEvent_t pe[16] = {};
  static double g_span = 0, g_busy = 0, g_first = 0;
  static long g_calls = 0, g_pieces = 0;
  const bool gq = kGaps && !sync_mode();
  int npe = 0;
  auto mark = [&] {
    if (!gq || npe >= 16) return;
    if (!pe[npe]) CUDA_CHECK(cudaEventCreate(&pe[npe]));
    CUDA_CHECK(cudaEventRecord(pe[npe++], s));
  };
  P.send();
  const bool gr = P.c.graphs && !P.eager && !sync_mode();
  const bool adapt = patch::on(patch::spec_adapt), grule = adapt && patch::on(patch::spec_greedy);
  const bool joint = P.cost.on();  // the round's lengths by the cost table (lengths())
  // the whole chain: a given count; P684 off; with a cost table — the full chain (lengths() picks the verified rows);
  // else rule.fixed (core/spec.h)
  int ke = kov > 0 ? std::min(P.ND, kov) : !adapt || joint ? P.NC : std::min(P.NC, std::max(1, spec.rule.fixed));
  // P3264 mtp_first1: a request's first round (its drafts from the held prompt row) verifies one draft at most — a
  // fixed count by the round's kind, never by the drafts' content (exact: the target verifies them as any drafts); a
  // call of only such rows draws only step 0
  const bool first1 = held && kov <= 0 && patch::on(patch::mtp_first1);
  if (first1 && std::all_of(hseq.begin(), hseq.end(), [](char c) { return c != 0; })) ke = std::min(ke, 1);
  std::vector<int> nk(B, ke);
  int steps = ke;
  // greedy rows' q probability = their argmax's (the rules' input: P809's stopping rule, lengths())
  P.gconf = anyg && (grule || joint);
  // P3006 mtp_len_cut: a round whose lengths come from the table (joint, not P684's call) draws the chain step by step,
  // chain step k only while lengths() could verify some sequence's draft k + 1 (model/mtp_len.h mtp_len_more: from the
  // drafts' qp so far — a stopping time; every verify length the whole chain's)
  const bool lcut = kov <= 0 && !held && joint && patch::on(patch::mtp_len_cut) && (!adapt || B > spec.rule.solo);
  if (!lcut && (kov > 0 || !adapt || B > spec.rule.solo || held)) {
    P.k_end = ke;
    auto fwd = [&] { P.forward(M, B, sel, bucket); };
    mark();
    if (gr) {
      const std::vector<long> key{B, M, ke, sel, bucket, P.head, long(P.gconf), patch::hash()};
      P.graphs.run(key, 1, P.c.graph_cap, s, fwd, [&](int) { fwd(); });
    } else {
      fwd();
    }
    mark();
    CUDA_CHECK(cudaMemcpyAsync(P.htok, P.TOK, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(P.hprb, P.PRB, size_t(P.ND) * P.S * 4, cudaMemcpyDeviceToHost, s));
  } else {
    // P684 (core/spec.h SpecRule): step 0, then chain step k only while some sequence's rule continues — each piece its
    // own graph, its drafts and q probabilities read back before the next is decided (every rank the same values);
    // P3006: the same pieces, chain step k only while lengths() could verify a draft k + 1
    P.k_end = 1;
    auto f0 = [&] { P.forward(M, B, sel, bucket); };
    mark();
    if (gr) {
      const std::vector<long> key{B, M, 1, sel, bucket, P.head, long(P.gconf), -1, patch::hash()};
      P.graphs.run(key, 1, P.c.graph_cap, s, f0, [&](int) { f0(); });
    } else {
      f0();
    }
    mark();
    P.get_step(0, B);
    std::vector<char> go(B);
    std::vector<float> qp(P.ND);
    std::vector<MtpLenSeq> lq;  // P3006: the round as lengths() will see it (the drafting sequences' qp so far)
    std::vector<float> lqp;
    // P3372 mtp_lanes (with P3006, the call's sequences > 1): chain step n draws draft n + 1 for the live rows only —
    // the sequences whose draft n + 1 lengths() picks in the round as it stands (each live sequence holding n + 1
    // drafts, each stopped one its own); the others are dead from then on (their later drafts not kept, as P684's
    // stopped rows) and their rows take a live row's routed ids (layer: kernels/mtp mtp_lane_ids) — the step reads only
    // the live rows' experts. A live row's arithmetic is its own (batch-invariant kernels): its drafts are the base's.
    // Still a stopping time (the choice reads the drawn drafts' qp and the tables), so exact speculative sampling; the
    // verify lengths are lengths()' over the drafts kept — the base's except where its deeper drafts of one sequence
    // would have made lengths() take another's draft it refused at the step's choice
    const bool lm = lcut && B > 1 && patch::on(patch::mtp_lanes);
    static const bool lmchk = std::getenv(PLUS_ENV("LMCHK")) != nullptr;  // (test-only: live rows vs the unmasked step)
    static long c_steps = 0, c_rows = 0, c_bad = 0;
    auto decide = [&](int n) {  // after n drafts: which sequences draft n + 1
      if (lcut) {
        lq.assign(seqs.size(), MtpLenSeq{});
        for (size_t i = 0; i < seqs.size(); i++) lq[i].cap = seqs[i]->cap, lq[i].prob = seqs[i]->temp > 0.f;
        lqp.assign(size_t(B) * (n + 1), 0.f);  // (qp[n]: draft n + 1's own, not drawn — never read for its own pick)
        for (int b = 0; b < B; b++) {
          float* x = lqp.data() + size_t(b) * (n + 1);
          const int d = std::min(nk[b], n);  // (P3372: a dead sequence holds its kept drafts)
          for (int i = 0; i < d; i++) x[i] = P.hprb[size_t(i) * P.S + b];
          lq[on_ix[b]].qp = x, lq[on_ix[b]].drafts = nk[b] < n ? nk[b] : n + 1;
        }
        const bool more = mtp_len_more(lq, P.cost, n);
        std::fill(go.begin(), go.end(), char(more));  // (a chain step draws every sequence's next draft)
        if (lm && more) {
          const std::vector<int> kk = mtp_lengths(lq, P.cost);
          bool any = false;
          for (int b = 0; b < B; b++) any |= bool(go[b] = char(nk[b] == n && kk[on_ix[b]] > n));
          // (the chain-cost rule can draw a step whose draft n + 1 lengths() alone does not take yet: every live row)
          if (!any)
            for (int b = 0; b < B; b++) go[b] = char(nk[b] == n);
        }
        return more;
      }
      bool any = false;
      for (int b = 0; b < B; b++) {
        if (nk[b] < n) { go[b] = 0; continue; }  // (stopped earlier)
        const bool smp = on[b]->temp > 0.f;
        if (smp || grule) {
          for (int i = 0; i < n; i++) qp[i] = P.hprb[size_t(i) * P.S + b];
          go[b] = spec.rule.next(qp.data(), n, P.NC, !smp);
        } else {
          go[b] = n < std::min(P.NC, std::max(1, spec.rule.fixed));
        }
        any |= bool(go[b]);
      }
      return any;
    };
    std::fill(nk.begin(), nk.end(), 1);
    steps = 1;
    for (int k = 1; k < P.NC && decide(k); k++) {
      bool dead = false;
      if (lm) {
        for (int b = 0; b < B; b++) P.hlv[b] = go[b], dead |= !go[b];
        CUDA_CHECK(cudaMemcpyAsync(P.LV, P.hlv, size_t(B) * 4, cudaMemcpyHostToDevice, s));
      }
      P.lanes = lm;
      auto fk = [&] { P.chain_step(k, B, sel, bucket); };
      mark();
      if (gr) {
        const std::vector<long> key{B, k, sel, bucket, P.head, long(P.gconf), -2, long(lm), patch::hash()};
        P.graphs.run(key, 1, P.c.graph_cap, s, fk, [&](int) { fk(); });
      } else {
        fk();
      }
      mark();
      P.get_step(k, B);
      if (lmchk && dead) {  // the live rows' tokens, probabilities and g rows against the same step with every row live
        std::vector<int> t1(B);
        std::vector<float> p1(B);
        std::vector<bf16> g1(size_t(B) * kH), g2(g1.size());
        for (int b = 0; b < B; b++) t1[b] = P.htok[size_t(k) * P.S + b], p1[b] = P.hprb[size_t(k) * P.S + b];
        CUDA_CHECK(cudaMemcpyAsync(g1.data(), P.step(P.G, k), g1.size() * 2, cudaMemcpyDeviceToHost, s));
        for (int b = 0; b < B; b++) P.hlv[b] = 1;
        CUDA_CHECK(cudaMemcpyAsync(P.LV, P.hlv, size_t(B) * 4, cudaMemcpyHostToDevice, s));
        fk();
        P.get_step(k, B);
        CUDA_CHECK(cudaMemcpyAsync(g2.data(), P.step(P.G, k), g2.size() * 2, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        c_steps++;
        for (int b = 0; b < B; b++) {
          if (!go[b]) continue;
          c_rows++;
          const float p2 = P.hprb[size_t(k) * P.S + b];
          if (t1[b] != P.htok[size_t(k) * P.S + b] || std::memcmp(&p1[b], &p2, 4) ||
              std::memcmp(g1.data() + size_t(b) * kH, g2.data() + size_t(b) * kH, size_t(kH) * 2))
            c_bad++;
        }
        if (P.R == 0 && c_steps % 16 == 0)
          qlog::info("lmchk", "%ld masked chain steps · %ld live rows · %ld differ from the unmasked step (token, q "
                     "probability or g row)", c_steps, c_rows, c_bad);
      }
      P.lanes = false;
      for (int b = 0; b < B; b++) nk[b] += go[b];
      steps = k + 1;
    }
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *on[b];
    Spec::QDraw& w = spec.qd[q.slot];
    w.prob = q.temp > 0.f;
    if (!w.prob) continue;
    w.t = q.temp, w.tp = q.top_p, w.mp = q.min_p, w.tk = q.top_k, w.sparse = false;
    CUDA_CHECK(cudaMemcpy2DAsync(spec.qs + size_t(q.slot) * qnd * P.V, size_t(P.V) * 4, P.LF + size_t(b) * P.V,
                                 size_t(P.S) * P.V * 4, size_t(P.V) * 4, steps, cudaMemcpyDeviceToDevice, s));
  }
  P.n_calls++, P.n_steps += steps;
  if (gdump_path() && g_gring && P.n_calls % 256 == 0) {  // (test-only: the ring's new rows → appended to the file)
    unsigned n = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n, g_gcnt, 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    n = std::min<unsigned>(n, unsigned(gd_cap()));
    if (n > g_gwr) {
      std::vector<bf16> h(size_t(n - g_gwr) * kH);
      CUDA_CHECK(cudaMemcpy(h.data(), g_gring + size_t(g_gwr) * kH, h.size() * 2, cudaMemcpyDeviceToHost));
      const std::string f = std::string(gdump_path()) + ".r" + std::to_string(P.R) + ".bin";
      if (FILE* fh = std::fopen(f.c_str(), g_gwr ? "ab" : "wb")) std::fwrite(h.data(), 2, h.size(), fh), std::fclose(fh);
      g_gwr = n;
    }
  }
  CUDA_CHECK(cudaEventRecord(P.ev1, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, P.ev0, P.ev1));
  P.last_ms = ms;
  if (gq && npe >= 2) {
    double busy = 0;
    for (int i = 0; i + 1 < npe; i += 2) {
      float t = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&t, pe[i], pe[i + 1]));
      busy += t;
      if (i == 0) g_first += t;
    }
    g_span += ms, g_busy += busy, g_calls++, g_pieces += npe / 2;
    if (g_calls % 64 == 0 && P.R == 0)
      qlog::info("gaps", "draft · %ld calls · span %.3f · pieces %.3f (first %.3f) · outside the pieces %.3f ms a call · "
                 "%.2f pieces a call", g_calls, g_span / g_calls, g_busy / g_calls, g_first / g_calls,
                 (g_span - g_busy) / g_calls, double(g_pieces) / g_calls);
  }
  for (int b = 0; b < B; b++) {
    const int n = first1 && hseq[b] ? std::min(nk[b], 1) : nk[b];  // (P3264)
    on[b]->drafts.resize(n), on[b]->qp.resize(n);
    for (int k = 0; k < n; k++) {
      on[b]->drafts[k] = P.htok[size_t(k) * P.S + b];
      on[b]->qp[k] = P.hprb[size_t(k) * P.S + b];
    }
  }
}

std::vector<int> Mtp::lengths(const std::vector<SpecSeq*>& seqs) const {
  std::vector<MtpLenSeq> q(seqs.size());
  for (size_t b = 0; b < seqs.size(); b++) {
    const SpecSeq& x = *seqs[b];
    q[b] = MtpLenSeq{x.qp.data(), int(std::min(x.drafts.size(), x.qp.size())), x.cap, x.temp > 0.f};
    if (x.qp.empty() && !x.drafts.empty())  // (spec_round_copy: copied tokens — the chain's drafts carry qp)
      q[b].copy = true, q[b].drafts = int(x.drafts.size());
  }
  return mtp_lengths(q, p_->cost);
}

void Mtp::counts(long* calls, long* steps, bool reset) {
  auto& P = *p_;
  *calls = P.n_calls, *steps = P.n_steps;
  if (reset) P.n_calls = P.n_steps = 0;
}

void Mtp::set_chain(int n) {
  auto& P = *p_;
  if (n < 0 || n > P.ND) qlog::fail("mtp", "set_chain: %d drafts (1 … %d, 0 = all)", n, P.ND);
  P.NC = n ? n : P.ND;
}

void Mtp::set_cost(const MtpCost& c) {
  if (c.on() && c.ms.size() < size_t(c.rmax + 1)) qlog::fail("mtp", "set_cost: %zu ms for rmax %d", c.ms.size(), c.rmax);
  p_->cost = c;
}

void Mtp::reset(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S || q < 0) qlog::fail("mtp", "reset: slot %d at %ld", slot, q);
  P.sl[slot] = Impl::Slot{};
  P.sl[slot].next = q;
}

void Mtp::rewind(int slot, long q) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S) qlog::fail("mtp", "rewind: slot %d", slot);
  auto& z = P.sl[slot];
  if (z.next > q || (z.held && z.next >= q)) z.next = q, z.held = false;
}

void Mtp::hold(int slot, long pos, const bf16* h) {
  auto& P = *p_;
  if (slot < 0 || slot >= P.S || pos < 0) qlog::fail("mtp", "hold: slot %d at %ld", slot, pos);
  CUDA_CHECK(cudaMemcpyAsync(P.pend + size_t(slot) * kH, h, kH * 2, cudaMemcpyDeviceToDevice, P.st()));
  auto& z = P.sl[slot];
  z.held = true, z.next = pos;
}

void Mtp::drop_graphs(bool keep_pinned) {
  if (keep_pinned) p_->graphs.drop_unpinned();
  else p_->graphs.clear();
}
void Mtp::pin_graphs() { p_->graphs.pin(); }
size_t Mtp::graphs_held() const { return p_->graphs.held(); }
size_t Mtp::graph_cap() const { return p_->c.graph_cap; }

// ---- tests -----------------------------------------------------------------------------------------------------------
const float* Mtp::t_logits(int k) const { return p_->LF + size_t(k) * p_->S * p_->V; }
const bf16* Mtp::t_u(int k) const { return p_->step(p_->UC, k); }
const bf16* Mtp::t_att(int k) const { return p_->step(p_->ATT, k); }
const bf16* Mtp::t_r(int k) const { return p_->step(p_->RR, k); }
const bf16* Mtp::t_g(int k) const { return p_->step(p_->G, k); }
void Mtp::t_eager(bool on) { p_->eager = on; }
void Mtp::t_head(int h) {
  p_->head = h;  // (kMtpHeadDraft without output_draft in the pack: head_step reads the target's — the drafter's fallback)
}
double Mtp::t_last_ms() const { return p_->last_ms; }

}  // namespace PLUS_NS

// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Mistral 5 Flash's hook on the common pass
// (kernels/lp/lp.h). The head is the step's head.lm op's (layer.cc): `output` as the pack stores it (the FITQ 2.0 pack:
// fq6, no output rotation; our EXL3 pack: 6 bits) through qlinear (load.cc: kernels/fitq / kernels/exl3) at the dec kind
// — the decode logits' form under every server.fitq_act (a16 and the default a8_prefill: A16, the prompt kind alone is
// A8; a8: A8 as decode), fp32 logits, no soft cap (docs/model.md "Dense FFN, head"); a row's bits
// never depend on the rows beside it — over hidden(), the final norm's rows (the readout read + norm, wr.ffn of block
// 51) every step leaves for all its rows on both ranks (a P261 SP step's own halves all-gathered before the head; the
// drafter reads the same rows). No prompt step skips rows' work: no prompt_lp_next. This rank's vocabulary half
// [131072 · rank, +131072) — the records' one row gather puts the halves together in rank order. The main stream's
// workspace (ews(0)) is sized for the head at logit_rows rows (model.cc): calls of at most that many.
#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_) {  // (link.py REQUEST_ERRORS: that request ends, the ranks go on)
    char e[160];
    std::snprintf(e, sizeof e, "request error · prompt_lp: rows %d … %zu of the last step's %d", row0,
                  row0 + targets.size(), M_);
    throw std::runtime_error(e);
  }
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    const int cap = std::max(1, c_.logit_rows);
    for (int o = 0; o < n; o += cap)
      qlinear(W_.head, kExl3Dec, HN_ + size_t(r0 + o) * kHidden, std::min(cap, n - o), kHidden,
              y + size_t(o) * kVocabHalf, s, ews(0));
  }, row0, targets, top, s_);
}

// *opt* logit_bias / tok_lp / tok_lp_out (kernels/lp/tok_lp.h): the step's logit rows as step() leaves them — LOG's full
// rows (the head's halves gathered: both ranks the same rows), or (P812) LOGH's half rows a part verify kept; logit
// row r is step row lr_[r], its slot rslot_[lr_[r]]. The drafter's head writes its own buffers: never here.
TokLp& Engine::tok_lp() {
  if (!tl_) tl_ = std::make_unique<TokLp>(c_.slots, c_.logit_rows, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return *tl_;
}

LpOut Engine::tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top) {
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return tok_lp().records(*lp_, rows, targets, top, s_);
}

}  // namespace PLUS_NS

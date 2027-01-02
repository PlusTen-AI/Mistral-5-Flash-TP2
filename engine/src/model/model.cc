// model.cc — the Mistral 5 Flash engine on this rank (contract: model.h): weights, buffers, caches (core/cache), the
// step's host inputs and scheduling (eager base; derived: the decode path's step graph with prefetches and parts,
// prefill lanes), the GDP verify records, the drafter hooks, the memory bounds. Mistral 5 Nano's model.cc with Flash's
// shapes and the EXL3 workspaces (DeepSeek-V4.1's form: one a stream id, sized at load for the largest call on it).
//
// Decided (Nano S3 12-18, kept for Flash):
//   · caches (KV FP8, split by position — dsa.md): a DSA layer's 528-byte KV rows and its indexer keys (64-token blocks
//     of 8448 B) live on the owner of their 256-token page (rank (t >> 8) & 1), each rank's pages contiguous a slot
//     (core/cache split kinds: the slot stride a whole number of pages); the GDP state blobs (S + conv, 739,840 B a
//     layer a slot at 20 heads a rank) with record-mode verify rows (core/cache.h: commit stores keep, the next verify /
//     step replays it). A token: 12 × (528 + 132) / 2 = 3,960 B a rank; a slot's GDP state 28.2 MiB + records 45.4 MiB
//     a rank, at start.
//   · DSA under the split: each rank attends all 32 heads over the selected tokens it owns → fp32 partial + lse, both
//     ranks' gathered (32 KiB + 128 B a row) and merged exactly on both → wo replicated (the reference's one GEMM, no
//     all-reduce). The lists: each rank's top-2048 of its own tokens gathered (16 KiB a row), the exact merge.
//   · the head's logits fp32 (EXL3 6 bits, fp32 sums: the official head_dtype float32 on our pack's head).
//   · memory (plan.md §7): step graphs at most graph_cap (LRU; none below the hard floor), the warm-up's graphs counted
//     and the rest reserved by the post-load check; every workspace and slot state made at start; taps (tests) only
//     beyond that.
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <malloc.h>
#include <type_traits>

#include "core/iface.h"
#include "core/log.h"
#include "core/mem.h"
#include "core/stage.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
constexpr long kSlack = 64;  // positions mapped past a reservation (core/cache.h)
// P4981 pf_lane_fit: a lane's rows at least (common kernels/fitq kCacheRows: the A8 prompt GEMMs' decode cache floor)
constexpr int kLaneFit = 2048;
// idx_select's max_pos of a step: rounded up so that a decode graph serves 16K positions (the lists are exact, the
// bound only sizes the grid / workspace and picks among paths that give the same list — dsa.md)
int pos_bucket(int p, long cap) { return int(std::min<long>(((long(p) >> 14) + 1) << 14, cap)); }
template <class T>
T* dmalloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < 1 || c_.ndraft < 1 || c_.ndraft > kMtpDrafts)
    qlog::fail("model", "config: %d slots, ctx %ld, %d rows, %d logit rows, %d drafts", c_.slots, c_.ctx, c_.max_rows,
               c_.logit_rows, c_.ndraft);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  const double mem0 = mem_available_gib(false);
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&rd_s_, cudaStreamNonBlocking));  // (P4880)
  for (auto& e : rd_ev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  // server.fitq_act "a16" (README's option; init's fitq_set_act runs before the engine): the prompt steps' given A8
  // operands — P4827 pf_gdp_a8 / P4828 pf_ffn_a8 (gdp.inq / w1q on A / FN's int8 rows) and P4861 gdp_owo (gdp.wo's whole
  // wo on gdp.q8's int8 CORE) — exist only in the A8 prompt form (common fitq: a FitqOp8 is taken under
  // a8_for(kExl3Prefill) alone), so under a16 every prompt step failed (gdp.wo's qlog::fail; an SP lane's gdp.inq / w1q).
  // Off there, before the load (no whole wo loaded): every prompt row takes the base calls on A / FN and gdp.wo's input
  // halves + the all-reduce — the a8 forms keep their patch state (no change to their bits)
  if (!fitq_model().a8 && !fitq_model().a8_pf) {
    const bool was = patch::on(patch::pf_gdp_a8) || patch::on(patch::pf_ffn_a8) || patch::on(patch::gdp_owo);
    patch::set(patch::pf_gdp_a8, false), patch::set(patch::pf_ffn_a8, false), patch::set(patch::gdp_owo, false);
    if (was) qlog::info("model", "rank %d · fitq_act a16: P4827 / P4828 / P4861 off (A8 prompt operands)", c_.rank);
  }
  qlog::info("model", "rank %d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  // lazy NCCL (core/comm.h): every collective of this engine takes the RDMA transport (P001 rdma_ar + P076
  // rdma_gather; all_ranks' and the spec agree's small gathers in 8-byte parts) — NCCL is made only if one ever falls back
  Comm::set_lazy_nccl(patch::on(patch::rdma_ar) && patch::on(patch::rdma_gather));
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port);
  pc_ = std::make_unique<CommP>(*comm_);
  W_ = load_model(*w_, LoadOpts{});
  {  // P4861: the whole wo in every GDP block (the same on every rank: the same table and patch state)
    int ng = 0, nw = 0;
    for (const BlockW& B : W_.blocks)
      if (!B.dsa) ng++, nw += B.g.wof.fitq();
    owo_loaded_ = ng && nw == ng;
    if (nw) qlog::info("model", "rank %d · P4861 gdp_owo: the whole gdp.wo in %d of %d GDP blocks", c_.rank, nw, ng);
  }  // (the MTP layer: the drafter's own upload below)

  // ---- workspaces (load time, whatever the patch state)
  const int MR = c_.max_rows;
  msc_ = moe_scratch(MR, patch::on(patch::pf_arena));  // (P4821: its prompt-size xh / xd / y in the arena)
  {  // EXL3 / FITQ workspaces (qws_bytes: the linear's library): one a stream id of the plans (Nano's plans use the main stream only: sid 0) at the largest call
     // on it — every trunk linear at max_rows, the P1320 groups (GDP q | k | v | z, DSA q | k | v) at the decode rows,
     // the head at the logit rows (DeepSeek-V4.1's model.cc: a workspace is scratch, its size changes no call)
    size_t b = qws_bytes(W_.head, c_.logit_rows);
    for (const BlockW& B : W_.blocks) {
      std::vector<const QLin*> v;
      if (B.dsa && B.d.split) {  // (P4860's layout: the halves' calls and groups)
        const DsaW& d = B.d;
        v = {&d.qh[0], &d.qh[1], &d.wk, &d.wv, &d.oh[0], &d.oh[1], &d.iq};
        const QLin* g[4] = {&d.qh[0], &d.qh[1], &d.wk, &d.wv};
        const QLin* g1[3] = {&d.qh[c_.rank], &d.wk, &d.wv};
        const QLin* g2[2] = {&d.oh[0], &d.oh[1]};
        b = std::max({b, qws_bytes_n(g, 4, kDecMaxRows), qws_bytes_n(g1, 3, kDecMaxRows), qws_bytes_n(g2, 2, kDecMaxRows)});
        // (P4866 dsa_wo_tp2: wo's calls with the K cut — FITQ A8's centre sums a part each)
        for (const QLin* w : {&d.oh[0], &d.oh[1], &d.wo}) {
          QLin q = *w;
          if (q.fitq()) q.f.kcut = kDsaQ / 2, b = std::max(b, qws_bytes(q, MR));
        }
      } else if (B.dsa) {
        v = {&B.d.wq, &B.d.wk, &B.d.wv, &B.d.wo, &B.d.iq};
        const QLin* g[3] = {&B.d.wq, &B.d.wk, &B.d.wv};
        b = std::max(b, qws_bytes_n(g, 3, kDecMaxRows));
      } else {
        v = {&B.g.wq, &B.g.wk, &B.g.wv, &B.g.wz, &B.g.wo};
        if (B.g.wof.fitq()) v.push_back(&B.g.wof);  // (P4861: the whole wo's row-owned calls)
        const QLin* g[4] = {&B.g.wq, &B.g.wk, &B.g.wv, &B.g.wz};
        b = std::max(b, qws_bytes_n(g, 4, kDecMaxRows));
      }
      if (B.ffn == 'd') v.push_back(&B.f.w1), v.push_back(&B.f.w2);
      if (B.ffn == 'm') v.push_back(&B.m.down), v.push_back(&B.m.up), v.push_back(&B.m.sh1), v.push_back(&B.m.sh2);
      if (B.ffn == 'm' && B.m.rsplit) {  // (P4862's halves: the calls and the pair)
        const QLin* g2[2] = {&B.m.dh[0], &B.m.dh[1]};
        b = std::max(b, qws_bytes_n(g2, 2, kDecMaxRows));
        v.push_back(&B.m.dh[0]), v.push_back(&B.m.dh[1]);
      }
      if (B.ffn == 'm' && B.m.usplit) {  // (P4870's halves: the calls and the pair)
        const QLin* g2[2] = {&B.m.uh[0], &B.m.uh[1]};
        b = std::max(b, qws_bytes_n(g2, 2, kDecMaxRows));
        v.push_back(&B.m.uh[0]), v.push_back(&B.m.uh[1]);
      }
      for (const QLin* x : v) b = std::max(b, qws_bytes(*x, MR));
    }
    exl3_ws_bytes_ = b;
    bool any_exl3 = W_.head.fitq() ? false : !W_.head.empty();  // (EXL3 linears in this load: the old pack format)
    for (const BlockW& B : W_.blocks)
      for (const QLin* x : {&B.g.wq, &B.g.wk, &B.g.wv, &B.g.wz, &B.g.wo, &B.d.wq, &B.d.wk, &B.d.wv, &B.d.wo, &B.d.iq,
                            &B.f.w1, &B.f.w2, &B.m.down, &B.m.up, &B.m.sh1, &B.m.sh2})
        any_exl3 |= !x->empty() && !x->fitq();
    exl3_ws_.push_back(dmalloc<uint8_t>(b));
    // side stream 1 (P4681 moe_route_side: moe.down off the main chain, up to kDecMaxRows rows): its own workspace
    size_t bs = 0;
    for (const BlockW& B : W_.blocks)
      if (B.ffn == 'm') bs = std::max(bs, qws_bytes(B.m.down, kDecMaxRows));
    exl3_ws_.push_back(dmalloc<uint8_t>(std::max<size_t>(bs, 256)));
    // side stream 2 (P4682 dsa_idx_side: dsa.iq off the main chain): its own workspace
    size_t bi = 0;
    for (const BlockW& B : W_.blocks)
      if (B.dsa) bi = std::max(bi, qws_bytes(B.d.iq, kDecMaxRows));
    exl3_ws_.push_back(dmalloc<uint8_t>(std::max<size_t>(bi, 256)));
    // side stream 3 (P4683 shared_side: sh.w1 off the main chain): its own workspace
    size_t bh = 0;
    for (const BlockW& B : W_.blocks)
      if (B.ffn == 'm') bh = std::max(bh, qws_bytes(B.m.sh1, kDecMaxRows));
    exl3_ws_.push_back(dmalloc<uint8_t>(std::max<size_t>(bh, 256)));
    // exl3_init: the EXL3 kernels' shared-memory opt-ins — every call opts in lazily too, so with no EXL3 linear
    // (the FITQ pack) it only loaded their modules (the driver's host images: C–D 12-31, with --no-compress, the
    // workspaces stage's host heap 0.64 → 0.22 GiB a rank)
    if (any_exl3) exl3_init();
    fitq_init();
    qlog::info("model", "rank %d · EXL3 / FITQ workspace %.1f MiB", c_.rank, b / double(1 << 20));
    // the A8 prompt decode cache (kernels/fitq fitq_dcache_init, server.fitq_act a8 / a8_prefill): the largest set of
    // trunk linears one sublayer calls (a lane segment's: the prefill lanes' later calls find them decoded), in · out
    // bytes each — on the main stream (the plans' stream id 0)
    if (fitq_model().a8 || fitq_model().a8_pf) {
      size_t dc = 0;
      auto sz = [](std::initializer_list<const QLin*> v) {
        size_t n = 0;
        for (const QLin* x : v)
          if (x->fitq()) n += fitq_dcache_bytes(x->f);  // (the cache takes K ≥ 3072 only, ≥ 2048 under P1410)
        return n;
      };
      for (const BlockW& B : W_.blocks) {
        dc = std::max(dc, B.dsa && B.d.split ? sz({&B.d.qh[0], &B.d.qh[1], &B.d.wk, &B.d.wv, &B.d.oh[0], &B.d.oh[1], &B.d.iq})
                          : B.dsa ? sz({&B.d.wq, &B.d.wk, &B.d.wv, &B.d.wo, &B.d.iq})
                                : sz({&B.g.wq, &B.g.wk, &B.g.wv, &B.g.wz, &B.g.wo}));
        if (B.ffn == 'd') dc = std::max(dc, sz({&B.f.w1, &B.f.w2}));
        if (B.ffn == 'm')
          dc = std::max(dc, B.m.usplit ? sz({&B.m.down, &B.m.uh[0], &B.m.uh[1], &B.m.sh1, &B.m.sh2})
                                       : sz({&B.m.down, &B.m.up, &B.m.sh1, &B.m.sh2}));
      }
      if (dc) dc += size_t(16) << 10;  // (each entry rounded up to 256 bytes)
      fitq_dcache_init(dc, s_);
      if (dc) qlog::info("model", "rank %d · FITQ A8 prompt decode cache %.1f MiB", c_.rank, dc / double(1 << 20));
    }
  }
  dsa_ws_ = dmalloc<uint8_t>(dsa_ws_bytes());

  // ---- caches
  if (patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank);
  k_kv_ = cache_->pos_kind("dsa_kv", kDsaRow, kDsaLayers, 1, kDsaPage, 2);
  // keys: one row = a 64-token block (64 × 128 e4m3 in MMA order + 64 fp32 scales), 4 rows a 256-token page
  k_keys_ = cache_->pos_kind("dsa_keys", size_t(64) * kIdxKeyRow, kDsaLayers, 64, kDsaPage / 64, 2);
  k_gdp_ = cache_->state_kind("gdp", gdp_state_bytes(), kGdpLayers, 0, gdp_rec_row_bytes(), kGdpRecRows);
  {  // the indexer's select workspace: at least one row at the context, else what idx_ws_mib allows (it runs passes)
    const size_t one = idx_ws_bytes(1, int(c_.ctx + kSlack), 2, true);
    idx_ws_bytes_ = std::max(one, std::min(idx_ws_bytes(MR, int(c_.ctx + kSlack), 2, true), c_.idx_ws_mib << 20));
    k_idxws_ = cache_->workspace("idx_select", idx_ws_bytes_, 1, 1);
  }
#if M5F_MTP
  if (c_.mtp) {  // the drafter: its caches with the target's (model/mtp.h, the mtp stream; GLM-5.3-Flash's frame)
    MtpCfg mc;
    mc.rank = c_.rank, mc.tp = 2, mc.slots = c_.slots, mc.max_pos = c_.ctx, mc.slack = kSlack, mc.ndraft = c_.ndraft;
    MtpShared sh;
    sh.embed = W_.embed, sh.vocab_off = c_.rank * kVocabHalf, sh.vocab_rows = kVocabHalf, sh.vocab = kVocab;
    sh.head = &W_.head, sh.comm = pc_.get(), sh.s = s_;
    mtp_ = new Mtp(mc, sh);
    mtp_->declare(*cache_);
  }
#else
  if (c_.mtp) qlog::warn("mtp", "the drafter (model/mtp.cc) is not in this build: no drafts");
#endif
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on both ranks;
                // kv_pool_init sizes it by the free memory (the server)
    const auto f = all_ranks(*comm_, float(mem_available_gib(false)), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 16;
    if (double(want) * 2 / 1024 > double(std::min(f[0], f[1])) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 16;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  idx_ws_ = cache_->ws(k_idxws_, 0);
#if M5F_MTP
  if (mtp_) mtp_->bind(*cache_);
#endif
  kv_.resize(kDsaLayers), keys_.resize(kDsaLayers);
  for (int l = 0; l < kDsaLayers; l++) {
    // this rank's rows: local index u of slot s at base + s · stride + u · row (core/cache: a split kind's local pages
    // contiguous a slot, the slot stride a whole number of pages)
    const long p_own = long(kDsaPage) * c_.rank;
    DsaKv& v = kv_[l];
    v.kv = cache_->row_at(k_kv_, l, 0, p_own), v.rank = c_.rank, v.nrank = 2;
    DsaKeys& k = keys_[l];
    k.keys = cache_->row_at(k_keys_, l, 0, p_own), k.rank = c_.rank, k.nrank = 2;
    if (c_.slots > 1) {
      const long long st = cache_->row_at(k_kv_, l, 1, p_own) - v.kv;
      const long long sk = cache_->row_at(k_keys_, l, 1, p_own) - k.keys;
      if (st % kDsaRow || sk % (64L * kIdxKeyRow)) qlog::fail("model", "DSA cache strides %lld / %lld", st, sk);
      v.slot_rows = long(st / kDsaRow), k.slot_blocks = long(sk / (64L * kIdxKeyRow));
    } else {
      v.slot_rows = long((c_.ctx + kSlack) / 2 + 2 * kDsaPage), k.slot_blocks = v.slot_rows / 64;
    }
    // P4820: the row split codes a cache row below kRsCacheRows (dsa.cu rs_code)
    if (long(c_.slots) * v.slot_rows >= kRsCacheRows || c_.max_rows > kRsMaxPos) rs_ok_ = false;
  }
  if (rs_ok_ && patch::on(patch::dsa_rsplit)) rs_alloc();
  if (rs_ok_ && patch::on(patch::dsa_rsplit) && patch::on(patch::dsa_fk)) fk_alloc();
  {  // P4870 (layer.cc): every MoE block's up and every DSA block's wq / wo in their split layouts, TP2
    lat_ok_ = pc_ && pc_->world() == 2;
    for (const BlockW& B : W_.blocks)
      if ((B.ffn == 'm' && !B.m.usplit) || (B.dsa && !B.d.split)) lat_ok_ = false;
  }  // (P4820: before the server's pool; else at its first step)
  hold_ = dmalloc<bf16>(size_t(c_.slots) * kHidden);
  d_vrows_ = dmalloc<int>(c_.max_rows);  // (vision: a prompt step's given rows)
  d_zrow_ = dmalloc<bf16>(kHidden);        // (vision: the drafter's image-token row on the rank without the output)
  CUDA_CHECK(cudaMemset(d_zrow_, 0, kHidden * 2));
  {
    std::vector<int> io(c_.max_rows);
    for (int i = 0; i < c_.max_rows; i++) io[i] = i;
    d_iota_ = dmalloc<int>(c_.max_rows);
    CUDA_CHECK(cudaMemcpy(d_iota_, io.data(), io.size() * 4, cudaMemcpyHostToDevice));
  }
  hold_pos_.assign(c_.slots, -1);
  kv_gen_.assign(c_.slots, 0);
  cache_->flush = [this](const std::vector<int>& sl, cudaStream_t) { flush_gdp(sl); };
  {  // the GDP state / record tables [layer][slot]
    const int S = c_.slots;
    std::vector<GdpState> st(size_t(kGdpLayers) * S);
    std::vector<GdpRec> rc(size_t(kGdpLayers) * S);
    for (int l = 0; l < kGdpLayers; l++) {
      const StateView v = cache_->state(k_gdp_, l);
      const RecView r = cache_->rec(k_gdp_, l);
      for (int s = 0; s < S; s++) {
        st[size_t(l) * S + s] = gdp_state_at(v.page(s, 0));
        rc[size_t(l) * S + s] = gdp_rec_at(r.at(s, 0));
      }
    }
    d_gst_tbl_ = dmalloc<GdpState>(st.size()), d_grec_tbl_ = dmalloc<GdpRec>(rc.size());
    CUDA_CHECK(cudaMemcpy(d_gst_tbl_, st.data(), st.size() * sizeof(GdpState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grec_tbl_, rc.data(), rc.size() * sizeof(GdpRec), cudaMemcpyHostToDevice));
    d_fst_ = dmalloc<GdpState*>(size_t(kGdpLayers) * S), d_frec_ = dmalloc<GdpRec*>(size_t(kGdpLayers) * S);
    d_fn_ = dmalloc<int>(S);
  }
  alloc_buffers();
  if (Vision::present(*w_)) {  // (the table's part: each rank a column half of every layer, rank 1 the adapter — vision.h)
                               // its call buffers in the step's DSA activations, free between steps
    Bufs& b = *b_;
    Vision::Init vi;
    vi.w = w_.get(), vi.s = s_, vi.stage_rows = MR;
    // the column split's gathers: the transport's row all-gather (copies: exact)
    vi.rank = c_.rank;
    vi.gather = [this](const AgPiece* p, int np, int M) { comm_->all_gather_rows(p, np, M, s_); };
    vi.gather_async = [this](const AgPiece* p, int np, int M) { return comm_->all_gather_rows_async(p, np, M, s_); };
    vi.join = [this](int t) { comm_->join(t, s_); };
    vi.donors = {{b.PART2, size_t(MR) * 2 * kDsaHeads * kDsaDim * 4}, {b.CAND2, size_t(MR) * 2 * kDsaLd * sizeof(DsaCand)},
                 {b.PART, size_t(MR) * kDsaHeads * kDsaDim * 4}, {b.CAND, size_t(MR) * kDsaLd * sizeof(DsaCand)},
                 {b.IDX, size_t(MR) * kDsaLd * 4}};
    vis_ = std::make_unique<Vision>(vi);
    if (vis_->split() == 2 && vis_->has_out() != (c_.rank == 1))
      qlog::fail("vision", "rank %d: the column split's adapter belongs on rank 1", c_.rank);
  }
#if M5F_MTP
  if (mtp_) mtp_->upload(*w_);
#endif
  weights_done(w_);  // (the shards' pages dropped: GB10's device memory comes out of the same pool)
  build_program();
  // P350 windows 0 / 1 / 2 (run_step) at 4 MiB, 3 µs, 230 GB/s — A–B 12-29 m5f-r3-async g2 (step_prof --ab, one load,
  // verify 1 / 2 / 4 / 8 rows): 16 MiB each 36.65 / 42.74 / 48.36 / 64.96 ms → 4 MiB 34.92 / 41.72 / 47.27 / 63.67
  // (off 35.82 / 42.52 / 48.43 / 64.28; 2 or 8 MiB, or windows 1 / 2 at 0, no better): a window larger than what a
  // collective's wait hides competes with the next ops for DRAM
  prog_.init(pc_.get(), s_, {4, 4, 4, 3, 230});
  cache_->streams({s_});
  hist_.assign(c_.slots, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::string vpart = !vis_ ? std::string("none here")
                            : vis_->split() == 1 ? std::string("here")
                                                 : std::string("column half") + (vis_->has_out() ? " + adapter" : "");
  qlog::ok("model", "rank %d ready · weights %.2f GiB · %d slots × %ld positions · %d rows a step · %d logit rows · "
           "KV pool %zu chunks · vision %s · MTP %s · MemAvailable %.2f → %.2f GiB", c_.rank, W_.bytes / double(1 << 30),
           c_.slots, c_.ctx, MR, c_.logit_rows, cache_->total_chunks(), vpart.c_str(),
           has_drafter() ? "on" : "off", mem0, mem_available_gib(false));
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
#if M5F_MTP
  delete mtp_;
  mtp_ = nullptr;
#endif
  vis_.reset();
  cache_.reset();
  pool_.reset();
  si_.destroy();
  free_model(W_);
  for (void* p : exl3_ws_) cudaFree(p);
  exl3_ws_.clear();
  if (msc_) moe_scratch_free(msc_);
  if (ecnt_) cudaFree(ecnt_);
  for (void* p : {(void*)hold_, dsa_ws_, (void*)rs_stage_, (void*)fk_own_, (void*)d_fkseq_, (void*)d_gst_tbl_, (void*)d_grec_tbl_, (void*)d_fst_, (void*)d_frec_,
                  (void*)d_fn_, (void*)d_vrows_, (void*)d_zrow_, (void*)d_iota_, (void*)d_tap_rows_, tap_gather_})
    if (p) cudaFree(p);
  for (void* p : bufmem_) cudaFree(p);  // (alloc_buffers': the shared buffers, both layouts' sets, P4821's arena)
  bufmem_.clear();
  if (b_ && b_->GO) cudaFree(b_->GO);  // (taps)
  for (auto& [n, t] : taps_) cudaFree(t.d);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
  if (rd_s_) cudaStreamDestroy(rd_s_);
  for (auto& e : rd_ev_)
    if (e) cudaEventDestroy(e);
}

namespace {
// P4821 pf_arena's members (model.h lay_), in Bufs: the field, its program buffer (none: −1 — LSE / LSE2 / CNT ride with
// PART / PART2 / IDX), its row bytes in the base layout and the widest row a decode-kind step gives it (P4870's SF / U /
// RP rows), and its arena zone. A prompt plan runs on one main stream (core/program); a lanes plan runs a segment —
// the ops between two collectives or kWhole calls — lane by lane, every lane's before the next segment's first, and
// joins a collective before the first later call on its rows. So two buffers may share bytes when no segment holds a
// live use of both (lanes own different rows of each, at different strides). The zones and when they are live:
//   late   DSA: PART, LSE, PART2, LSE2, O — dsa.attn → dsa.omerge → dsa.wo (the SP run that ends with wr.attn)
//   gdp    GDP: Y, DB, CORE — gdp.in → gdp.core → gdp.wo (and the run after it, should wo become row-owned)
//   ffn    H1, F, SF, RP, RN, RT — the experts (kWhole) / w1 (after FN's gather) … wr.ffn, whose SP run also holds the
//          next block's routing and may hold its mixer's front (a DSA front's SP ops: P4836)
//   c      C — wr.ffn / wr.attn / wr.init … moe.router / moe.down (that same run)
//   front  DSA: QKV, CAND, CAND2, IDX, CNT, QN, IQ, KW, Q8, WQ — dsa.qkv … dsa.attn (P4836's KVP: PART's first rows)
//   fn, u  FN — wr.attn … w1; U — gdp.wo / dsa.wo … wr.attn
//   qa     P4827 / P4828 (prompt only): QA8 — gdp.a8 (the FFN's last SP run) … gdp.inq, ffn.a8 (wr.attn's run) … w1q
//          (across the experts); DBF — gdp.db (that SP run) … gdp.core. Never with front: a DSA block writes QA8
//          after dsa.attn, and its front's SP run follows w1q
//   moe    the routed experts' xh / xd / y (kernels/moe moe_scratch_ext): inside the experts call (kWhole) only
// Offsets: late and gdp from 0 (GDP and DSA are different blocks), ffn from gdp's end (a GDP front may share a run
// with the FFN's end), c from ffn's end, front from the largest of those ends (live with the FFN's end and C; dsa.attn
// reads it while it writes late), fn and u from front's start (front is dead after dsa.attn; FN and U live with late,
// gdp and each other — never with ffn or c), qa after them, moe after qa (front's rest, dead in the experts). Only the FFN's zone shares bytes with a mixer's (late) across a block
// boundary: an FFN run beside the mixer (experts on a side stream in prompt plans) needs ffn moved past front
enum LayZ { kZLate, kZGdp, kZFfn, kZC, kZFront, kZFn, kZU, kZQa };
struct LayMem {
  void** (*f)(Engine::Bufs&);
  int Engine::Bufs::*id;
  size_t row, drow;
  LayZ z;
};
#define LAYM(F, ID, ROW, DROW, Z) \
  LayMem { [](Engine::Bufs& b) { return reinterpret_cast<void**>(&b.F); }, ID, size_t(ROW), size_t(DROW), Z }
const LayMem* lay_mem() {
  using B = Engine::Bufs;
  constexpr size_t H = kHidden, PR = size_t(kDsaHeads) * kDsaDim, Cd = sizeof(DsaCand);
  static const LayMem m[] = {  // (zone by zone, in the order they are laid out)
      LAYM(PART, &B::bPART, PR * 4, PR * 4, kZLate),
      LAYM(LSE, nullptr, kDsaHeads * 4, kDsaHeads * 4, kZLate),
      LAYM(PART2, &B::bPART2, 2 * PR * 4, 2 * PR * 4, kZLate),
      LAYM(LSE2, nullptr, 2 * kDsaHeads * 4, 2 * kDsaHeads * 4, kZLate),
      LAYM(O, &B::bO, kDsaQ * 2, kDsaQ * 2, kZLate),
      LAYM(Y, &B::bY, kGdpYN * 2, kGdpYN * 2, kZGdp),
      LAYM(DB, &B::bDB, kGdpDB * 2, kGdpDB * 2, kZGdp),
      LAYM(CORE, &B::bCORE, kGdpCore * 2, kGdpCore * 2, kZGdp),
      LAYM(OQS, &B::bOQS, kGdpOqSlot, kGdpOqSlot, kZGdp),  // (P4861: gdp.q8 → its exchange → gdp.wo, in gdp's run)
      LAYM(OQ8, &B::bOQ8, kGdpOqRow, kGdpOqRow, kZGdp),
      LAYM(H1, &B::bH1, kFfnHidR * 2, kFfnHidR * 2, kZFfn),
      LAYM(F, &B::bF, H * 2, H * 2, kZFfn),
      LAYM(SF, &B::bSF, kSfJoin * 2, std::max(kSfJoin, kSfUp) * 2, kZFfn),
      LAYM(RP, &B::bRP, kMoeLatent * 2, 2 * kMoeLatent * 2, kZFfn),
      LAYM(RN, &B::bRN, kMoeLatent * 2, kMoeLatent * 2, kZFfn),
      LAYM(RT, &B::bRT, H * 2, H * 2, kZFfn),
      LAYM(C, &B::bC, H * 2, H * 2, kZC),
      LAYM(QKV, &B::bQKV, kQkvN * 2, kQkvN * 2, kZFront),
      LAYM(CAND, &B::bCAND, kDsaLd * Cd, kDsaLd * Cd, kZFront),
      LAYM(CAND2, &B::bCAND2, 2 * kDsaLd * Cd, 2 * kDsaLd * Cd, kZFront),
      LAYM(IDX, &B::bIDX, kDsaLd * 4, kDsaLd * 4, kZFront),
      LAYM(CNT, nullptr, 4, 4, kZFront),
      LAYM(QN, &B::bQN, H * 2, H * 2, kZFront),
      LAYM(IQ, &B::bIQ, kIqN * 2, kIqN * 2, kZFront),
      LAYM(KW, &B::bKW, kIkwN * 2, kIkwN * 2, kZFront),
      LAYM(Q8, &B::bQ8, kIqN, kIqN, kZFront),
      LAYM(WQ, &B::bWQ, kIdxHeads * 4, kIdxHeads * 4, kZFront),
      LAYM(FN, &B::bFN, H * 2, H * 2, kZFn),
      LAYM(U, &B::bU, H * 2, std::max(H, size_t(kUJoin)) * 2, kZU),
      LAYM(QA8, &B::bQA8, kQa8Row, kQa8Row, kZQa),
      LAYM(DBF, &B::bDBF, kDbfN * 2, kDbfN * 2, kZQa),
  };
  static_assert(sizeof(m) / sizeof(m[0]) == Engine::kLayN, "model.h kLayN");
  return m;
}
#undef LAYM
// a decode-kind step's rows at most (kDecMaxRows), with a margin for kernels that touch a row tile past M
constexpr size_t kDecLayRows = 2 * kDecMaxRows;
constexpr size_t kLayAlign = size_t(1) << 16;
size_t lay_up(size_t x) { return (x + kLayAlign - 1) / kLayAlign * kLayAlign; }
}  // namespace

// P4821: the layout of this step's kind into Bufs and the program's buffers (UL: U's memory under its other name)
void Engine::use_layout(bool prompt) {
  if (!arena_) return;
  // (M5F_ARENA_AB: the patch switched off at run time puts every step on the base set)
  const int k = arena_ab_ && !patch::on(patch::pf_arena) ? 2 : prompt ? 1 : 0;
  if (lay_cur_ == k) return;
  Bufs& b = *b_;
  const LayMem* m = lay_mem();
  for (int i = 0; i < kLayN; i++) {
    *m[i].f(b) = lay_[k][i];
    if (m[i].id) prog_.set_buf(b.*m[i].id, lay_[k][i]);
  }
  prog_.set_buf(b.bUL, b.U);
  prog_.set_buf(b.bKVP, b.PART);  // (P4836's KVP: PART's first rows under another name)
  moe_scratch_ext(msc_, moe_ext_[k]);  // (the routed experts' xh / xd / y: the decode set's own when null)
  lay_cur_ = k;
}

void Engine::alloc_buffers() {
  b_ = std::make_unique<Bufs>();
  Bufs& b = *b_;
  const size_t MR = c_.max_rows, LR = c_.logit_rows, H = kHidden;
  auto mk = [this](auto*& p, size_t n) {
    p = dmalloc<std::remove_reference_t<decltype(*p)>>(n);
    bufmem_.push_back(p);
    buf_bytes_ += std::max<size_t>(n, 1) * sizeof(*p);
  };
  mk(b.S, MR * kStreams * H), mk(b.E, MR * H), mk(b.A, MR * H);
  mk(b.RL, MR * kMoeExperts), mk(b.RID, MR * kMoeTopK);
  mk(b.RLT, MR * kMoeExperts);  // (P4862: two halves of MR rows)
  mk(b.RW, MR * kMoeTopK), mk(b.RWP, MR * kRwp);
  mk(b.Z, MR * kMoeLatent);
  mk(b.HN, MR * H), mk(b.HR, LR * H), mk(b.LOGH, LR * kVocabHalf), mk(b.LOG, LR * kVocab);
  HN_ = b.HN, LOG_ = b.LOG;
  // P4821 pf_arena (read here): the phase buffers' layouts (model.h lay_)
  const LayMem* m = lay_mem();
  arena_ = patch::on(patch::pf_arena);
  // (dev, tests: M5F_ARENA_AB=1 with the patch — the base MR-row set too (lay_[2]): the patch switched off at run time
  // puts every step on it — the arena and the decode set against the base layout in one load)
  const bool ab = arena_ab_ = arena_ && std::getenv(PLUS_ENV("ARENA_AB"));
  const size_t DR = arena_ ? kDecLayRows : MR;
  auto set = [&](int k, size_t rows, bool dec) {
    for (int i = 0; i < kLayN; i++) {
      void* p = nullptr;
      const size_t n = rows * (dec ? m[i].drow : m[i].row);
      CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1)));
      CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1)));
      bufmem_.push_back(p);
      buf_bytes_ += n;
      if (k == 0) dec_lay_bytes_ += n;
      lay_[k][i] = p;
    }
  };
  set(0, DR, arena_);
  for (int i = 0; i < kLayN; i++) lay_[1][i] = lay_[2][i] = lay_[0][i];
  if (ab) set(2, MR, false);
  if (arena_) {
    // (each block 128 rows past MR: a kernel's row tile past a step of MR rows stays in its own buffer, as in the base
    // layout's separate allocations)
    const size_t R = MR + 128;
    size_t at[kZQa + 1] = {}, off[kLayN], end = 0;
    auto zone = [&](int z) {  // (lays zone z's members from at[z])
      for (int i = 0; i < kLayN; i++)
        if (m[i].z == z) off[i] = lay_up(at[z]), at[z] = off[i] + R * m[i].row, end = std::max(end, at[z]);
    };
    zone(kZLate), zone(kZGdp);
    at[kZFfn] = at[kZGdp], zone(kZFfn);
    at[kZC] = at[kZFfn], zone(kZC);
    at[kZFront] = std::max({at[kZLate], at[kZGdp], at[kZFfn], at[kZC]});
    at[kZFn] = at[kZFront];
    zone(kZFront), zone(kZFn);
    at[kZU] = at[kZFn], zone(kZU);
    at[kZQa] = at[kZU], zone(kZQa);
    // the routed experts' xh / xd / y (kernels/moe moe_scratch_ext): live inside the experts call only (kWhole), so
    // after QA8 / DBF (live across it: ffn.a8 → w1q) over the rest of front (dead there: dsa.attn is before it)
    size_t xo[3];
    const size_t xb = moe_scratch_ext_bytes(int(MR), xo), xat = lay_up(at[kZQa]);
    end = std::max(end, xat + xb);
    arena_bytes_ = lay_up(end);
    uint8_t* r = nullptr;
    CUDA_CHECK(cudaMalloc(&r, arena_bytes_));
    CUDA_CHECK(cudaMemset(r, 0, arena_bytes_));
    bufmem_.push_back(r);
    buf_bytes_ += arena_bytes_;
    for (int i = 0; i < kLayN; i++) lay_[1][i] = r + off[i];
    moe_ext_[1] = r + xat;
    if (ab) {  // (M5F_ARENA_AB: the base layout's own xh / xd / y block, MR rows)
      void* q = nullptr;
      CUDA_CHECK(cudaMalloc(&q, xb));
      bufmem_.push_back(q);
      buf_bytes_ += xb;
      moe_ext_[2] = q;
    }
  }
  for (int i = 0; i < kLayN; i++) *m[i].f(b) = lay_[1][i];  // (build_program registers the prompt layout's)
  lay_cur_ = 1;
  if (arena_) moe_scratch_ext(msc_, moe_ext_[1]);
  // the step's inputs: the decode-size row arrays first (a graph step copies one prefix), then the prefill-size ones
  const size_t S = c_.slots, D = kDecMaxRows;
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, S * sizeof(DsaSeq), S * 4, LR * 4, kGdpLayers * S * sizeof(void*),
            kGdpLayers * S * sizeof(void*), kMaxLanes * sizeof(DsaSeq), (2 * kMaxLanes + 4 * kCiMax) * 4, MR * 4, MR * 4,
            MR * 4});
  d_ss_ = reinterpret_cast<int*>(si_.at(3));
  d_dseq_ = reinterpret_cast<DsaSeq*>(si_.at(4));
  d_npend_ = reinterpret_cast<int*>(si_.at(5));
  d_lr_ = reinterpret_cast<int*>(si_.at(6));
  d_gst_ = reinterpret_cast<GdpState**>(si_.at(7));
  d_grec_ = reinterpret_cast<GdpRec**>(si_.at(8));
  d_ldseq_ = reinterpret_cast<DsaSeq*>(si_.at(9));
  d_lss_ = reinterpret_cast<int*>(si_.at(10));
  if (arena_)
    qlog::info("model", "rank %d · step buffers %.2f GiB (%zu rows, %zu logit rows; P4821 pf_arena: prompt steps' phase "
               "buffers %.2f GiB in one arena, decode-kind steps' %.3f GiB at %zu rows%s)", c_.rank,
               buf_bytes_ / double(1 << 30), MR, LR, arena_bytes_ / double(1 << 30), dec_lay_bytes_ / double(1 << 30),
               DR, ab ? " — M5F_ARENA_AB: + the base set" : "");
  else
    qlog::info("model", "rank %d · step buffers %.2f GiB (%zu rows, %zu logit rows)", c_.rank,
               buf_bytes_ / double(1 << 30), MR, LR);
}

DsaKv Engine::dsa_kv(int l) const { return kv_.at(l); }
DsaKeys Engine::dsa_keys(int l) const { return keys_.at(l); }
const bf16* Engine::emb() const { return b_->E; }

bool Engine::has_drafter() const {
#if M5F_MTP
  return mtp_ != nullptr;
#else
  return false;
#endif
}

// P4870 moe_lat_mix's plan-time part (layer.cc: o.weights; the step adds !prefill_): it needs P4670's SF re-type and
// P4860's DSA wo gather
int Engine::inproj_ctas(int L, int M) const {
  const BlockW& B = W_.blocks[L];
  // (≤ 32 rows: the group's one fitq_linear_n — fk_k ≤ 16, gemm_n2 17 … 32 — bitwise under the cap, common
  // test_fitq_cap.py; above, without dk64, the members' own calls: no cap)
  if (prefill_ || M > 32 || !lat_mix_ || !patch::on(patch::moe_lat_side) || B.ffn != 'm' || B.dsa) return 0;
  return patch::on(patch::inproj_cap) ? 48 : 0;  // (one CTA an SM)
}
bool Engine::route_side_at(int M) const {
  return patch::on(patch::moe_route_side) || (patch::on(patch::side_split) && M > kSideSplit);
}
bool Engine::lat_mix_on() const {
  // (P4949: its experts joined before ar.mix — the mixer's all-reduce there needs P4931; off: no P4930 steps)
  return lat_ok_ && patch::on(patch::moe_lat_mix) && patch::on(patch::moe_join) && patch::on(patch::dsa_wsplit) &&
         (!patch::on(patch::moe_lat_side) || patch::on(patch::ar_wres));
}

// ---- the step ---------------------------------------------------------------------------------------------------
const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows, bool prefill,
                          bool verify) {
  const std::vector<CiReq> ciq = std::move(ci_req_);  // (server.checkpoint_inside: this step's only — a throw below
  ci_req_.clear(), ci_done_.clear(), ci_pts_.clear();    // leaves none pending)
  const int B = int(slot.size()), M = int(ids.size()), S = c_.slots;
  if (B < 1 || B > S || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos.size()) != M)
    qlog::fail("step", "%d sequences, %d rows, %zu starts, %zu positions", B, M, ss.size(), pos.size());
  if (M > c_.max_rows || (!prefill && M > kDecMaxRows) || (verify && prefill))
    qlog::fail("step", "%d rows (%s%s)", M, prefill ? "prefill" : "decode", verify ? ", verify" : "");
  std::vector<char> seen(S, 0);
  std::vector<long> end(B);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (verify && n > kMaxSeqRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows", b, sl, n);
    seen[sl] = 1;
    const int p0 = pos[ss[b]];
    if (p0 != hist_[sl]) qlog::fail("step", "slot %d: first position %d, history %ld", sl, p0, hist_[sl]);
    for (int j = 1; j < n; j++)
      if (pos[ss[b] + j] != p0 + j) qlog::fail("step", "slot %d: positions not consecutive", sl);
    if (p0 + n > c_.ctx) qlog::fail("step", "slot %d: position %d past the context %ld", sl, p0 + n - 1, c_.ctx);
    end[b] = p0 + n;
    mp = std::max(mp, p0 + n - 1);
  }
  for (int r : vrows_)  // vision: given embeddings in prompt steps, rows of this step
    if (verify || r < 0 || r >= M) qlog::fail("step", "given embedding row %d (M %d, verify %d)", r, M, verify);
  // pending verify rows of these slots go into the states first (a plain / prefill step advances them itself)
  if (!verify) {
    std::vector<int> fl;
    for (int sl : slot)
      if (cache_->rec_pending(k_gdp_, sl)) fl.push_back(sl);
    if (!fl.empty()) flush_gdp(fl);
  }
  cache_->reserve(slot, end, s_);  // (KvFull before anything changed)
  if (!ciq.empty()) ci_begin(ciq, pos, slot, prefill, verify);  // (after the flush: the save holds the committed state)
  {  // the stall watch's record of this step (plain stores into the ring, the seq last: stall_info reads them racily)
    const long sq = sseq_.load(std::memory_order_relaxed) + 1;
    StepRec& sr = srec_[sq & 3];
    sr.kind = prefill ? 0 : verify ? 2 : 1, sr.M = M, sr.B = B, sr.R = 0, sr.mode = sr.graph = sr.launched = 0;
    for (int b = 0; b < 4; b++)
      sr.slot[b] = b < B ? slot[b] : -1, sr.pos0[b] = b < B ? pos[ss[b]] : 0, sr.n[b] = b < B ? ss[b + 1] - ss[b] : 0;
    sr.t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    sr.seq = sq;
    sseq_.store(sq, std::memory_order_release);
  }
  prof_hooks(0, !prefill && verify);
  mtp_before_step(ids, pos, slot, ss, verify);
  // the step's host arrays
  M_ = M, B_ = B, prefill_ = prefill, verify_ = verify;
  vpart_ = verify && spec && spec->part_only;  // P812: the round's accept from the parts (target() part)
  ids_ = ids, pos_ = pos, slot_ = slot, ss_ = ss;
  maxpos_ = pos_bucket(mp, c_.ctx + kSlack);
  // P4881 dsa_idx_dense: every row's position < the top-k — the selection is every key (a graph key)
  idx_dense_ = patch::on(patch::dsa_idx_dense) && !prefill && mp + 1 <= kDsaTop;
  rslot_.resize(M), dseq_.resize(B), npend_.assign(B, 0);
  for (int b = 0; b < B; b++) {
    for (int m = ss[b]; m < ss[b + 1]; m++) rslot_[m] = slot[b];
    dseq_[b] = DsaSeq{slot[b], pos[ss[b]], ss[b], ss[b + 1] - ss[b]};
    if (verify) npend_[b] = cache_->rec_pending(k_gdp_, slot[b]);
  }
  lr_.clear();
  if (all_logits) {
    if (M > c_.logit_rows) qlog::fail("step", "%d logit rows > %d", M, c_.logit_rows);
    for (int m = 0; m < M; m++) lr_.push_back(m);
  } else if (!rows.empty()) {
    for (int r : rows)
      if (r < 0 || r >= M) qlog::fail("step", "logit row %d of %d", r, M);
    lr_ = rows;
  } else {
    for (int b = 0; b < B; b++) lr_.push_back(ss[b + 1] - 1);
  }
  if (int(lr_.size()) > c_.logit_rows) qlog::fail("step", "%zu logit rows > %d", lr_.size(), c_.logit_rows);
  R_ = int(lr_.size());
  run_step();
  tok_tail();  // *opt* logit_bias / tok_lp: before anything draws from the rows
  ci_pts_.clear();  // (server.checkpoint_inside: the saves' copies are queued)
  const bool img = nv_ > 0;
  nv_ = 0, vemb_ = nullptr, vrows_.clear();
  if (verify) {  // the replayed records are in the states; the new rows wait for commit()
    cache_->rec_applied(k_gdp_, slot);
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b];
  } else {
    for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
    mtp_after_step(ids, pos, slot, ss, end, prefill, img);
  }
  next_after.clear();
  prof_hooks(3, !prefill && verify);
  return b_->LOG;
}

// (test-only profiling, model.h: M5F_PROF_ZSTAT / M5F_PROF_GAPS; nothing when both are unset)
void Engine::prof_hooks(int where, bool dec) {
  static const bool z = std::getenv(PLUS_ENV("PROF_ZSTAT")) != nullptr, g = std::getenv(PLUS_ENV("PROF_GAPS")) != nullptr;
  if (!z && !g) return;
  if (z && where == 3 && dec && sync_mode()) {
    if (!zst_) {
      CUDA_CHECK(cudaMalloc(&zst_, 12 * sizeof(unsigned long long)));
      CUDA_CHECK(cudaMemset(zst_, 0, 12 * sizeof(unsigned long long)));
    }
    if (zst_on_ && ++zst_steps_ % 32 == 0 && c_.rank == 0) {
      unsigned long long h[12];
      CUDA_CHECK(cudaMemcpyAsync(h, zst_, sizeof h, cudaMemcpyDeviceToHost, s_));
      CUDA_CHECK(cudaStreamSynchronize(s_));
      for (int k = 0; k < 2; k++) {
        const unsigned long long* c = h + 6 * k;
        if (!c[0]) continue;
        qlog::info("zstat", "%s w2 input (rank 0) · %ld steps · %llu rows · zeros %.4f of %llu · all-zero 128-groups "
                   "%.6f of %llu (row, group) · groups zero in every row of a call %.6f of %llu",
                   k ? "dense" : "shared", zst_steps_, c[0], double(c[2]) / double(c[1]), c[1], double(c[3]) / double(c[1] / 128),
                   c[1] / 128, double(c[4]) / double(c[5]), c[5]);
      }
    }
    zst_on_ = true;  // (counted from the next synchronized verify step on: the layers read zst_on_ at their run)
  }
  if (g && dec && !sync_mode()) {
    if (!gev_[0])
      for (auto& e : gev_) CUDA_CHECK(cudaEventCreate(&e));
    if (where == 0 && gev_live_) {  // the previous verify's events (complete: its round synchronized since)
      float a, b2, c;
      CUDA_CHECK(cudaEventElapsedTime(&a, gev_[0], gev_[1]));
      CUDA_CHECK(cudaEventElapsedTime(&b2, gev_[1], gev_[2]));
      CUDA_CHECK(cudaEventElapsedTime(&c, gev_[2], gev_[3]));
      gap_ms_[0] += a, gap_ms_[1] += b2, gap_ms_[2] += c, gap_n_++, gev_live_ = false;
      if (gap_n_ % 64 == 0 && c_.rank == 0)
        qlog::info("gaps", "verify · %ld steps · entry→run %.3f · run %.3f · run→end %.3f ms a step (stream time)",
                   gap_n_, gap_ms_[0] / gap_n_, gap_ms_[1] / gap_n_, gap_ms_[2] / gap_n_);
    }
    CUDA_CHECK(cudaEventRecord(gev_[where], s_));
    if (where == 3) gev_live_ = true;
  }
}

// *opt* logit_bias / tok_lp (kernels/lp/tok_lp.h; model/lp.cc): the step's logit rows, before anything draws
// from them — logit row r is step row lr_[r], its slot rslot_[lr_[r]]
void Engine::tok_tail() {
  if (!tl_ || tl_->idle() || R_ <= 0) return;
  std::vector<int> rs(static_cast<size_t>(R_));
  for (int r = 0; r < R_; r++) rs[size_t(r)] = rslot_.at(size_t(lr_.at(size_t(r))));
  tl_->tail(vpart_ ? b_->LOGH : b_->LOG, vpart_ ? kVocabHalf : kVocab, R_, rs.data(), vpart_, s_);
}

void Engine::put_logits(const float* rows, int R) {
  if (R < 1 || R > c_.logit_rows) qlog::fail("step", "%d logit rows given (≤ %d)", R, c_.logit_rows);
  if (rows != b_->LOG)
    CUDA_CHECK(cudaMemcpyAsync(b_->LOG, rows, size_t(R) * kVocab * 4, cudaMemcpyDeviceToDevice, s_));
  R_ = R;
}

// ---- P4820 dsa_rsplit (dsa.h; layer.cc dsa.ctx / dsa.kv / dsa.lx / dsa.attn) --------------------------------------
// The stages: every DSA layer's peer rows of one slot, [kDsaLayers][kRsStageRows][528] (Flash 396 MiB). Made at init
// with the patch on (before the server's pool), else at the first row-split step — on every rank or on none (the
// ranks' steps must agree: a split on one rank alone would pair different collectives).
bool Engine::rs_alloc() {
  if (rs_stage_) return true;
  if (rs_tried_ || !rs_ok_) return false;
  rs_tried_ = true;
  // (P4872 dsa_rs_long, read here: the stages of positions to kRsMaxPosHi — 792 MiB)
  const int srows = patch::on(patch::dsa_rs_long) ? kRsStageRowsHi : kRsStageRows;
  const size_t bytes = size_t(kDsaLayers) * srows * kDsaRow;
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) (void)cudaGetLastError(), p = nullptr;
  const auto ok = all_ranks(*comm_, p ? 1.f : 0.f, s_);
  if (!(ok[0] > 0.f && ok[1] > 0.f)) {
    if (p) cudaFree(p);
    qlog::warn("model", "rank %d · P4820 dsa_rsplit: no room for its stages (%.0f MiB) — the position split stays",
               c_.rank, bytes / double(1 << 20));
    return false;
  }
  rs_stage_ = static_cast<uint8_t*>(p), rs_stage_rows_ = srows;
  qlog::info("model", "rank %d · P4820 dsa_rsplit stages %.0f MiB (positions below %d)", c_.rank,
             bytes / double(1 << 20), 2 * srows);
  return true;
}
int Engine::rs_lim() const {
  return patch::on(patch::dsa_rs_long) && rs_stage_rows_ == kRsStageRowsHi ? kRsMaxPosHi : kRsMaxPos;
}
// dsa.ctx's collective: the peer's rows of positions [rs_from_, rs_p0_) of slot rs_slot_ (whole 512-position page
// pairs: local pages a … e − 1) → layer di's stage at their local index. One row all-gather of 256-row pages, this
// rank's own slot in place (its cache rows: core/comm writes nothing there), the peer's slot the stage. A page past
// rs_p0_'s rows holds this step's tokens (the peer's not written yet): their stage rows are written after it by this
// rank's dsa.kv (ordered: both write HSP), the gathered ones not read.
int Engine::rs_gather(int di, bool async, cudaStream_t s) {
  const int a = rs_from_ / 512, e = (rs_p0_ + 511) / 512;
  if (e <= a) return -1;
  const DsaKv& kv = kv_.at(di);
  if (kv.table) qlog::fail("model", "P4820: a paged DSA cache (one slot's rows contiguous expected)");
  const long long w = 256LL * kDsaRow;
  uint8_t* own = kv.kv + (size_t(rs_slot_) * kv.slot_rows + size_t(a) * 256) * kDsaRow;
  uint8_t* st = rs_stage(di) + size_t(a) * w;
  const long long d = (long long)(reinterpret_cast<uintptr_t>(st) - reinterpret_cast<uintptr_t>(own));
  const AgPiece pc = c_.rank == 0 ? AgPiece{own, own, w, w, 0, d, int(w)} : AgPiece{own, st, w, w, 0, -d, int(w)};
  if (async) return comm_->all_gather_rows_async(&pc, 1, e - a, s);
  comm_->all_gather_rows(&pc, 1, e - a, s);
  return -1;
}

// ---- P1448 dsa_fk (model.h; layer.cc dsa.kctx / kstore / sel / merge) ------------------------------------------------
// The key stages, [kDsaLayers][kRsMaxPos / 64] blocks of 8448 B (Flash 198 MiB), and the lanes' own-part views: made at
// init with the patch on (before the server's pool), else at the first such step — on every rank or on none
bool Engine::fk_alloc() {
  if (fk_ready_) return true;
  if (fk_tried_ || !rs_ok_) return false;
  fk_tried_ = true;
  const size_t bytes = size_t(kDsaLayers) * kFkBlocks * kFkBlockBytes;
  // P4913 fk_in_rs (read here): the key stages in the upper half of each layer's P4872 stage (rows kRsStageRows …
  // kRsStageRowsHi − 1 of a layer: 33 MiB, the key stage 16.5) — no block of their own (M5F_FK_AB: theirs too, the patch
  // at run time picks one)
  static_assert(size_t(kFkBlocks) * kFkBlockBytes <= size_t(kRsStageRowsHi - kRsStageRows) * kDsaRow, "P4913: key stage fits");
  const bool share = patch::on(patch::fk_in_rs) && rs_stage_ && rs_stage_rows_ == kRsStageRowsHi;
  const bool ab = share && std::getenv(PLUS_ENV("FK_AB")) != nullptr;
  void* p = nullptr;
  void* q = nullptr;
  bool got = true;
  if (!share || ab) {
    if (cudaMalloc(&p, bytes) != cudaSuccess) (void)cudaGetLastError(), p = nullptr, got = false;
  }
  if (got && cudaMalloc(&q, kMaxLanes * sizeof(DsaSeq)) != cudaSuccess) (void)cudaGetLastError(), q = nullptr, got = false;
  const auto ok = all_ranks(*comm_, got ? 1.f : 0.f, s_);
  if (!(ok[0] > 0.f && ok[1] > 0.f)) {
    if (p) cudaFree(p);
    if (q) cudaFree(q);
    qlog::warn("model", "rank %d · P1448 dsa_fk: no room for its key stages (%.0f MiB) — the threshold exchange stays",
               c_.rank, bytes / double(1 << 20));
    return false;
  }
  fk_own_ = static_cast<uint8_t*>(p), d_fkseq_ = static_cast<DsaSeq*>(q);
  fk_shared_ = share, fk_ab_ = ab, fk_in_ = share, fk_ready_ = true;
  if (share)
    qlog::info("model", "rank %d · P1448 dsa_fk key stages %.0f MiB inside P4820's stages (P4913 fk_in_rs)%s", c_.rank,
               bytes / double(1 << 20), ab ? " — M5F_FK_AB: their own block too" : "");
  else
    qlog::info("model", "rank %d · P1448 dsa_fk key stages %.0f MiB", c_.rank, bytes / double(1 << 20));
  return true;
}
// dsa.kctx's collective: both ranks' index keys of slot rs_slot_, 512-position page pairs from fk_from_ through the
// step's start (local pages a … e − 1) → layer di's stage in token order: one row all-gather, a row = a local page
// (4 blocks, 33,792 B) landing at global page 2 · lp + rank (this rank's own copied too). A pair past the step's start
// holds this step's tokens too: dsa.kstore writes them after it (ordered: both write KST)
int Engine::fk_gather(int di, bool async, cudaStream_t s) {
  const int a = fk_from_ / 512, e = (rs_p0_ + 511) / 512;
  if (e <= a) return -1;
  const DsaKeys& k = keys_.at(di);
  const long long w = 4LL * kFkBlockBytes;
  const uint8_t* own = k.keys + (size_t(rs_slot_) * k.slot_blocks + size_t(a) * 4) * kFkBlockBytes;
  uint8_t* st = fk_keys(di).keys + size_t(2 * a) * w;
  const AgPiece pc{own, st, w, 2 * w, 0, w, int(w)};
  if (async) return comm_->all_gather_rows_async(&pc, 1, e - a, s);
  comm_->all_gather_rows(&pc, 1, e - a, s);
  return -1;
}

void Engine::run_step() {
  const int M = M_, B = B_;
  use_layout(prefill_);  // (P4821: the arena's layout for prompt steps, the decode set for decode-kind ones)
  if (fk_ready_) {  // P4913: the form this step uses (M5F_FK_AB: the patch at run time) — a switch drops both held ranges
    const bool in = fk_shared_ && (!fk_ab_ || patch::on(patch::fk_in_rs));
    if (in != fk_in_) fk_have_slot_ = -1, rs_have_ = std::min<long>(rs_have_, kRsMaxPos), fk_in_ = in;
  }
  // P4820 dsa_rsplit: a one-sequence prompt step's rows below kRsMaxPos (P4872 dsa_rs_long: kRsMaxPosHi) take the DSA
  // row split (a prefill rule: chosen by the step kind and each row's position, never by M — a row's bits whatever
  // chunk it falls in)
  rs_on_ = false;
  if (prefill_ && B == 1 && patch::on(patch::dsa_rsplit) && rs_alloc() && pos_[0] < rs_lim()) {
    const int sl = slot_[0];
    rs_on_ = true, rs_slot_ = sl, rs_p0_ = pos_[0];
    rs_split_ = int(std::min<long>(M, rs_lim() - pos_[0]));
    rs_from_ = rs_have_slot_ == sl && rs_have_gen_ == kv_gen_[sl] ? int(std::min<long>(rs_have_, pos_[0])) : 0;
    rs_have_slot_ = -1;  // (the stages as this step leaves them: set after it)
  }
  // P4836 dsa_qp: its plan form only in a step whose rows are all in the row split (a row past it attends by the
  // position split: every row on both ranks) — the gates the plans read (keyed by the patch state), set every step
  {
    const bool qp = patch::on(patch::dsa_qp) && rs_on_ && rs_split_ == M;
    patch::set(patch::dsa_qp_step, qp);
    patch::set(patch::dsa_qkv_sp, qp || patch::on(patch::sp_dsa_qkv));
  }
  // the scheduling: decode path (graph parts, prefetch), prefill lanes, else the eager table
  enum { kEager, kDec, kLanes } mode = kEager;
  PMode pm;
  const bool dec_kind = !prefill_;
  if (tap_rows_.empty() && !sync_mode()) {
    // (server.checkpoint_inside: a step with a save inside runs eagerly or in lanes — never the decode path's graph,
    // whose key does not hold the split)
    if (!nv_ && ci_pts_.empty() &&
        decode_path(M, dec_kind, 64, patch::on(patch::conc_rows), std::min(c_.logit_rows, kDecMaxRows)) &&
        M <= kDecMaxRows) {
      mode = kDec;
      pm.l2pf = patch::on(patch::l2pf);
      // P350's budgets "w0,w1,w2 MiB[,delay µs[,GB/s]]" (read each decode step; in the graph key below): window 0 the
      // collectives' default, 1 the async ones (P4932 / P4933's moe.rx, dsa.qx), 2 those whose window spans the routed
      // experts (a GDP + MoE block's mixer all-reduce, a DSA block's wo gather) — layer.cc PColl::window
      if (pm.l2pf) prog_.l2().configure(std::getenv(PLUS_ENV("L2PF")));
      // the async pass (core/program PMode::async): the collectives whose PColl::async holds (P4932 / P4933) take tickets
      pm.async = true;
      pm.sides = route_side_at(M) || patch::on(patch::dsa_idx_side) ||
                 patch::on(patch::shared_side) || patch::on(patch::moe_mix_side) ||
                 patch::on(patch::moe_lat_side);  // (P4681 / P4682 / P4683's side ops;
      // each op's own gate keeps it on main when its patch is off)
      if (patch::on(patch::graph_split)) pm.cuts = prog_.auto_cuts(2, 3.0);
    } else if (prefill_ && B == 1 && M >= 1024 && !nv_ && patch::on(patch::pf_lanes)) {
      const char* e = std::getenv(PLUS_ENV("PF_LANES"));
      // P4822 pf_lanes_2k: a prompt step of more than 4 lanes of kLaneFit rows in lanes of kLaneFit (16,384 rows: 8
      // lanes, as an 8,192-row step's 4) — 4 otherwise; M5F_PF_LANES (dev) over both
      const int dflt = patch::on(patch::pf_lanes_2k) ? std::max(4, M / kLaneFit) : 4;
      const int want = std::clamp(e && *e ? std::atoi(e) : dflt, 2, kMaxLanes);
      lanes_.plan(M, want, 128);
      // P4981 pf_lane_fit: a step past want lanes of kLaneFit rows (a prompt's LAST step of 8,192 + 1 … 64 rows) in
      // lanes of ⌊M / want⌋ rows rounded down to 128, the last lane the rest — 2048 / 2048 / 2048 / 2080 at 8,224 rows,
      // not the plan's 2176 / 2176 / 2176 / 1696 (a 17th row tile in three lanes, 8.5 tiles in their SP halves, and
      // the last lane under kernels/fitq's A8 decode cache floor kCacheRows 2048: its GEMMs uncached) — the fewest row
      // tiles, every lane cached; the boundaries on the GDP grid, the calls move only: same bits
      if (patch::on(patch::pf_lane_fit) && M > want * kLaneFit) {
        const int a = M / want / 128 * 128;
        lanes_.b.clear();
        for (int k = 0; k < want; k++) lanes_.b.push_back(k * a);
        lanes_.b.push_back(M);
      }
      // P261 with an odd M: the last lane's rows are odd — Lanes::odd_last, rank 1's SP part running one scratch row
      // past the step (row M < max_rows of every activation buffer: computed from whatever is there, never read; the
      // wres boundaries' own halves already ran that way — Lanes::part) — Qwen3.8 / ERNIE's form, the same calls per
      // row: the same bits. Before, every odd fill ran without SP (C–D 12-18, the server's cold prompts: a first fill of
      // 7,467 / 7,469 rows 1,072–1,079 ms against 7,456–7,472 even rows 986–998; 7,167 1,032 against 7,168 948–955)
      bool sp = patch::on(patch::pf_sp);
      lanes_.odd_last = sp && M % 2 && M < c_.max_rows;
      if (patch::on(patch::gdp_pf_chunk) && lanes_.n() >= 2) {  // P2966: the lanes' bounds on the GDP chunk grid
        for (int k = 1; k < lanes_.n(); k++) lanes_.b[k] -= (pos_[0] + lanes_.b[k]) % kGdpGrid;  // (a cut elsewhere
        if (sp && !lanes_.even()) sp = false, lanes_.odd_last = false;  // changes its bits; odd rows: no SP)
      }
      if (rs_on_ && rs_split_ < M && lanes_.n() >= 2) {  // P4820: a lane boundary at the split (a lane in it or not)
        std::vector<int>& v = lanes_.b;
        if (std::find(v.begin(), v.end(), rs_split_) == v.end()) v.insert(std::upper_bound(v.begin(), v.end(), rs_split_), rs_split_);
        if (lanes_.n() > kMaxLanes) lanes_.clear();
        else if (sp && !lanes_.even()) sp = false, lanes_.odd_last = false;
      }
      // P4827 / P4828 with P261: a lane of ≤ 64 rows (kernels/fitq's decode-kernel calls: no A8 prompt GEMM — e.g. a
      // 32-row lane P4820's cut leaves at position 131,072) cannot take the given operand, and an SP plan gathers only
      // the operand there, not the bf16 read (A / FN) the base's calls need: such a step runs its lanes without SP
      // (both ranks hold every row's A / FN; gdp.inq / sh.w1q / dense.w1q take the base's calls in that lane) — the
      // same calls per row: same bits. Both ranks plan the same lanes, so both take it
      if (sp && (patch::on(patch::pf_gdp_a8) || patch::on(patch::pf_ffn_a8)))
        for (int k = 0; k < lanes_.n(); k++)
          if (lanes_.rows(k) <= kPfOpMinRows) {
            sp = false, lanes_.odd_last = false;
            break;
          }
      if (lanes_.n() >= 2)  // (P261: the SP ops are layer.cc's kSpOps)
        mode = kLanes, pm.lanes = &lanes_, pm.sp = sp;
    }
  }
  rwp_step_ = mode == kLanes && pm.sp;  // (core/program's SP needs even lanes too: a superset — copies, same rows)
  // P4861 gdp_owo: its form (gdp.q8 + its gather, gdp.wo on the whole wo, no all-reduce of U) in EVERY prompt step —
  // lanes with or without SP, eager, the decode path's ≤ 64 rows, packed — with the whole wo loaded: a prompt row's
  // GDP output one chain over K 2560 whatever step holds it (cold = warm, alone = packed); generated steps (decode /
  // verify / draft) the input halves + all-reduce. The gate the plans read (keyed by the patch state), set every step.
  // (A row-owned call of a lanes SP plan takes ⌈rows / 2⌉ or ⌊rows / 2⌋ rows — 52 at 1,640 rows in lanes 512 / 512 /
  // 512 / 104 — and a non-SP call every row of its lane or step: ≤ 64 rows by common FitqOp8::dec's decode kernel, the
  // same bits as the prompt GEMM's)
  patch::set(patch::gdp_owo_step, patch::on(patch::gdp_owo) && prefill_ && owo_loaded_);
  // P1448 dsa_fk: a P4836 step run in lanes with SP (its rows the lanes' parts) — the stage from fk_from_
  fk_on_ = false;
  // (its key stages hold positions below kRsMaxPos: a P4872 step reaching past them takes the threshold exchange — the
  // same list)
  if (patch::on(patch::dsa_qp_step) && patch::on(patch::dsa_fk) && mode == kLanes && rwp_step_ &&
      long(pos_[0]) + M <= kRsMaxPos && fk_alloc()) {
    const int sl = slot_[0];
    fk_on_ = true;
    fk_from_ = fk_have_slot_ == sl && fk_have_gen_ == kv_gen_[sl] ? int(std::min<long>(fk_have_, pos_[0])) : 0;
    fk_have_slot_ = -1;  // (the stages as this step leaves them: set after it)
    fkseq_.clear();
    for (int k = 0; k < lanes_.n(); k++) {  // (rs_rows' part of lane k: its first ⌈rows / 2⌉ on rank 0, the rest on 1)
      const int o = lanes_.off(k), n = lanes_.rows(k), h = (n + 1) / 2;
      const int ra = o + c_.rank * h, rn = std::max(0, std::min(h, n - c_.rank * h));
      fkseq_.push_back(DsaSeq{sl, pos_[rn > 0 ? ra : o], 0, rn});
    }
    CUDA_CHECK(cudaMemcpyAsync(d_fkseq_, fkseq_.data(), fkseq_.size() * sizeof(DsaSeq), cudaMemcpyHostToDevice, s_));
  }
  // P4820: a row-split prompt step not in lanes (eager: M < 1,024; the decode path: M ≤ 64) — the stage's missing peer
  // rows (rs_from_ … rs_p0_: decode rows, or every row after a reset / restore / set_history / another slot) fetched
  // here, one gather a DSA layer before the step: those plans are core/program build_dec's, which never issues dsa.ctx
  // (its PColl::on is false — it must stay out of decode plans). Without it such a step attended stale stage rows: above
  // position 131,072 P4913's key stage bytes (FP8 NaN — a warm reuse there degenerated), below it an older row's bytes.
  // The same rows the lanes plan's dsa.ctx gathers (the page of this step's first tokens too: rewritten by dsa.kv after)
  if (rs_on_ && mode != kLanes)
    for (int di = 0; di < kDsaLayers; di++) rs_gather(di, false, s_);
  rx_late_ =mode == kDec && patch::on(patch::moe_rx_async) && !lat_mix_on();  // (P4932: layer.cc's moved moe.route)
  // lane sub-steps (one sequence)
  ldseq_.clear(), lss_.clear(), lane_maxpos_.clear();
  if (mode == kLanes)
    for (int k = 0; k < lanes_.n(); k++) {
      const int o = lanes_.off(k), n = lanes_.rows(k);
      ldseq_.push_back(DsaSeq{slot_[0], pos_[o], 0, n});
      lss_.push_back(0), lss_.push_back(n);
      lane_maxpos_.push_back(pos_bucket(pos_[o + n - 1], c_.ctx + kSlack));
    }
  if (!ci_pts_.empty()) {  // server.checkpoint_inside: the GDP core call holding each saved row (a lane, else the step)
    lss_.resize(2 * kMaxLanes, 0);
    for (size_t i = 0; i < ci_pts_.size(); i++) {
      CiPt& p = ci_pts_[i];
      p.lo = 0, p.hi = M;
      if (mode == kLanes)
        for (int k = 0; k < lanes_.n(); k++)
          if (p.row >= lanes_.off(k) && p.row < lanes_.off(k) + lanes_.rows(k))
            p.lo = lanes_.off(k), p.hi = lanes_.off(k) + lanes_.rows(k);
      const int a = i && ci_pts_[i - 1].lo == p.lo ? ci_pts_[i - 1].row : p.lo;  // (the piece before: from the call's
      lss_.insert(lss_.end(), {0, p.row - a, 0, p.hi - p.row});                  // start or the previous save in it)
    }
  }
  // inputs: the decode-size row arrays for M ≤ 128, else the prefill-size ones
  const bool small = M <= kDecMaxRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 11));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 12));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 13));
  const int S = c_.slots;
  std::vector<GdpState*> gst(size_t(kGdpLayers) * S, nullptr);
  std::vector<GdpRec*> grc(size_t(kGdpLayers) * S, nullptr);
  for (int l = 0; l < kGdpLayers; l++)
    for (int b = 0; b < B; b++) {
      gst[size_t(l) * S + b] = d_gst_tbl_ + size_t(l) * S + slot_[b];
      grc[size_t(l) * S + b] = d_grec_tbl_ + size_t(l) * S + slot_[b];
    }
  std::vector<StepInputs::Up> up = {
      {d_ids_, ids_.data(), size_t(M) * 4},
      {d_pos_, pos_.data(), size_t(M) * 4},
      {d_rslot_, rslot_.data(), size_t(M) * 4},
      {d_ss_, ss_.data(), size_t(B + 1) * 4},
      {d_dseq_, dseq_.data(), size_t(B) * sizeof(DsaSeq)},
      {d_npend_, npend_.data(), size_t(B) * 4},
      {d_lr_, lr_.data(), size_t(R_) * 4},
      {d_gst_, gst.data(), gst.size() * sizeof(void*)},
      {d_grec_, grc.data(), grc.size() * sizeof(void*)},
      {d_ldseq_, ldseq_.data(), ldseq_.size() * sizeof(DsaSeq)},
      {d_lss_, lss_.data(), lss_.size() * 4},
  };
  const bool graph = mode == kDec && patch::on(patch::step_graph) && !ecount_;  // (tests: expert_count eager)
  if (ecount_) esteps_++;
  if (graph) si_.send_pinned(up.data(), int(up.size()), size_t(si_.at(11) - si_.base()), s_);
  else si_.send(up.data(), int(up.size()), s_);
  for (auto& [n, t] : taps_) t.fresh = false;  // (stale taps: not returned)
  chk_begin(s_);
  // P4870: this step's form (layer.cc; decode / verify only — a prompt step keeps the base form)
  lat_mix_ = !prefill_ && lat_mix_on();
  // P4937: the experts' partial into SF's tail needs P4670, its join at ar.ffn P4931 (the FFN's all-reduce there);
  // P4681 has its own routing side ops, P4930 its own experts' place
  mx_ = !prefill_ && patch::on(patch::moe_mix_side) && patch::on(patch::moe_join) && patch::on(patch::ar_wres) &&
        !route_side_at(M) && !lat_mix_;
  if (mx_) rx_late_ = false;  // (P4932's moved route: the experts read its output)
  // P4670: SF's rows as its all-reduce moves them this step (the shared output alone, or shared ‖ latent partial;
  // P4870: shared ‖ the up) · P4870: the GDP + MoE blocks' U (UL: mixer output ‖ the experts' latent partial)
  prog_.set_row(b_->bSF, long(lat_mix_ ? kSfUp : patch::on(patch::moe_join) ? kSfJoin : kHidden) * 2);
  prog_.set_row(b_->bUL, long(lat_mix_ ? kUJoin : kHidden) * 2);
  const auto& P = prog_.plan(M, pm);
  prof_hooks(1, !prefill_ && verify_);
  StepRec& sr = srec_[sseq_.load(std::memory_order_relaxed) & 3];  // (the stall watch: this step's form)
  sr.R = R_, sr.mode = mode == kDec ? 1 : mode == kLanes ? 2 : 0, sr.graph = graph;
  if (graph) {
    const long pid = long(std::hash<std::string>{}(pm.l2pf ? prog_.l2().env() : std::string()));  // (P350 budgets)
    // (rs: a decode-path prompt step's row split — its calls read rs_split_ at capture; a step reaching past the split's
    // reach shares maxpos_'s bucket with one wholly past it)
    const long rs = rs_on_ ? rs_split_ : -1;
    prog_.run(P, &graphs_, {M, B, R_, long(verify_), long(prefill_), long(maxpos_), long(vpart_), long(idx_dense_), pid, rs},
              patch::on(patch::graph_cache) ? size_t(c_.graph_cap) : size_t(32));
  } else {
    prog_.exec(P);
  }
  sr.launched = 1;
  prof_hooks(2, !prefill_ && verify_);
  if (rs_on_) rs_have_slot_ = rs_slot_, rs_have_gen_ = kv_gen_[rs_slot_], rs_have_ = rs_p0_ + rs_split_;
  if (fk_on_) fk_have_slot_ = rs_slot_, fk_have_gen_ = kv_gen_[rs_slot_], fk_have_ = rs_p0_ + M;
  // P4913: a row-split step that wrote its stage's upper half (rows past position 131,072) overwrote the key stages
  // there — the next P1448 step fetches them from 0 (a P1448 step's rows end by 131,072: rs_have_ stays below it)
  if (fk_in_ && rs_on_ && long(rs_p0_) + rs_split_ > kRsMaxPos) fk_have_slot_ = -1;
  const auto c = prog_.count(P);
  char b[256];
  std::snprintf(b, sizeof b, "M %d · %s · %d parts · %d runs · %d collectives (%d async)", M,
                mode == kDec ? (graph ? "decode path, graph" : "decode path") : mode == kLanes ? "lanes" : "eager",
                c.parts, c.runs, c.colls, c.async);
  info_ = b;
  if (std::getenv(PLUS_ENV("PLAN_DESC"))) desc_ = prog_.describe(P);
}

void Engine::flush_gdp(const std::vector<int>& slots) {
  const int B = int(slots.size()), S = c_.slots;
  if (!B) return;
  std::vector<GdpState*> st(size_t(kGdpLayers) * B);
  std::vector<GdpRec*> rc(size_t(kGdpLayers) * B);
  std::vector<int> n(B);
  for (int b = 0; b < B; b++) {
    n[b] = cache_->rec_pending(k_gdp_, slots[b]);
    for (int l = 0; l < kGdpLayers; l++) {
      st[size_t(l) * B + b] = d_gst_tbl_ + size_t(l) * S + slots[b];
      rc[size_t(l) * B + b] = d_grec_tbl_ + size_t(l) * S + slots[b];
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_fst_, st.data(), st.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_frec_, rc.data(), rc.size() * sizeof(void*), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_fn_, n.data(), B * 4, cudaMemcpyHostToDevice, s_));
  gdp_commit(d_fst_, d_frec_, d_fn_, kGdpLayers, B, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the host vectors)
  cache_->rec_applied(k_gdp_, slots);
}

void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last verify", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];
  }
  cache_->commit(slots, keep, s_);
}

void Engine::reset(int slot) {
  if (slot < 0 || slot >= c_.slots) qlog::fail("reset", "slot %d", slot);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  cache_->reset(slot, s_);
  hist_[slot] = 0, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
#if M5F_MTP
  if (mtp_) mtp_->reset(slot);
#endif
  if (tl_) tl_->clear(slot);  // (logit_bias / tok_lp: reset clears them)
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int slot, long n) {
  if (slot < 0 || slot >= c_.slots || n < 0 || n > c_.ctx) qlog::fail("history", "slot %d at %ld", slot, n);
  if (cache_->rec_pending(k_gdp_, slot)) flush_gdp({slot});
  hist_[slot] = n, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
}

void Engine::drop_mrows(int slot) {
  for (MtpRowsT& m : mrows_)
    if (m.slot == slot) m.n = 0, m.next.clear();
}

// ---- the drafter's rows (GLM-5.3-Flash's frame) ------------------------------------------------------------------
// before a step: the kept rows of the last verify that no draft() took go into the drafter before this step
// overwrites their hidden rows; a slot's held row gets its next token (this step's first)
void Engine::mtp_before_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                             const std::vector<int>& ss, bool verify) {
#if M5F_MTP
  if (!mtp_) return;
  const int B = int(slot.size());
  if (mrows_open_) {
    std::vector<MtpRows> rws;
    for (MtpRows& m : mrows_) {
      if (m.n < 1 || hold_pos_[m.slot] >= 0) continue;
      MtpRows r = m;
      m.pos0 += m.n, m.n = 0, m.next.clear();
      int nx = -1;
      for (int b = 0; b < B; b++)
        if (slot[b] == m.slot && pos[ss[b]] == r.pos0 + r.n) nx = ids[ss[b]];
      r.next.push_back(nx);
      if (nx < 0) {
        hold_pos_[m.slot] = r.pos0 + r.n - 1;
        CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(m.slot) * kHidden, HN_ + size_t(r.row + r.n - 1) * kHidden,
                                   kHidden * 2, cudaMemcpyDeviceToDevice, s_));
      }
      rws.push_back(std::move(r));
    }
    mrows_open_ = false;
    if (!rws.empty()) mtp_->feed(HN_, kHidden, rws, false);
  }
  std::vector<MtpRows> rws;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b];
    if (hold_pos_[sl] < 0 || hold_pos_[sl] != pos[ss[b]] - 1) continue;
    MtpRows r;
    r.slot = sl, r.pos0 = int(hold_pos_[sl]), r.n = 1, r.row = sl, r.next = {ids[ss[b]]};
    // (an image token's next-row embedding: its staging row on the tower's output rank, a zero row on the other — the
    // image ids lie in rank 0's vocabulary part, so its lookup must not add the [IMG] token's row; the drafter's
    // embedding all-reduce then gives the tower's row exactly)
    if (nv_ && ids[ss[b]] == kImgTok)
      for (size_t i = 0; i < vrows_.size(); i++)
        if (vrows_[i] == ss[b]) r.e = {vemb_ ? vemb_ + i * kHidden : d_zrow_};
    rws.push_back(r);
    hold_pos_[sl] = -1;
  }
  if (!rws.empty()) mtp_->feed(hold_, kHidden, rws, false);
  if (verify)
    for (int sl : slot) hold_pos_[sl] = -1;
#else
  (void)ids, (void)pos, (void)slot, (void)ss, (void)verify;
#endif
}
// after a plain / prefill step: the drafter's caches for these rows; a last row with no next token yet is held
void Engine::mtp_after_step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                            const std::vector<int>& ss, const std::vector<long>& end, bool prefill, bool img) {
#if M5F_MTP
  if (!mtp_) return;
  const int B = int(slot.size());
  std::vector<MtpRows> rws(B);
  for (int b = 0; b < B; b++) {
    MtpRows& r = rws[b];
    r.slot = slot[b], r.pos0 = pos[ss[b]], r.n = ss[b + 1] - ss[b], r.row = ss[b];
    r.next.assign(ids.begin() + ss[b] + 1, ids.begin() + ss[b + 1]);
    const int nx = b < int(next_after.size()) ? next_after[b] : -1;
    r.next.push_back(nx);
    if (img && c_.rank == 0)  // an image token's next-row embedding: the step's own row (the tower's, all-reduced)
      for (int j = 0; j + 1 < r.n; j++)
        if (r.next[j] == kImgTok) {
          r.e.resize(r.n, nullptr);
          r.e[j] = b_->E + size_t(ss[b] + j + 1) * kHidden;
        }
    hold_pos_[slot[b]] = nx < 0 ? end[b] - 1 : -1;
    if (nx < 0)
      CUDA_CHECK(cudaMemcpyAsync(hold_ + size_t(slot[b]) * kHidden, HN_ + size_t(ss[b + 1] - 1) * kHidden, kHidden * 2,
                                 cudaMemcpyDeviceToDevice, s_));
  }
  mtp_->feed(HN_, kHidden, rws, prefill);
#else
  (void)ids, (void)pos, (void)slot, (void)ss, (void)end, (void)prefill, (void)img;
#endif
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(ids, pos, sl, ss, true, {}, false, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>& n,
                    const std::vector<int>& keep) {
    (void)n;
    std::vector<int> sl(q.size());
    mrows_.assign(q.size(), MtpRowsT{});
    for (size_t b = 0; b < q.size(); b++) {
      sl[b] = q[b]->slot;
      MtpRowsT& r = mrows_[b];  // the kept rows: row = the sequence's first verify row (ss_ of the verify step)
      r.slot = sl[b], r.pos0 = p0[b], r.n = keep[b], r.row = ss_.at(b);
      for (int j = 1; j < keep[b]; j++) r.next.push_back(ids_.at(ss_[b] + j));
    }
    mrows_open_ = true;  // (until draft() takes them, or the next step feeds them)
    commit(sl, keep);
  };
#if M5F_MTP
  if (mtp_)  // the round's verify lengths: the drafter's rule (model/mtp_len.h)
    t.lengths = [this](const std::vector<SpecSeq*>& q) { return mtp_->lengths(q); };
#endif
  t.draft = [this](const std::vector<SpecSeq*>& q) {
#if M5F_MTP
    if (mtp_ && spec) {
      for (const MtpRowsT& m : mrows_)
        if (m.n == 0) hold_pos_[m.slot] = -1;  // (the drafter's held row is the source)
      draft_rec(true, int(q.size()));
      mtp_->draft(q, HN_, kHidden, mrows_, *spec);
      draft_rec(false, 0);
      mrows_open_ = false;
      return;
    }
#endif
    mrows_open_ = false;
    if (draft) draft(q);
  };
  if (patch::on(patch::dist_sample)) {  // P812: the accept from this rank's vocabulary half (the head's LOGH)
    t.part = [this]() { return SpecTarget::Part{b_->LOGH, kVocabHalf, c_.rank * kVocabHalf, kVocabHalf}; };
    t.full = [this]() -> const float* {
      const long hw = long(kVocabHalf) * 4;
      const AgPiece pp{b_->LOGH, b_->LOG, hw, 2 * hw, 0, hw, int(hw)};
      comm_->all_gather_rows(&pp, 1, R_, s_);
      return b_->LOG;
    };
    t.xchg = [this](const void* a, void* b, size_t n) {
      comm_->all_gather_f32(static_cast<const float*>(a), static_cast<float*>(b), n / 4, s_);
    };
  }
  if (comm_ && comm_->world() > 1) {  // P816 spec_agree (common core/spec round): rank 0's verify counts and verified
    // drafts on every rank — the round's n ints all-gathered on the main stream (4 bytes a value, the rank order), rank
    // 0's part back; the buffer grows to the largest round (every rank alike: the same n at the same call)
    t.agree = [this](int* v, int n) {
      const int W = comm_->world();
      // (each rank's part padded to an even count: 8-byte parts take the transport's small gather — an odd count's
      // 4n bytes went to NCCL, Comm::ag_flat; the pad int is sent, never read)
      const int np = (n + 1) & ~1;
      const size_t need = size_t(W + 1) * size_t(np) * 4;
      if (need > agree_cap_) {
        CUDA_CHECK(cudaStreamSynchronize(s_));
        if (agree_buf_) CUDA_CHECK(cudaFree(agree_buf_));
        CUDA_CHECK(cudaMalloc(&agree_buf_, need));
        // the zeroing on s_, ahead of this call's copy and gather: a plain cudaMemset goes to the legacy stream, which
        // does not order with the non-blocking s_ — it could land after the gather and zero rank 0's part on one rank
        // only (that rank then verified 0 drafts, the other rank 0's count: different steps, a start hang in the
        // warm-up's first B 4 round, 12-31 and 01-02)
        CUDA_CHECK(cudaMemsetAsync(agree_buf_, 0, need, s_));
        agree_cap_ = need;
      }
      int* send = agree_buf_ + size_t(W) * np;
      CUDA_CHECK(cudaMemcpyAsync(send, v, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
      comm_->all_gather_f32(reinterpret_cast<const float*>(send), reinterpret_cast<float*>(agree_buf_), size_t(np), s_);
      CUDA_CHECK(cudaMemcpyAsync(v, agree_buf_, size_t(n) * 4, cudaMemcpyDeviceToHost, s_));  // (rank 0's part)
      CUDA_CHECK(cudaStreamSynchronize(s_));
    };
  }
  return t;
}

void Engine::draft_held(const std::vector<SpecSeq*>& q) {
  mrows_.assign(q.size(), MtpRowsT{});
  mrows_open_ = false;
  for (size_t b = 0; b < q.size(); b++) mrows_[b].slot = q[b]->slot, mrows_[b].pos0 = q[b]->pos, mrows_[b].n = 0;
  for (size_t b = 0; b < q.size(); b++) hold_pos_[q[b]->slot] = -1;  // (the drafter's held row is its source now)
#if M5F_MTP
  if (mtp_ && spec) {
    draft_rec(true, int(q.size()));
    mtp_->draft(q, HN_, kHidden, mrows_, *spec);
    draft_rec(false, 0);
    return;
  }
#endif
  if (draft) draft(q);
}

bool Engine::ckpt_save(int slot, int id) {
  last_.erase(id);
  return cache_->ckpt_save(slot, id, hist_.at(slot), s_);
}

// server.checkpoint_resend (model.h): the state after a prompt's LAST step + its held last row's hidden
bool Engine::last_save(int slot, int id) {
  last_.erase(id);
  if (slot < 0 || slot >= c_.slots) qlog::fail("ckpt", "last_save: slot %d", slot);
  const long L = hist_.at(slot);
  if (L < 1 || hold_pos_.at(slot) != L - 1 || !has_drafter()) {  // (no held prompt row: not right after its LAST step)
    cache_->ckpt_drop(id);
    return false;
  }
  if (!cache_->ckpt_save(slot, id, L, s_)) return false;
  std::vector<bf16> h(kHidden);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), hold_ + size_t(slot) * kHidden, kHidden * 2, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  last_[id] = {L, std::move(h)};
  return true;
}

long Engine::last_load(int slot, int id) {
  const auto it = last_.find(id);
  if (slot < 0 || slot >= c_.slots || it == last_.end() || cache_->ckpt_pos(id) != it->second.first ||
      cache_->ckpt_slot(id) != slot)
    return -1;
  const long L = it->second.first;
  const long q = ckpt_restore(slot, id);
  if (q < 0) return q;
  if (q != L) qlog::fail("ckpt", "last_load: buffer %d restored at %ld, saved at %ld", id, q, L);
  // the held row as the LAST step left it: Engine's (mtp_after_step) and the drafter's (Mtp::feed)
  bf16* hr = hold_ + size_t(slot) * kHidden;
  CUDA_CHECK(cudaMemcpyAsync(hr, it->second.second.data(), kHidden * 2, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  hold_pos_[slot] = L - 1;
#if M5F_MTP
  if (mtp_) mtp_->hold(slot, L - 1, hr);
#endif
  // logit row 0: the step's head op (layer.cc head.lm) on that one row — the gathered row, qlinear's decode chain
  // (a row's logits whatever R), the vocabulary halves gathered — then the step's tail
  Bufs& b = *b_;
  CUDA_CHECK(cudaMemcpyAsync(b.HR, hr, kHidden * 2, cudaMemcpyDeviceToDevice, s_));
  qlinear(W_.head, kExl3Dec, b.HR, 1, kHidden, b.LOGH, s_, ews(0));
  vpart_ = false;
  const long hw = long(kVocabHalf) * 4;
  const AgPiece pp{b.LOGH, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
  comm_->all_gather_rows(&pp, 1, 1, s_);
  lr_.assign(1, 0), rslot_.assign(1, slot), R_ = 1;
  tok_tail();
  CUDA_CHECK(cudaStreamSynchronize(s_));
#if M5F_MTP
  if (mtp_) CUDA_CHECK(cudaDeviceSynchronize());  // (the drafter's stream: its held row copied before its next draft)
#endif
  return L;
}

// server.checkpoint_inside: this step's save (model.h ckpt_inside). Refused — buffer q.id emptied — unless the step is
// a prompt piece of q.slot's sequence alone with P146 and d (q.at rounded down to kCiAlign) lies in its rows'
// positions [max(1, p0), end) (d = p0: the state as the step finds it, ckpt_save alone). Qwen3.8's form.
// Several requests (last_ckpts): each as alone, in order — points ascending, one buffer each (a point not past the
// previous saved one, or past kCiMax: refused).
void Engine::ckpt_inside_n(int slot, const std::vector<long>& at, const std::vector<int>& id) {
  ci_req_.clear(), ci_done_.clear();
  if (at.size() != id.size()) qlog::fail("ckpt", "inside: %zu points, %zu buffers", at.size(), id.size());
  for (size_t i = 0; i < at.size(); i++) ci_req_.push_back(CiReq{slot, at[i], id[i]});
}

void Engine::ci_begin(const std::vector<CiReq>& qs, const std::vector<int>& pos, const std::vector<int>& slot,
                      bool prefill, bool verify) {
  long prev = -1;
  for (const CiReq& q : qs) {
    const long d = q.at - q.at % kCiAlign;
    const bool one = q.slot >= 0 && slot.size() == 1 && slot[0] == q.slot;
    const long p0 = one ? pos.front() : 0, end = one ? long(pos.back()) + 1 : 0;
    if (q.id >= 0) last_.erase(q.id);
    if (!(one && prefill && !verify && cache_->ckpt_on() && d >= std::max(1L, p0) && d < end && d > prev &&
          int(ci_pts_.size()) < kCiMax) ||
        !cache_->ckpt_save(q.slot, q.id, d, s_)) {
      if (q.id >= 0) cache_->ckpt_drop(q.id);
      ci_done_.push_back(-1);
      continue;
    }
    ci_done_.push_back(d), prev = d;
    if (d > p0) ci_slot_ = q.slot, ci_pts_.push_back(CiPt{q.id, int(d - p0), 0, 0});
  }
}

bool Engine::ci_at(const PCtx& c) const {
  bool in = false;
  for (const CiPt& p : ci_pts_) {
    if (p.row < c.r0 || p.row >= c.r0 + c.n) continue;
    if (c.r0 != p.lo || c.r0 + c.n != p.hi)
      qlog::fail("ckpt", "inside: a GDP call of rows [%d, %d), the save planned in [%d, %d)", c.r0, c.r0 + c.n, p.lo,
                 p.hi);
    in = true;
  }
  return in;
}

void Engine::ci_copy(int gl, int i, cudaStream_t s) {
  const int id = ci_pts_.at(i).id;
  uint8_t* dst = cache_->ckpt_state(id, k_gdp_, gl);
  if (!dst) qlog::fail("ckpt", "inside: buffer %d holds no GDP state of layer %d", id, gl);
  CUDA_CHECK(cudaMemcpyAsync(dst, cache_->state(k_gdp_, gl).page(ci_slot_, 0), gdp_state_bytes(),
                             cudaMemcpyDeviceToDevice, s));
}
long Engine::ckpt_restore(int slot, int id) {
  const long q = cache_->ckpt_restore(slot, id, hist_.at(slot), s_);
  if (q < 0) return q;
  hist_[slot] = q, hold_pos_[slot] = -1, kv_gen_[slot]++;
  drop_mrows(slot);
#if M5F_MTP
  if (mtp_) mtp_->rewind(slot, q);
#endif
  return q;
}
void Engine::disk_placed(int dst, long q) {
  if (dst < 0 || dst >= c_.slots || hist_.at(dst)) qlog::fail("prefix", "placed: slot %d holds %ld positions", dst, hist_.at(dst));
  hist_[dst] = q, hold_pos_[dst] = -1, kv_gen_[dst]++;
  drop_mrows(dst);
#if M5F_MTP
  if (mtp_) mtp_->reset(dst, q);
#endif
}
long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (hist_.at(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, hist_[dst]);
  const long q = cache_->ckpt_share(dst, id, hist_.at(src), s_);
  if (q < 0) return q;
  hist_[dst] = q, hold_pos_[dst] = -1, kv_gen_[dst]++;
  drop_mrows(dst);
#if M5F_MTP
  if (mtp_) mtp_->reset(dst, q);
#endif
  return q;
}

// ---- memory (plan.md §7; DeepSeek-V4.1 1.0.2's form) ------------------------------------------------------------------
std::vector<double> Engine::mem_free() {
  auto f = PLUS_NS::mem_free(*comm_, s_);
  if (c_.mem_hard_gib > 0) {  // below the hard floor on any rank: no new step graphs (every rank: the same values)
    const bool hold = *std::min_element(f.begin(), f.end()) < c_.mem_hard_gib;
    if (hold != graphs_.holding())
      qlog::warn("graphs", "rank%d · %s (server.memory_hard_floor_gib %.1f)", c_.rank,
                 hold ? "below the hard floor: no new step graphs, new shapes run eagerly" : "above the hard floor: "
                 "step graphs captured again", c_.mem_hard_gib);
    graphs_.hold(hold);
  }
  if (graphs_.made() >= graphs_said_ + 16) {  // every 16 captures: the cache's count against its cap
    graphs_said_ = graphs_.made();
    qlog::info("graphs", "rank%d · %zu step graphs kept (cap %d) · %ld captured · %ld let go", c_.rank, graphs_.held(),
               patch::on(patch::graph_cache) ? c_.graph_cap : 32, graphs_.made(), graphs_.made() - long(graphs_.held()));
  }
  return f;
}

std::string Engine::draft_lr(const std::string& dir, long tag) {
  std::string why = "no drafter";
#if M5F_MTP
  if (mtp_) why = dir.empty() ? "no factor files" : mtp_->lr_load(dir, false);
#endif
  const auto ok = all_ranks(*comm_, why.empty() ? 1.f : 0.f, s_);
  const auto tg = all_ranks(*comm_, float(tag & 0xffffff), s_);
  for (size_t r = 0; r < ok.size(); r++)
    if (ok[r] < 0.5) return why.empty() ? "rank " + std::to_string(r) + ": no factor files of its own" : why;
#if M5F_MTP
  why = mtp_->lr_load(dir, true);
  if (!why.empty()) qlog::fail("mtp", "P3241: %s (after every rank checked its files)", why.c_str());
#endif
  if (*std::min_element(tg.begin(), tg.end()) != *std::max_element(tg.begin(), tg.end()))
    qlog::warn("mtp", "rank%d · P3241: the ranks' factors differ (each built from its own draft states)", c_.rank);
  return "";
}

double Engine::mem_reclaim(const std::function<void()>& also) {
  // the step and draft graphs outside the warm-up set let go (captured again at their next use: the same kernels, the
  // same bits; the warm-up's replay on — without a warm_end every one), the binding's also, then the free pages of the
  // process's heap (glibc keeps what a large request's tokenizing / rendering / call arguments freed: malloc_trim)
  return PLUS_NS::mem_reclaim([this] {
    if (warm_pinned_) graphs_.drop_unpinned();
    else graphs_.clear();
#if M5F_MTP
    if (mtp_) mtp_->drop_graphs(warm_pinned_);
#endif
  }, [&] {
    if (also) also();
    malloc_trim(0);
  });
}

// ---- the stall watch (server/stall.py: another thread, while a call made no progress for long) -----------------------
void Engine::draft_rec(bool begin, int B) {
  if (!begin) {
    ddone_n_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  dB_.store(B, std::memory_order_relaxed);
  dt_.store(std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_relaxed);
  dseq_n_.fetch_add(1, std::memory_order_release);
}

std::string Engine::stall_info() const {
  static const char* kKind[3] = {"prompt", "decode", "verify"};
  static const char* kMode[3] = {"eager", "decode path", "lanes"};
  std::string o;
  char b[512];
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const char* note = snote_.load(std::memory_order_relaxed);
  std::snprintf(b, sizeof b, "rank%d · the binding: %s\n", c_.rank, note ? note : "(no note)");
  o += b;
  const long last = sseq_.load(std::memory_order_acquire);
  for (long q = std::max(1L, last - 3); q <= last; q++) {
    const StepRec& r = srec_[q & 3];
    std::string sq;
    for (int i = 0; i < std::min(r.B, 4); i++)
      sq += " " + std::to_string(r.slot[i]) + "@" + std::to_string(r.pos0[i]) + "+" + std::to_string(r.n[i]);
    if (r.B > 4) sq += " …";
    std::snprintf(b, sizeof b, "rank%d · step %ld · %s · %d rows · %d sequence(s) (slot@position+rows:%s) · %d logit rows · "
                  "%s%s · %s · started %.1f s ago\n", c_.rank, r.seq, kKind[std::clamp(r.kind, 0, 2)], r.M, r.B,
                  sq.c_str(), r.R, kMode[std::clamp(r.mode, 0, 2)], r.graph ? ", graph" : "",
                  r.launched ? "launched" : "NOT launched yet (the host is inside it)", now - r.t);
    o += b;
  }
  if (!last) o += "rank" + std::to_string(c_.rank) + " · no step yet\n";
  const long dn = dseq_n_.load(std::memory_order_acquire), dd = ddone_n_.load(std::memory_order_relaxed);
  std::snprintf(b, sizeof b, "rank%d · draft calls %ld begun, %ld returned · the last: %d sequence(s), started %.1f s ago\n",
                c_.rank, dn, dd, dB_.load(std::memory_order_relaxed), dn ? now - dt_.load(std::memory_order_relaxed) : 0.0);
  o += b;
  int layer, op, coll;
  const char* name;
  stall_crumbs(&layer, &op, &name, &coll);
  std::snprintf(b, sizeof b, "rank%d · last op a plan launched: %s%s (table %d, layer %d)\n", c_.rank, name ? name : "none",
                coll ? " — its collective" : "", op, layer);
  o += b;
  const std::string cs = comm_ ? comm_->stall_state() : std::string();
  o += "rank" + std::to_string(c_.rank) + " · transport · " + (cs.empty() ? "NCCL only" : cs) + "\n";
  if (cache_ && cache_->pooled()) {
    std::snprintf(b, sizeof b, "rank%d · KV pool %zu of %zu chunks free\n", c_.rank, cache_->free_chunks(),
                  cache_->total_chunks());
    o += b;
  }
  return o;
}

std::string Engine::stall_streams() const {
  std::string o = "rank" + std::to_string(c_.rank) + " · streams (cudaStreamQuery):";
  auto q = [&](const char* n, cudaStream_t s) {
    // (a stream inside a graph capture is not queried: cudaStreamQuery there would invalidate the capture — a warm-up's
    // or a new step graph's; cudaStreamIsCapturing is legal during one)
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
      o += std::string(" ") + n + " capturing";
      return;
    }
    const cudaError_t e = cudaStreamQuery(s);
    o += std::string(" ") + n + (e == cudaSuccess ? " idle" : e == cudaErrorNotReady ? " BUSY" : " error");
  };
  q("main", s_);
  for (int i = 1; i <= Program::kMaxSides; i++) q(("side" + std::to_string(i)).c_str(), prog_.side(i));
  if (rd_s_) q("P4880", rd_s_);
  return o;
}

void Engine::warm() {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  // prompt_lp's tile (kernels/lp: [128][this rank's vocabulary half] fp32) now, before the pool takes the room left
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  int steps = 0;
  double took[2] = {0, 0};  // MemAvailable the eager runs / the graph captures took
  const int vr = has_drafter() ? c_.ndraft + 1 : 0;
  for (int B = 1; B <= c_.slots; B++)
    for (int n = 0; n <= vr; n++) {  // n 0: a plain decode step (one row a sequence), else a verify of n rows
      const int rows = n ? n : 1;
      if (B * rows > c_.logit_rows || B * rows > kDecMaxRows) continue;
      for (int rep = 0; rep < 2; rep++) {  // (eager, then the graph captured and launched)
        std::vector<int> ids, pos, slot, ss{0};
        for (int b = 0; b < B; b++) {
          for (int j = 0; j < rows; j++) ids.push_back(1000 + 7 * b + j), pos.push_back(j);
          slot.push_back(b), ss.push_back(ss.back() + rows);
        }
        const double a = mem_available_gib();
        step(ids, pos, slot, ss, n != 0, {}, false, n != 0);
        for (int b = 0; b < B; b++) reset(b);
        took[rep] += a - mem_available_gib();
        steps++;
      }
    }
  CUDA_CHECK(cudaDeviceSynchronize());
  warm_graphs_ = graphs_.held(), warm_graph_gib_ = std::max(0.0, took[1]), graphs_said_ = graphs_.made();
  qlog::ok("engine", "rank%d · warm-up · %d decode / verify steps · %.1f s · MemAvailable %.1f → %.1f GiB (eager runs "
           "%.2f · %zu graphs, %zu nodes %.2f)", c_.rank, steps,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m0, mem_available_gib(), took[0],
           graphs_.held(), graphs_.nodes(), took[1]);
}

void Engine::warm_end(double rounds_gib, long draft_made) {
  const size_t n0 = warm_graphs_;
  graphs_.pin();
  warm_graphs_ = graphs_.held();  // (the serving rounds' steps may have captured shapes the warm-up loop had not)
  if (n0 > 0) warm_graph_gib_ *= double(warm_graphs_) / double(n0);  // (the same size a graph)
#if M5F_MTP
  if (mtp_) {
    mtp_->pin_graphs();
    warm_draft_graphs_ = mtp_->graphs_held();
    draft_graph_gib_ = draft_made > 0 ? std::max(0.0, rounds_gib) / double(draft_made) : 0.0;
  }
#endif
  // the sizes as the rank that read the most (the same graphs on every rank; a rank's MemAvailable may drift up while
  // it warms — C–D 12-18: rank 1 read 0.03 GiB for the 80 graphs rank 0 read 0.39 for — and undercount them)
  const auto g = all_ranks(*comm_, float(warm_graph_gib_), s_);
  const auto d = all_ranks(*comm_, float(draft_graph_gib_), s_);
  warm_graph_gib_ = *std::max_element(g.begin(), g.end()), draft_graph_gib_ = *std::max_element(d.begin(), d.end());
  warm_pinned_ = true;
  graphs_said_ = graphs_.made();
}

double Engine::draft_budget_gib() const {  // the draft graphs up to their cap at the serving rounds' size bound
#if M5F_MTP
  if (mtp_ && patch::on(patch::step_graph))
    return double(std::max<long>(0, long(mtp_->graph_cap()) - long(warm_draft_graphs_))) * draft_graph_gib_;
#endif
  return 0.0;
}

double Engine::graph_budget_gib() const {  // (core/post_load.h; no graphs or no warm-up: 0)
  return PLUS_NS::graph_budget_gib(patch::on(patch::step_graph), patch::on(patch::graph_cache) ? c_.graph_cap : 32,
                                   long(warm_graphs_), warm_graph_gib_);
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  const size_t n = PLUS_NS::kv_pool_init(*comm_, *cache_, pool_.get(), reserve_gib, max_gib, c_.ctx, s_);
  // the post-load check (the server's hard floor): what this rank still takes after start — its step graphs up to the
  // cap at the warm-up's measured size each, rank 0's HTTP process, a dip (cfg.extra)
  std::vector<std::pair<std::string, double>> takes{
      {"step graphs " + std::to_string(warm_graphs_) + " → " +
           std::to_string(patch::on(patch::graph_cache) ? c_.graph_cap : 32), graph_budget_gib()}};
#if M5F_MTP
  if (mtp_ && warm_pinned_)  // (the draft graphs past the warm-up's, up to their cap)
    takes.push_back({"draft graphs " + std::to_string(warm_draft_graphs_) + " → " + std::to_string(mtp_->graph_cap()),
                     draft_budget_gib()});
#endif
  takes.push_back({"rank 0 server", c_.rank == 0 ? c_.mem_rank0_gib : 0.0});
  takes.push_back({"dip", c_.mem_dip_gib});
  post_load_check(*comm_, c_.mem_hard_gib, takes, s_);
  return n;
}

// ---- vision -----------------------------------------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows, const bf16* emb) {
  if (rows.size() > size_t(c_.max_rows)) qlog::fail("step", "%zu given embedding rows > %d", rows.size(), c_.max_rows);
  vrows_ = rows, nv_ = int(rows.size()), vemb_ = emb;
  if (nv_) CUDA_CHECK(cudaMemcpyAsync(d_vrows_, vrows_.data(), size_t(nv_) * 4, cudaMemcpyHostToDevice, s_));
}

// ---- taps (tests) -------------------------------------------------------------------------------------------------------
void Engine::expert_count(bool on) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (!ecnt_) CUDA_CHECK(cudaMalloc(&ecnt_, size_t(kBlocks) * 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, size_t(kBlocks) * 2 * sizeof(unsigned long long), s_));
  ecount_ = on, esteps_ = 0;
}
std::vector<double> Engine::expert_take(long* steps) {
  std::vector<unsigned long long> c(size_t(kBlocks) * 2, 0);
  if (ecnt_) CUDA_CHECK(cudaMemcpyAsync(c.data(), ecnt_, c.size() * sizeof(c[0]), cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (steps) *steps = esteps_;
  std::vector<double> out(kBlocks, 0.0);
  ebytes_.assign(kBlocks, 0.0);
  double ne = 0, nb = 0;
  for (int i = 0; i < kBlocks && esteps_; i++) {
    out[i] = double(c[2 * i]) / esteps_, ebytes_[i] = double(c[2 * i + 1]) / esteps_;
    ne += out[i], nb += ebytes_[i];
  }
  // (step_prof prints the experts; the bytes here: this rank's floor of the step's expert reads)
  qlog::info("model", "rank %d · expert count · %ld steps · Σ blocks %.1f experts · %.1f MB a step (this rank)", c_.rank,
             esteps_, ne, nb / 1e6);
  if (ecnt_) CUDA_CHECK(cudaMemsetAsync(ecnt_, 0, c.size() * sizeof(c[0]), s_));
  esteps_ = 0;
  return out;
}

void Engine::gdp_state_copy(int slot, uint8_t* host) const {
  if (slot < 0 || slot >= c_.slots) qlog::fail("gdp", "state copy: slot %d", slot);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const size_t n = gdp_state_bytes();
  for (int l = 0; l < kGdpLayers; l++) {
    GdpState st;
    CUDA_CHECK(cudaMemcpy(&st, d_gst_tbl_ + size_t(l) * c_.slots + slot, sizeof st, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host + size_t(l) * n, st.S, n, cudaMemcpyDeviceToHost));  // (S | conv: one blob)
  }
}

void Engine::set_taps(const std::vector<int>& rows) {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (int r : rows)
    if (r < 0 || r >= c_.max_rows) qlog::fail("taps", "row %d", r);
  tap_rows_ = rows;
  if (rows.empty()) return;
  Bufs& b = *b_;
  if (!b.GO) b.GO = dmalloc<bf16>(size_t(c_.max_rows) * kGdpCore);
  if (int(rows.size()) > tap_cap_) {
    if (d_tap_rows_) CUDA_CHECK(cudaFree(d_tap_rows_));
    tap_cap_ = std::max<int>(int(rows.size()), 256);
    d_tap_rows_ = dmalloc<int>(tap_cap_);
  }
  CUDA_CHECK(cudaMemcpy(d_tap_rows_, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
}

void Engine::tap(const char* name, int block, const void* src, size_t row, std::vector<long> shape, int dtype,
                 cudaStream_t s, size_t ld) {
  const std::string k = block >= 0 ? "b" + std::to_string(block) + "." + name : std::string(name);
  const size_t n = tap_rows_.size();
  Tap& t = taps_[k];
  if (t.row != row || t.cap < n) {
    if (t.d) CUDA_CHECK(cudaFree(t.d));
    t.cap = std::max<size_t>(n, 64), t.row = row;
    // (gdp.o / gdp.y: room for both ranks' heads after taps()' gather)
    CUDA_CHECK(cudaMalloc(&t.d, t.cap * row * 2));
  }
  t.shape = shape, t.dtype = dtype, t.fresh = true;
  gather_rows(src, long(ld ? ld : row), d_tap_rows_, int(n), t.d, long(row), int(row), s);
}

std::vector<Engine::TapOut> Engine::taps() {
  CUDA_CHECK(cudaStreamSynchronize(s_));
  const long n = long(tap_rows_.size());
  std::vector<TapOut> v;
  for (auto& [name, t] : taps_) {  // (a std::map: the same order on both ranks — the gathers pair up)
    if (!t.fresh) continue;
    std::vector<long> sh{n};
    sh.insert(sh.end(), t.shape.begin(), t.shape.end());
    const bool heads = name.size() > 6 && (name.compare(name.size() - 6, 6, ".gdp.o") == 0 ||
                                           name.compare(name.size() - 6, 6, ".gdp.y") == 0);
    if (heads) {  // this rank's 20 heads → both ranks' 40 (rank 0 heads 0–19): [n][1280] each → [n][2560]
      const size_t piece = size_t(n) * t.row;
      if (tap_gather_cap_ < 2 * piece) {
        if (tap_gather_) CUDA_CHECK(cudaFree(tap_gather_));
        tap_gather_cap_ = 2 * piece;
        CUDA_CHECK(cudaMalloc(&tap_gather_, tap_gather_cap_));
      }
      comm_->all_gather_bf16(static_cast<const bf16*>(t.d), static_cast<bf16*>(tap_gather_), piece / 2, s_);
      for (int r = 0; r < 2; r++)
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(t.d) + r * t.row, 2 * t.row,
                                     static_cast<uint8_t*>(tap_gather_) + r * piece, t.row, t.row, size_t(n),
                                     cudaMemcpyDeviceToDevice, s_));
      CUDA_CHECK(cudaStreamSynchronize(s_));
      if (name.compare(name.size() - 6, 6, ".gdp.o") == 0) sh = {n, 2 * kGdpH, kGdpDV};
      else sh = {n, 2 * kGdpCore};
    }
    v.push_back(TapOut{name, t.d, sh, t.dtype});
  }
  return v;
}

}  // namespace PLUS_NS

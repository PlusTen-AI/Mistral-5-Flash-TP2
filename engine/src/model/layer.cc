// layer.cc — the Mistral 5 Flash op table on core/program: per block kind the kernel calls in the reference's order
// (docs/model.md "Block order"; the eager plan is the forward), each with what it reads and writes, its row rule, the
// collective after it and the weights it reads. The derived plans (prefetch P350, graph parts P383, prefill lanes P260)
// move these calls only (core/program.h), so every one is bitwise the eager plan. Starting point: Mistral 5 Nano's
// layer.cc (the same family and table) with every MXFP8 / bf16 trunk linear an EXL3 A16 call (common kernels/exl3 —
// DeepSeek-V4.1's use of it: the step kind from the model, one workspace a stream), the FFN activation a kernel of its
// own after w1 (kernels/glue relu2c — the MXFP8 GEMM's epilogue in Nano), the reads bf16 only (no MXFP8 bytes).
//
// A program layer is a block (52): kinds gdp_dense (blocks 0, 1, 50) · gdp_dense_last (51: its FFN write is followed by
// the readout) · gdp (a bare GDP mixer) · gdp_moe · dsa_moe. pre: the embedding + S = [e, e, e] + block 0's reads.
// post: the head. Each block ends with a wres_step that writes its last sublayer and reads for the next block (the
// mixer read, and — the next block has an MoE — the shortcut read: the routing path reads S before that block's mixer).
// A lane (PCtx::lane ≥ 0) is a sub-step of one prefill sequence: its rows r0 … r0 + n − 1 at positions pos0 + r0 …;
// calls with sequence views get the lane's (d_ldseq_, d_lss_), row-wise calls only the row offset.
// SP (P261, with the lanes): the replicated row-wise ops named in kSpOps below run on this rank's half of each lane's
// rows; core/program all-gathers what a non-SP op then reads and turns an all-reduce read only by SP ops into a
// reduce-scatter (the same kernels per row: same bits). The wres boundaries write S on the own half only (S is read
// by the boundaries alone) — the all-reduces of the mixer, the FFN and the experts before them become reduce-scatters,
// the mixer / FFN reads after them gathers.
// Ablit sidecar (model/load.h R1, when the serving folder has it): GDP wo, DSA wo, the shared w2 and the latent up of
// the corrected blocks get y −= c·q·(z·x) inside the same op, after the linear (kernels/glue r1_apply; row-parallel:
// each rank's input half's share on its partial before the all-reduce — no extra collective).
// MoE (P4670 moe_join): the experts' latent partial is written beside the shared w2's partial (SF [rows][7168]) and both
// are all-reduced in one call after the shared expert; the latent norm and up run after it (the table's order holds
// for both: the base all-reduces the experts' RP on its own and the shared SF [rows][5632] after it).
#include <cstring>

#include "core/log.h"
#include "core/stage.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/fitq/fitq_dense.h"
#include "kernels/glue/glue.h"
#include "kernels/misc/misc.h"
#include "kernels/misc/p380_pdl.cuh"
#include "kernels/persist/dsa_pers.h"
#include "kernels/persist/persist.h"
#include "kernels/vision/tower.h"
#include "kernels/wres/wres.h"
#include "model/layer.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;
  return o;
}
void xw(const QLin& L, std::vector<L2Range>& v) {  // an EXL3 / FITQ linear's weight stream (the scales, signs: noise)
  if (qlin_stream(L)) v.push_back(L2Range{qlin_stream(L), qlin_stream_bytes(L)});
}
void lw(const Lin& L, std::vector<L2Range>& v) {
  if (L.pk && (!L.w || patch::on(patch::lin_pack12))) {
    v.push_back(L2Range{L.pk, size_t(L.npad / 16) * (L.k / 32) * 768});
    return;
  }
  if (L.w) v.push_back(L2Range{L.w, size_t(L.npad) * L.k * 2});
}
constexpr int H = kHidden;
constexpr int kShR = kSharedHidden / 2;  // the shared expert's hidden on this rank (3584)
constexpr int kPart = kDsaHeads * kDsaDim;  // a DSA partial row (fp32, all heads): 8192
constexpr int kDsaQh = kDsaQ / 2, kHh = kHidden / 2;
constexpr int kExpH = kMoeExperts / 2, kLatH = kMoeLatent / 2;  // P4862: a rank's router experts / latent columns  // P4860: a rank's q columns (16 heads) / wo outputs
}  // namespace

void Engine::build_program() {
  Bufs& b = *b_;
  Program& p = prog_;
  // ---- buffers
  b.bS = p.buf("S", b.S, kStreams * H * 2), b.bE = p.buf("E", b.E, H * 2), b.bA = p.buf("A", b.A, H * 2);
  b.bC = p.buf("C", b.C, H * 2), b.bFN = p.buf("FN", b.FN, H * 2);
  b.bU = p.buf("U", b.U, H * 2), b.bY = p.buf("Y", b.Y, kGdpYN * 2), b.bDB = p.buf("DB", b.DB, kGdpDB * 2);
  // P4870: the GDP + MoE blocks' U under its own name (the same memory; those kinds name only UL, the others only U —
  // every use of one ends before the next kind's first write, in stream order): its rows re-typed per step (model.cc
  // run_step: mixer output ‖ the experts' latent partial in P4870's steps, else as U)
  b.bUL = p.buf("UL", b.U, H * 2);
  b.bCORE = p.buf("CORE", b.CORE, kGdpCore * 2);
  b.bQA8 = p.buf("QA8", b.QA8, kQa8Row), b.bDBF = p.buf("DBF", b.DBF, kDbfN * 2);  // (P4827)
  b.bOQS = p.buf("OQS", b.OQS, kGdpOqSlot), b.bOQ8 = p.buf("OQ8", b.OQ8, kGdpOqRow);  // (P4861)
  b.bQKV = p.buf("QKV", b.QKV, kQkvN * 2), b.bQN = p.buf("QN", b.QN, H * 2), b.bIQ = p.buf("IQ", b.IQ, kIqN * 2);
  b.bKW = p.buf("KW", b.KW, kIkwN * 2), b.bQ8 = p.buf("Q8", b.Q8, kIqN), b.bWQ = p.buf("WQ", b.WQ, kIdxHeads * 4);
  b.bCAND = p.buf("CAND", b.CAND, kDsaLd * 8), b.bCAND2 = p.buf("CAND2", b.CAND2, 2 * kDsaLd * 8);
  b.bIDX = p.buf("IDX", b.IDX, kDsaLd * 4 + 4), b.bPART = p.buf("PART", b.PART, kPart * 4 + kDsaHeads * 4);
  b.bPART2 = p.buf("PART2", b.PART2, 2 * (kPart * 4 + kDsaHeads * 4)), b.bO = p.buf("O", b.O, kDsaQ * 2);
  b.bH1 = p.buf("H1", b.H1, kFfnHidR * 2), b.bF = p.buf("F", b.F, H * 2), b.bRL = p.buf("RL", b.RL, kMoeExperts * 4);
  b.bSF = p.buf("SF", b.SF, H * 2);  // (P4670: re-typed to kSfJoin · 2 bytes a row per step — model.cc run_step)
  b.bRID = p.buf("RID", b.RID, 40), b.bRW = p.buf("RW", b.RW, 40), b.bRWP = p.buf("RWP", b.RWP, kRwp);
  b.bZ = p.buf("Z", b.Z, kMoeLatent * 2);
  b.bRP = p.buf("RP", b.RP, kMoeLatent * 2);
  b.bRN = p.buf("RN", b.RN, kMoeLatent * 2), b.bRT = p.buf("RT", b.RT, H * 2), b.bHN = p.buf("HN", b.HN, H * 2);
  b.bHEAD = p.buf("HEAD", b.HR, 0);
  b.bKV = p.buf("kv", nullptr, 0, true, true), b.bKEYS = p.buf("keys", nullptr, 0, true, true);
  // P4820 dsa_rsplit: a DSA layer's stage (the peer's rows of the slot a row-split step attends: model.h rs_stage_)
  b.bHSP = p.buf("HSP", nullptr, 0, true, true);
  b.bGDP = p.buf("gdp", nullptr, 0, true, true);
  // names only, one whole each (layer.h): the side experts' latent partial (P4937: SF's tail, P4949: U's tail / RP)
  b.bSFT = p.buf("SFT", nullptr, 0), b.bLAT = p.buf("LAT", nullptr, 0);
  // P4836 dsa_qp: the step's packed KV rows (528 B, kDsaRow) in PART's memory — only P4836's steps use it, and those
  // write no partials (every row in P4820's split: dsa.attn writes o)
  b.bKVP = p.buf("KVP", b.PART, kDsaRow);
  b.bKST = p.buf("KST", nullptr, 0, true, true);  // P1448 dsa_fk: the key stages (model.h fk_keys)

  // ---- step-time views
  // an EXL3 call of this step (its kind: the step's flag, never M; one workspace a stream id — model.cc ews)
  auto x3 = [this](const QLin& w, const PCtx& c, const bf16* x, int ldx, bf16* y, int ldy) {
    qlinear(w, ek(), x, c.n, ldx, y, c.s, ews(c.sid), ldy);
  };
  // (ablit sidecar, load.h R1) the rank-1 correction after a linear's call on the same rows: nothing when off
  auto r1 = [](const R1& r, const PCtx& c, const bf16* x, int ldx, bf16* y, int ldy) {
    if (r.on()) r1_apply(x, ldx, r.k, r.z, r.q, r.c, y, ldy, r.n, c.n, c.s);
  };
  struct SV {
    const DsaSeq* dseq;
    const int* ss;
    int B, maxpos;
  };
  auto sv = [this](const PCtx& c) {
    if (c.lane >= 0) return SV{d_ldseq_ + c.lane, d_lss_ + 2 * c.lane, 1, lane_maxpos_.at(c.lane)};
    return SV{d_dseq_, d_ss_, B_, maxpos_};
  };
  auto BW = [this](int L) -> const BlockW& { return W_.blocks[L]; };
  // P4670: SF's row (elements) — shared ‖ latent partial while the join is on, else the shared output alone
  auto join = [] { return patch::on(patch::moe_join); };
  // (P4870 steps: shared ‖ the up's halves)
  auto sf_ld = [this, join] { return lat_mix_ ? kSfUp : join() ? kSfJoin : H; };
  // P4870 (Engine::lat_mix_): block L's U row this step — mixer output ‖ the experts' latent in a GDP + MoE block
  auto ldu = [this](int L) {
    const BlockW& B = W_.blocks[L];
    return lat_mix_ && B.ffn == 'm' && !B.dsa ? kUJoin : H;
  };
  auto R0 = [](const PCtx& c, auto* base, long row) { return base + size_t(c.r0) * row; };

  // ---- the reads a boundary makes for block L (the mixer's; its MoE's shortcut) → count
  auto reads_for = [this](int L, const PCtx& c, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& N = W_.blocks[L];
    r[0] = WresRead{};
    r[0].rho = N.attn.rho(), r[0].w = N.attn_norm, r[0].eps = kNormEps;
    r[0].y = b.A + size_t(c.r0) * H, r[0].ldy = H;
    if (N.ffn != 'm') return 1;
    r[1] = WresRead{};
    r[1].rho = N.sc.rho(), r[1].w = N.m.sc_norm, r[1].eps = kNormEps;
    r[1].y = b.C + size_t(c.r0) * H, r[1].ldy = H;
    return 2;
  };
  // the FFN's read of block L: the shared / dense w1 input (bf16)
  auto ffn_read = [this](int L, const PCtx& c, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& B = W_.blocks[L];
    r[0] = WresRead{};
    r[0].rho = B.ffnc.rho(), r[0].w = B.ffn_norm, r[0].eps = kNormEps;
    r[0].y = b.FN + size_t(c.r0) * H, r[0].ldy = H;
    return 1;
  };
  auto tap_res = [this](const PCtx& c) {
    if (tapping(c)) tap("res", c.layer, b_->S, kStreams * H * 2, {kStreams, H}, 0, c.s);
  };

  // ---- boundaries (kernels/wres): the mixer's write, the FFN's write — their write / reads (the boundary op's and P4871's
  // fused all-reduce's)
  auto attn_args = [=](const PCtx& c, bool ffn, WresWrite& w, WresRead* r) {
    const BlockW& B = BW(c.layer);
    const int lu = ldu(c.layer);
    w = WresWrite{};
    w.omega = B.attn.omega(), w.kappa = B.attn.kappa(), w.max_forget = kMaxForget;
    w.u = R0(c, b_->U, lu), w.ldu = lu;
    return ffn ? ffn_read(c.layer, c, r) : reads_for(c.layer + 1, c, r);
  };
  auto ffn_args = [=](const PCtx& c, bool moe, bool last, WresWrite& w, WresRead* r) {
    Bufs& b = *b_;
    const BlockW& B = BW(c.layer);
    const int lsf = sf_ld();
    w = WresWrite{};
    w.omega = B.ffnc.omega(), w.kappa = B.ffnc.kappa(), w.max_forget = kMaxForget;
    if (moe && lat_mix_) w.u = R0(c, b.SF, lsf) + H, w.ldu = lsf, w.u2 = R0(c, b.SF, lsf), w.ldu2 = lsf;  // (P4870)
    else if (moe) w.u = R0(c, b.RT, H), w.ldu = H, w.u2 = R0(c, b.SF, lsf), w.ldu2 = lsf;
    else w.u = R0(c, b.F, H), w.ldu = H;
    if (last) {  // the readout + final norm: the lm_head's input and the drafter's hidden (F/model.py:757-760)
      r[0] = WresRead{};
      r[0].rho = W_.readout.rho(), r[0].w = W_.norm, r[0].eps = kNormEps;
      r[0].y = R0(c, b.HN, H), r[0].ldy = H;
      return 1;
    }
    return reads_for(c.layer + 1, c, r);
  };
  auto wr_attn = [&](bool ffn, int ub) {
    // (writes: the FFN read, or the next block's reads — every read a block may need; ub: the mixer output's name, U or
    // UL)
    POp o = op("wr.attn", {b.bS, ub}, ffn ? std::vector<int>{b.bS, b.bFN} : std::vector<int>{b.bS, b.bA, b.bC},
               Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const bool fused = wf_mix_ == c.layer;  // (P4871: ar.mix ran the step in its all-reduce's kernel)
      if (fused) wf_mix_ = -1;
      if (tapping(c)) tap("mix.out", c.layer, b.U, H * 2, {H}, 0, c.s, size_t(ldu(c.layer)) * 2);
      if (!fused) {
        WresWrite w;
        WresRead r[2];
        const int nr = attn_args(c, ffn, w, r);
        wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      }
      if (tapping(c)) {
        if (ffn) tap("ffn.in", c.layer, b.FN, H * 2, {H}, 0, c.s);
        else tap_res(c);
      }
    };
    return o;
  };
  // P4828 pf_ffn_a8 (prompt steps, a FITQ pack): this rank's rows of the FFN read FN → the shared / dense w1's A8
  // operand in QA8 (P4827's a8_rows with w1's σ_in; QA8 is free here: gdp.inq read it before the mixer's reduce-scatter,
  // the next block's gdp.a8 writes it after the FFN's) — SP (own rows), so a lanes plan gathers QA8 (5,824 B a row)
  // instead of FN (11,264 B) for sh.w1q / dense.w1q. Off (or decode / verify): nothing, and not in a lanes plan
  auto ffn_a8 = [&] {
    POp o = op("ffn.a8", {b.bFN}, {b.bQA8}, Rows::kRep);
    o.prompt_none_off = patch::pf_ffn_a8, o.dec_none = true;
    o.run = [=](const PCtx& c) {
      if (!prefill_ || !patch::on(patch::pf_ffn_a8)) return;
      const BlockW& B = BW(c.layer);
      const QLin& L = B.ffn == 'm' ? B.m.sh1 : B.f.w1;
      if (!L.fitq()) qlog::fail("model", "P4828 pf_ffn_a8: a FITQ pack's w1 only");
      a8_rows(R0(c, b_->FN, H), H, L.f.sin, H, fitq_model().a8_xr, R0(c, b_->QA8, kQa8Row), kQa8Row, c.n, c.s);
    };
    return o;
  };
  auto wr_ffn = [&](bool moe, bool last) {
    POp o = op("wr.ffn", moe ? std::vector<int>{b.bS, b.bSF, b.bRT} : std::vector<int>{b.bS, b.bF},
               last ? std::vector<int>{b.bS, b.bHN} : std::vector<int>{b.bS, b.bA, b.bC}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      const int lsf = sf_ld();
      const bool fused = wf_ffn_ == c.layer;  // (P4871: ar.ffn ran the step in its all-reduce's kernel)
      if (fused) wf_ffn_ = -1;
      if (tapping(c)) {
        if (moe) {  // (ffn.out = bf16(routed + shared): taps() makes it from these two)
          if (lat_mix_) tap("moe.routed", c.layer, b.SF + H, H * 2, {H}, 0, c.s, size_t(lsf) * 2);
          else tap("moe.routed", c.layer, b.RT, H * 2, {H}, 0, c.s);
          tap("moe.shared", c.layer, b.SF, H * 2, {H}, 0, c.s, size_t(lsf) * 2);
        } else {
          tap("ffn.out", c.layer, b.F, H * 2, {H}, 0, c.s);
        }
      }
      if (!fused) {
        WresWrite w;
        WresRead r[2];
        const int nr = ffn_args(c, moe, last, w, r);
        wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, nullptr, 0, &w, r, nr, c.s);
      }
      tap_res(c);
      if (last && tapping(c)) tap("hidden", -1, b.HN, H * 2, {H}, 0, c.s);
    };
    return o;
  };
  // P4871 ar_wres (decode / verify plans: PColl::dec_only, the patch's need): the mixer's / FFN's all-reduce as its own
  // op right before the boundary — over RDMA the pair's fused path with the boundary's step in its kernel (kernels/wres
  // wres_ar_step: the same sums, the same step: the same bits; the boundary op then skips its call), else the plain
  // all-reduce (the boundary op runs). The op's own all-reduce is off in those plans (PColl::on); lanes plans keep it and
  // never issue these. No buffers declared: its reads / writes are the all-reduce's and the boundary op's after it, on
  // the main stream in the table's order (both declare theirs). An update of two parts (P4870's shared ‖ up): the
  // shared summed, the up gathered by halves (wres_ar_step two 2: 16.5 KiB a row on the link instead of the
  // all-reduce's 22 — the same bytes as that all-reduce over the −0.0 halves); fused only in decode / verify steps
  auto ar_wres = [&](const char* name, std::function<bf16*(const PCtx&)> buf, std::function<int(const PCtx&)> ld,
                     std::function<bool(const PCtx&)> fuse, std::function<int(const PCtx&, WresWrite&, WresRead*)> args,
                     int* flag) {
    POp o = op(name, {}, {}, Rows::kCols);
    o.coll.kind = PColl::kCustom, o.coll.dec_only = true, o.coll.need = patch::ar_wres;
    o.coll.custom = [=](const PCtx& c, PComm& cm, bool async) -> int {
      bf16* u = buf(c);
      const int l = ld(c);
      if (!prefill_ && c.lane < 0 && fuse(c)) {
        WresWrite w;
        WresRead r[2];
        const int nr = args(c, w, r);
        const int two = w.u2 ? 2 : 0;
        bf16* S = R0(c, b_->S, kStreams * H);
        if (comm_->ar_rows(u, c.n, l, two ? H + kHh : l, c.s, [&](const ArRowsDesc& d, cudaStream_t x) {
              wres_ar_step(d, two, S, kStreams * H, &w, r, nr, x);
            })) {
          *flag = c.layer;
          return -1;
        }
      }
      const int t = cm.all_reduce(u, size_t(c.n) * l, false, c.s, async);
      if (!async) cm.join(t, c.s);
      return async ? t : -1;
    };
    return o;
  };
  auto no_plain = [] { return !patch::on(patch::ar_wres); };  // (P4871: the op's all-reduce in ar.mix / ar.ffn)

  // P4861 gdp_owo: this call runs P4864's form — every prompt step's call with the gate on (model.cc: a prompt step, the
  // whole wo loaded — a row's form by its kind, never by M, lane or plan): gdp.q8 for every row of the call, gdp.wo on
  // its rows (a lanes SP plan: this rank's SP part of the lane; eager / decode-path / lanes without SP: every row of the
  // call, on both ranks). Generated rows (decode / verify / draft) keep the input halves + all-reduce
  auto owo = [this](const PCtx& c) { return prefill_ && patch::on(patch::gdp_owo_step); };
  // ---- GDP mixer (40 blocks): the input projections (this rank's 20 heads: four EXL3 linears into Y's columns, the
  // bf16 [w_decay ‖ w_beta] into DB) → the core → wo (EXL3, input half) → all-reduce
  auto gdp_ops = [&](std::vector<POp>& v, int ub) {
    // P4827 pf_gdp_a8 (prompt steps, a FITQ pack): this rank's rows of the mixer read A → the GDP input group's A8
    // operand QA8 (gdp.a8) and both ranks' heads' decay | β DBF (gdp.db) — both SP (P261: own rows), so a lanes plan
    // gathers QA8 (5,824 B a row) and DBF (320 B) instead of A (11,264 B) and each rank quantizes only its rows; gdp.inq
    // runs the group on QA8 (common fitq_linear_n's given operand: quant_k's bytes) — the same operand, the same calls:
    // same bits. Off (or decode / verify): these three do nothing and their reads / writes are not in a lanes plan
    {
      POp o = op("gdp.a8", {b.bA}, {b.bQA8}, Rows::kRep);
      o.prompt_none_off = patch::pf_gdp_a8, o.dec_none = true;
      o.run = [=](const PCtx& c) {
        if (!prefill_ || !patch::on(patch::pf_gdp_a8)) return;
        const GdpLin& g = BW(c.layer).g;
        if (!g.wq.fitq()) qlog::fail("model", "P4827 pf_gdp_a8: a FITQ pack's GDP input group only");
        a8_rows(R0(c, b_->A, H), H, g.wq.f.sin, H, fitq_model().a8_xr, R0(c, b_->QA8, kQa8Row), kQa8Row, c.n, c.s);
      };
      v.push_back(o);
    }
    {
      POp o = op("gdp.db", {b.bA}, {b.bDBF}, Rows::kRep);
      o.prompt_none_off = patch::pf_gdp_a8, o.dec_none = true;
      o.run = [=](const PCtx& c) {
        if (!prefill_ || !patch::on(patch::pf_gdp_a8)) return;
        lin_forward(BW(c.layer).g.dbf, R0(c, b_->A, H), R0(c, b_->DBF, kDbfN), c.n, c.s);
      };
      v.push_back(o);
    }
    {
      // (reads A only in its fallback — a step without lanes, every row there in stream order; not named: a lanes plan
      // would gather A for it)
      POp o = op("gdp.inq", {b.bQA8}, {b.bY}, Rows::kHeads);
      // (dec_none: decode-path plans leave its buffers and weights out — no second copy of gdp.in's L2 prefetch ranges)
      o.prompt_none_off = patch::pf_gdp_a8, o.dec_none = true;
      o.run = [=](const PCtx& c) {
        if (!prefill_ || !patch::on(patch::pf_gdp_a8)) return;
        Bufs& b = *b_;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        const GdpLin& g = BW(c.layer).g;
        bf16* y = R0(c, b.Y, kGdpYN);
        const FitqCall fc[4] = {{&g.wq.f, R0(c, b.A, H), H, y + kGdpYq, kGdpYN}, {&g.wk.f, R0(c, b.A, H), H, y + kGdpYk, kGdpYN},
                                {&g.wv.f, R0(c, b.A, H), H, y + kGdpYv, kGdpYN}, {&g.wz.f, R0(c, b.A, H), H, y + kGdpYz, kGdpYN}};
        const FitqOp8 op{R0(c, b.QA8, kQa8Row), kQa8Row};
        if (fitq_linear_n(fc, 4, ek(), c.n, c.s, ews(c.sid), &op)) return;
        // (not taken — a call of ≤ 64 rows: a step without lanes, or a lane of a step model.cc runs without SP for
        // it; A holds every row) the group on A as gdp.in calls it
        const QCall cs[4] = {{&g.wq, R0(c, b.A, H), H, y + kGdpYq, kGdpYN}, {&g.wk, R0(c, b.A, H), H, y + kGdpYk, kGdpYN},
                             {&g.wv, R0(c, b.A, H), H, y + kGdpYv, kGdpYN}, {&g.wz, R0(c, b.A, H), H, y + kGdpYz, kGdpYN}};
        if (c.lane >= 0 && rwp_step_) qlog::fail("model", "P4827: the GDP input group not taken in an SP lane (%d rows)", c.n);
        if (!qlinear_n(cs, 4, ek(), c.n, c.s, ews(c.sid)))
          for (const QCall& q : cs) x3(*q.w, c, R0(c, b.A, H), H, q.y, kGdpYN);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const GdpLin& g = W_.blocks[L].g;
        for (const QLin* x : {&g.wq, &g.wk, &g.wv, &g.wz}) xw(*x, v);
      };
      v.push_back(o);
    }
    {
      POp o = op("gdp.in", {b.bA}, {b.bY, b.bDB}, Rows::kHeads);
      o.prompt_none_on = patch::pf_gdp_a8;  // (P4827: gdp.inq in its place in prompt steps)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (prefill_ && patch::on(patch::pf_gdp_a8)) return;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        const GdpLin& g = BW(c.layer).g;
        const bf16* x = R0(c, b.A, H);
        bf16* y = R0(c, b.Y, kGdpYN);
        // P1320 exl3_dkn (dec kinds): the four as one call when their widths agree — each output its own call's bits
        const QCall cs[4] = {{&g.wq, x, H, y + kGdpYq, kGdpYN}, {&g.wk, x, H, y + kGdpYk, kGdpYN},
                                {&g.wv, x, H, y + kGdpYv, kGdpYN}, {&g.wz, x, H, y + kGdpYz, kGdpYN}};
        // decode: the small bf16 [w_decay ‖ w_beta] first — the FITQ group's weight stream (launched as a programmatic
        // dependent) starts under it instead of the next op waiting on it (independent outputs: the same bits)
        if (!prefill_) lin_forward(g.db, x, R0(c, b.DB, kGdpDB), c.n, c.s);
        // P4989 inproj_cap (decode / verify, a GDP + MoE block with P4949's routed experts beside it on side stream 1):
        // the group's grid at most inproj_ctas() CTAs, each CTA its items in turn (common fitq_cta_cap) — the SMs keep
        // room for the experts' CTAs (k_gemm_dec_fq: 2 an SM fill the register file), the same bits
        const int cap = inproj_ctas(c.layer, c.n);
        const int was = cap ? fitq_cta_cap(cap) : 0;
        // P4984 inproj_stripe (decode / verify, kSideSplit < rows ≤ 32): the group by common P1432's whole-k stripe form
        // (fitq_stripe: rot_n, then one CTA a 128-column block — 120 CTAs of ~23–29 KB shared memory and 64 registers
        // instead of fk_k's 720 split CTAs — room on the SMs for the routed experts' CTAs beside it), the same bits.
        // Up to kSideSplit rows P4999 keeps the routing on main (nothing beside the in-proj): fk_k's path stays
        const bool st = !prefill_ && c.n > kSideSplit && c.n <= 32 && patch::on(patch::inproj_stripe);
        const int was_st = st ? fitq_stripe(1) : 0;
        // (prompt chunks: FITQ members on one operand — fitq_linear_n; EXL3 takes the dec kind only)
        if (!qlinear_n(cs, 4, ek(), c.n, c.s, ews(c.sid)))
          for (const QCall& q : cs) x3(*q.w, c, x, H, q.y, kGdpYN);
        if (st) fitq_stripe(was_st);
        if (cap) fitq_cta_cap(was);
        if (prefill_) lin_forward(g.db, x, R0(c, b.DB, kGdpDB), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const GdpLin& g = W_.blocks[L].g;
        for (const QLin* x : {&g.wq, &g.wk, &g.wv, &g.wz}) xw(*x, v);
        lw(g.db, v);
      };
      v.push_back(o);
    }
    {
      POp o = op("gdp.core", {b.bY, b.bDB, b.bDBF, b.bGDP}, {b.bCORE, b.bGDP}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        const BlockW& B = BW(c.layer);
        const int S = c_.slots;
        // (P4827 prompt steps: this rank's heads' decay | β in DBF at 80 · rank)
        const bool dbf = prefill_ && patch::on(patch::pf_gdp_a8);
        bf16* const dbb = dbf ? b.DBF + kGdpDB * c.rank : b.DB;
        const long ldb = dbf ? kDbfN : kGdpDB;
        const GdpIn in = gdp_in(R0(c, b.Y, kGdpYN), kGdpYN, dbb + size_t(c.r0) * ldb, ldb);
        bf16* core = R0(c, b.CORE, kGdpCore);
        GdpState* const* st = d_gst_ + size_t(B.gi) * S;
        if (verify_) {
          GdpRec* const* rc = d_grec_ + size_t(B.gi) * S;
          gdp_verify(B.g.core, in, core, st, rc, rc, d_npend_, q.ss, q.B, c.n, c.s);
        } else if (ci_at(c)) {  // server.checkpoint_inside: the rows before each saved one, the state into its
          const int* ps = d_lss_ + 2 * kMaxLanes;  // buffer, then the rest (one sequence: its state is st[0])
          auto piece = [&](int r, int n, const int* pss) {
            gdp_forward(GdpKind::prefill, B.g.core,
                        gdp_in(b.Y + size_t(r) * kGdpYN, kGdpYN, dbb + size_t(r) * ldb, ldb),
                        b.CORE + size_t(r) * kGdpCore, st, pss, 1, n, c.s, nullptr, d_pos_ + r);
          };
          int r = c.r0, last = -1;
          for (int i = 0; i < int(ci_pts_.size()); i++) {
            const int row = ci_pts_[i].row;
            if (row < c.r0 || row >= c.r0 + c.n) continue;
            if (row > r) piece(r, row - r, ps + 4 * i);
            ci_copy(B.gi, i, c.s);
            r = row, last = i;
          }
          piece(r, c.r0 + c.n - r, ps + 4 * last + 2);
        } else {
          const bool t = tapping(c);
          gdp_forward(prefill_ ? GdpKind::prefill : GdpKind::dec, B.g.core, in, core, st, q.ss, q.B, c.n, c.s,
                      t ? R0(c, b.GO, kGdpCore) : nullptr, d_pos_ + c.r0);  // (pos: P2966's chunk grid)
          if (t) tap("gdp.o", c.layer, b.GO, kGdpCore * 2, {kGdpH, kGdpDV}, 0, c.s);
        }
        if (tapping(c)) tap("gdp.y", c.layer, b.CORE, kGdpCore * 2, {kGdpCore}, 0, c.s);
      };
      v.push_back(o);
    }
    // P4861 gdp_owo (P4864's steps: every prompt step, the whole wo loaded): this rank's heads of every row of the call
    // as the whole wo's A8 operand blocks (gdp.q8, the slot OQS) → its gather (OQ8: both ranks' slots of a row) → gdp.wo
    // on the whole wo, U complete — its all-reduce (and P4871's ar.mix) not issued (PColl::off); wr.attn's step runs on
    // U (the boundary op's call, not ar.mix's kernel). In a lanes plan with SP the gather is the row exchange (each
    // rank the peer's slot of its own SP rows) and gdp.wo runs row-owned (core/program POp::sp_own: its own rows, every
    // head; wr.attn, an SP op, reads U's own rows); in eager, decode-path and non-SP lanes plans the gather holds every
    // row of the call and gdp.wo runs them all on both ranks (the same calls per row: fitq_linear_n on the given
    // operand — above 64 rows the prompt GEMM, at ≤ 64 common FitqOp8::dec's decode kernel: the same bits). Generated
    // steps: gdp.q8 does nothing, its gather is never issued
    {
      POp o = op("gdp.q8", {b.bCORE}, {b.bOQS}, Rows::kHeads);
      o.prompt_none_off = patch::gdp_owo_step, o.dec_none = true;
      o.run = [=](const PCtx& c) {
        if (!owo(c)) return;
        const GdpLin& g = BW(c.layer).g;
        gdp_oq8(R0(c, b_->CORE, kGdpCore), kGdpCore, g.wof.f.sin + size_t(c.rank) * kGdpCore, fitq_model().a8_xr,
                g.wo_r1.on() ? g.wo_r1.z : nullptr, R0(c, b_->OQS, kGdpOqSlot), kGdpOqSlot, c.n, c.s);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bOQS}, o.coll.writes = {b.bOQ8};
      o.coll.need = patch::gdp_owo_step, o.coll.xchg = patch::gdp_owo_step;  // (every plan while the gate is on)
      o.coll.pieces = [this, R0](const PCtx& c, AgPiece* pc) {
        pc[0] = AgPiece{R0(c, b_->OQS, kGdpOqSlot), R0(c, b_->OQ8, kGdpOqRow), kGdpOqSlot, kGdpOqRow, 0, kGdpOqSlot,
                        kGdpOqSlot};
        return 1;
      };
      v.push_back(o);
    }
    {
      // (P4870 steps, a GDP + MoE block: U's row is wo's output ‖ the experts' latent partial — the all-reduce sums both)
      POp o = op("gdp.wo", {b.bCORE, b.bOQ8}, {ub}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const int lu = ldu(c.layer);
        if (owo(c)) {  // P4861: the call's rows (SP: its own), the whole wo on the gathered operand — U complete
          const GdpLin& g = BW(c.layer).g;
          uint8_t* q = R0(c, b.OQ8, kGdpOqRow);
          gdp_oq8_join(q, kGdpOqRow, c.n, c.s);
          const FitqCall fc{&g.wof.f, R0(c, b.CORE, kGdpCore), kGdpCore, R0(c, b.U, lu), lu};
          const FitqOp8 op8{q, kGdpOqRow, 1};  // (dec: a call of ≤ 64 rows by the decode kernel — the same bits)
          if (!fitq_linear_n(&fc, 1, ek(), c.n, c.s, ews(c.sid), &op8))
            qlog::fail("model", "P4861: the whole gdp.wo not taken on its operand (%d rows)", c.n);
          if (g.wo_r1.on()) gdp_r1_owo(q, kGdpOqRow, g.wo_r1.q, g.wo_r1.c, R0(c, b.U, lu), lu, H, c.n, c.s);
          return;
        }
        x3(BW(c.layer).g.wo, c, R0(c, b.CORE, kGdpCore), kGdpCore, R0(c, b.U, lu), lu);  // (a partial: the input half)
        r1(BW(c.layer).g.wo_r1, c, R0(c, b.CORE, kGdpCore), kGdpCore, R0(c, b.U, lu), lu);  // (ablit: this half's share)
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { xw(W_.blocks[L].g.wo, v); };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = ub;
      o.coll.on = no_plain;
      o.coll.off = patch::gdp_owo_step;  // (P4861: U complete — no all-reduce in any plan)
      o.sp = true, o.sp_own = patch::gdp_owo_step;  // (P4861)
      o.coll.window = ub == b.bUL ? 2 : 0;  // (M5F_L2PF window 2: a GDP + MoE block's — it spans the routed experts)
      v.push_back(o);
    }
    // P4871: the all-reduce of U (UL's rows: + the experts' latent) with wr.attn's step (FFN read or the next block's)
    POp mx = ar_wres(
        "ar.mix", [this, ldu, R0](const PCtx& c) { return R0(c, b_->U, ldu(c.layer)); },
        [ldu](const PCtx& c) { return ldu(c.layer); }, [](const PCtx&) { return true; },
        [this, attn_args](const PCtx& c, WresWrite& w, WresRead* r) {
          return attn_args(c, W_.blocks[c.layer].ffn != 0, w, r);
        },
        &wf_mix_);
    mx.coll.window = ub == b.bUL ? 2 : 0;
    mx.coll.reads = {b.bLAT};  // (P4949: the side experts' latent partial in U's tail — joined before it)
    mx.coll.off = patch::gdp_owo_step;  // (P4861: U complete — wr.attn runs its own step)
    v.push_back(mx);
  };

  // ---- DSA mixer (12 blocks; kernels/dsa, dsa.md's order)
  // P380 + P4684 dec_pdl_more: an op whose first launch is a programmatic dependent at M rows (core/program: cuts before
  // joins)
  auto p380_first = [](POp& o) { o.pdl = [](int M) { return p380::on(M) && patch::on(patch::dec_pdl_more); }; };
  // P4682 dsa_idx_side: the indexer's preparation on side stream 2 in decode / verify plans, beside dsa.qkv
  auto idx_side = [](POp& o) {
    o.side = true, o.stream = 2, o.side_rows = kDecMaxRows, o.gate = patch::dsa_idx_side;
  };
  // P4820 dsa_rsplit (model.h rs_on_): this call's rows in the row split (from c.r0: the step's rows below rs_split_ —
  // a lane holds such rows only or none, run_step cuts a lane there), and the rows this rank attends of them: its SP
  // part of a lane (P261), else every one (eager: both ranks every row — wo reads every row there)
  auto rs_n = [this](const PCtx& c) { return rs_on_ ? std::clamp(rs_split_ - c.r0, 0, c.n) : 0; };
  // P4860 dsa_wsplit: this call's DSA wq / wo by column halves (decode / verify steps, a FITQ pack's split layout,
  // TP2): each rank its own half, then a row all-gather — else every column (the halves of the split layout)
  auto wsp = [this](const PCtx& c) {
    return patch::on(patch::dsa_wsplit) && !prefill_ && c.lane < 0 && W_.blocks[c.layer].d.split && pc_ &&
           pc_->world() == 2;
  };
  // P4881 dsa_idx_dense: a decode / verify step of rows all below position 2,048 (model.cc idx_dense_: a graph key) —
  // the selection is every key: the indexer's query side, idx_select and the lists' gather are skipped (idx_merge
  // writes the dense lists without reading them)
  auto idense = [this](const PCtx& c) { return idx_dense_ && !prefill_ && c.lane < 0; };
  // P814 pers_sel / P815 pers_pom (common kernels/persist, kernels/persist/dsa_pers.h): a decode / verify call (TP2,
  // eager rows from 0) whose selection / partial merge runs as one worker across its exchange (dsa.psel / dsa.pom) —
  // the scores' workspace holds the call's rows (pers_sel), the exchanges are the custom gathers (P4881 dsa.selx,
  // P4820 dsa.attn.x) the workers replace
  auto pdec = [this](const PCtx& c) { return !prefill_ && c.lane < 0 && c.r0 == 0 && pc_ && pc_->world() == 2; };
  auto psel = [this, idense, pdec](const PCtx& c) {
    return patch::on(patch::pers_sel) && patch::on(patch::dsa_idx_dense) && pdec(c) && !idense(c) &&
           dsa_psel_fits(maxpos_, c.rank) && size_t(c.n) * idx_score_ld(maxpos_, c.rank, 2) * 4 <= idx_ws_bytes_;
  };
  auto pom = [this, rs_n, pdec](const PCtx& c) {
    return patch::on(patch::pers_pom) && patch::on(patch::dsa_rsplit) && pdec(c) && rs_n(c) == 0;
  };
  auto rs_rows = [this](const PCtx& c, int ns, int& r0, int& n) {
    r0 = c.r0, n = ns;
    if (c.lane >= 0 && rwp_step_) {
      const int h = (c.n + 1) / 2;
      r0 = c.r0 + c.rank * h, n = std::max(0, std::min(h, ns - c.rank * h));
    }
  };
  // P4836 dsa_qp (P4837 dsa_qp_step: run_step's gate — P4836 on, every row of the step in P4820's split): this lanes
  // call runs P4836's form (the plan's SP marks are P4837's: dsa.kvp / qn / iq / ikw / query on the SP part, dsa.attn
  // row-owned)
  auto qp = [](const PCtx& c) { return c.lane >= 0 && patch::on(patch::dsa_qp_step); };
  // a call on its lane's SP part only (core/program: an SP / row-owned call) → the lane's whole view (rs_rows then picks
  // that part again: Lanes::own / part are rs_rows' halves)
  auto lane_ctx = [this](const PCtx& c) {
    PCtx l = c;
    if (c.lane >= 0 && c.n < lanes_.rows(c.lane)) l.r0 = lanes_.off(c.lane), l.n = lanes_.rows(c.lane);
    return l;
  };
  // P1448 dsa_fk (model.h fk_on_): this lanes call selects its rank's attended rows against the key stage — the rows
  // [ra, ra + rn) of the step (rs_rows' part of the lane; the view d_fkseq_ + lane)
  auto fk = [this](const PCtx& c) { return fk_on_ && c.lane >= 0; };
  auto fk_rows = [this](const PCtx& c, int& ra, int& rn) {
    const int o = lanes_.off(c.lane), n = lanes_.rows(c.lane), h = (n + 1) / 2;
    ra = o + c.rank * h, rn = std::max(0, std::min(h, n - c.rank * h));
  };
  // dsa.attn's partial gather of a call's rows from c.r0 + ns (P4820: past the split's rows; else ns 0)
  auto part_pieces = [this](const PCtx& c, int ns, AgPiece* pc) {
    Bufs& b = *b_;
    const long pr = long(kPart) * 4, lr = long(kDsaHeads) * 4;
    const size_t r = size_t(c.r0) + ns;
    pc[0] = AgPiece{b.PART + r * kPart, b.PART2 + r * 2 * kPart, pr, 2 * pr, 0, pr, int(pr)};
    pc[1] = AgPiece{b.LSE + r * kDsaHeads, b.LSE2 + r * 2 * kDsaHeads, lr, 2 * lr, 0, lr, int(lr)};
    return 2;
  };
  auto dsa_ops = [&](std::vector<POp>& v) {
    {  // P4820: the peer's rows of positions rs_from_ … rs_p0_ − 1 (the stage lacks them) → this layer's stage, once a
       // step (the first lane), hoisted under the previous FFN front; no collective unless the patch is on, none in
       // decode plans (rs_gather: model.cc)
      POp o = op("dsa.ctx", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {}, o.coll.writes = {b.bHSP}, o.coll.window = 0;
      o.coll.need = patch::dsa_rsplit;
      o.coll.on = [] { return false; };
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) -> int {
        if (!rs_on_ || c.r0 != 0) return -1;
        return rs_gather(W_.blocks[c.layer].di, async, c.s);
      };
      o.hoist = true;
      v.push_back(o);
    }
    {  // P1448 dsa_fk: both ranks' keys of positions fk_from_ … the step's start → this layer's key stage, once a step
       // (the first lane), hoisted as dsa.ctx; nothing unless fk_on_ (fk_gather: model.cc)
      POp o = op("dsa.kctx", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bKEYS}, o.coll.writes = {b.bKST}, o.coll.window = 0;
      o.coll.need = patch::dsa_fk;
      o.coll.on = [] { return false; };
      o.coll.custom = [this](const PCtx& c, PComm&, bool async) -> int {
        if (!fk_on_ || c.lane < 0 || c.r0 != 0) return -1;
        return fk_gather(W_.blocks[c.layer].di, async, c.s);
      };
      o.hoist = true;
      v.push_back(o);
    }
    {
      POp o = op("dsa.qkv", {b.bA}, {b.bQKV}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("mix.in", c.layer, b.A, H * 2, {H}, 0, c.s);
        const DsaW& d = BW(c.layer).d;
        const bf16* x = R0(c, b.A, H);
        bf16* y = R0(c, b.QKV, kQkvN);
        QCall cs[4];
        int n = 0;
        if (!d.split) {
          cs[n++] = {&d.wq, x, H, y, kQkvN};
        } else if (wsp(c)) {  // P4860: this rank's 16 heads (dsa.qx gathers the peer's)
          cs[n++] = {&d.qh[c.rank], x, H, y + c.rank * kDsaQh, kQkvN};
        } else {  // (the split layout, every head: the two halves — the whole call's bits)
          cs[n++] = {&d.qh[0], x, H, y, kQkvN};
          cs[n++] = {&d.qh[1], x, H, y + kDsaQh, kQkvN};
        }
        cs[n++] = {&d.wk, x, H, y + kDsaQ, kQkvN};
        cs[n++] = {&d.wv, x, H, y + kDsaQ + 256, kQkvN};
        if (!qlinear_n(cs, n, ek(), c.n, c.s, ews(c.sid)))  // (P1320 / fitq_linear_n, same bits)
          for (int i = 0; i < n; i++) x3(*cs[i].w, c, x, H, cs[i].y, kQkvN);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const DsaW& d = W_.blocks[L].d;
        if (!d.split) xw(d.wq, v);
        else if (patch::on(patch::dsa_wsplit)) xw(d.qh[c_.rank], v);  // (decode plans: the half it reads)
        else xw(d.qh[0], v), xw(d.qh[1], v);
        for (const QLin* x : {&d.wk, &d.wv}) xw(*x, v);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.kv", {b.bQKV}, {b.bKV, b.bHSP}, Rows::kRep);
      o.prompt_none_on = patch::dsa_qp_step;  // (P4836: dsa.kvp / dsa.kvx store the rows)
      o.run = [=](const PCtx& c) {
        if (qp(c)) return;
        Bufs& b = *b_;
        const bf16* k = R0(c, b.QKV, kQkvN) + kDsaQ;
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, c.n, kv, c.s);
        // P4820: the split's rows also into the stage at the peer's local index (its tokens: the peer's writer's bytes)
        if (const int ns = rs_n(c))
          dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, ns,
                       dsa_kv_peer(kv, rs_stage(BW(c.layer).di)), c.s);
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      // P4836 dsa_qp: this rank's SP rows' KV rows — dsa_kv_store's writer into KVP at the step row (a view of one
      // rank: token t at row t − the step's first position) — gathered for dsa.kvx; nothing otherwise
      POp o = op("dsa.kvp", {b.bQKV}, {b.bKVP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!qp(c)) return;
        Bufs& b = *b_;
        const int n = std::min(c.n, M_ - c.r0);  // (P261's odd last lane: rank 1's scratch row past the step)
        if (n <= 0) return;
        const bf16* k = R0(c, b.QKV, kQkvN) + kDsaQ;
        DsaKv w;
        w.kv = reinterpret_cast<uint8_t*>(b.PART) - size_t(pos_[0]) * kDsaRow, w.rank = 0, w.nrank = 1;
        dsa_kv_store(k, kQkvN, k + 256, kQkvN, d_rslot_ + c.r0, d_pos_ + c.r0, n, w, c.s);
      };
      v.push_back(o);
    }
    {
      // P4836 dsa_qp: every row's KV row (KVP, gathered) → this rank's cache (its tokens) and the stage (the peer's:
      // P4820's split) — the bytes dsa.kv writes; nothing otherwise
      POp o = op("dsa.kvx", {b.bKVP}, {b.bKV, b.bHSP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!qp(c)) return;
        Bufs& b = *b_;
        const int di = BW(c.layer).di;
        dsa_kv_put(reinterpret_cast<const uint8_t*>(b.PART) + size_t(c.r0) * kDsaRow, d_rslot_ + c.r0, d_pos_ + c.r0,
                   c.n, kv_.at(di), rs_n(c) ? rs_stage(di) : nullptr, c.s);
      };
      v.push_back(o);
    }
    {
      // P4860 dsa_wsplit (decode / verify): the peer's 16 heads of q into QKV (each rank computed its own half in
      // dsa.qkv) — a row all-gather in place, 8 KiB a row a rank; nothing in prompt steps or with the patch off
      POp o = op("dsa.qx", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bQKV}, o.coll.writes = {b.bQKV};
      o.coll.need = patch::dsa_wsplit;
      // (lanes plans: none — PColl::dec_only; issued there it ended a segment a lane for a call that does nothing)
      o.coll.dec_only = true;
      o.prompt_none_on = patch::dsa_qp_step;  // (P4836: QKV holds the SP part only; nothing here in prompt steps)
      // P4933 dsa_qx_async (decode-path plans): with a ticket — QKV's first later reader is dsa.attn, so the async pass
      // joins it before dsa.selx (the next collective), dsa.sel and the indexer's side join between; window 1 (M5F_L2PF)
      o.coll.async = [] { return patch::on(patch::dsa_qx_async); };
      o.coll.window = 1;
      o.coll.custom = [this, wsp](const PCtx& c, PComm& cm, bool async) -> int {
        if (!wsp(c)) return -1;
        Bufs& b = *b_;
        bf16* y = b.QKV + size_t(c.r0) * kQkvN;
        const long ld = long(kQkvN) * 2;
        const AgPiece pc{y + c.rank * kDsaQh, y, ld, ld, 0, long(kDsaQh) * 2, kDsaQh * 2};
        return cm.gather_rows(&pc, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.qn", {b.bA}, {b.bQN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (idense(c)) return;  // (P4881)
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        dsa_qnorm(R0(c, b.A, H), H, IdxNorm{d.iqn_w, d.iqn_b}, c.n, R0(c, b.QN, H), H, c.s);
      };
      idx_side(o);
      p380_first(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.iq", {b.bQN}, {b.bIQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (idense(c)) return;  // (P4881)
        Bufs& b = *b_;
        x3(BW(c.layer).d.iq, c, R0(c, b.QN, H), H, R0(c, b.IQ, kIqN), kIqN);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { xw(W_.blocks[L].d.iq, v); };
      idx_side(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.ikw", {b.bA}, {b.bKW}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        lin_forward(BW(c.layer).d.ikw, R0(c, b.A, H), R0(c, b.KW, kIkwN), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { lw(W_.blocks[L].d.ikw, v); };
      idx_side(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.kstore", {b.bKW}, {b.bKEYS, b.bKST}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        idx_kstore(R0(c, b.KW, kIkwN), kIkwN, IdxNorm{d.ikn_w, d.ikn_b}, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                   keys_.at(BW(c.layer).di), c.s);
        // P1448: every row's key into the stage too (one rank's view: the same writer, the same bytes)
        if (fk(c))
          idx_kstore(R0(c, b.KW, kIkwN), kIkwN, IdxNorm{d.ikn_w, d.ikn_b}, d_rslot_ + c.r0, d_pos_ + c.r0, c.n,
                     fk_keys(BW(c.layer).di), c.s);
      };
      idx_side(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.query", {b.bIQ, b.bKW}, {b.bQ8, b.bWQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (idense(c)) return;  // (P4881)
        Bufs& b = *b_;
        idx_query(R0(c, b.IQ, kIqN), kIqN, R0(c, b.KW, kIkwN) + 128, kIkwN, c.n, R0(c, b.Q8, kIqN),
                  R0(c, b.WQ, kIdxHeads), c.s);
      };
      idx_side(o);
      v.push_back(o);
    }
    // P2971 dsa_thr (prefill lanes): the ranks agree on the threshold of the global top 2048 (two small exchanges in
    // the CAND2 rows: the fence records, then the windows) instead of gathering both lists; each rank's IDX row then
    // holds its own tokens of that set (dsa.h). Off, or decode / verify / unlaned steps: the lists' gather + idx_merge.
    auto thr = [](const PCtx& c) { return c.lane >= 0 && patch::on(patch::dsa_thr); };
    auto thr_x = [this](const PCtx& c) { return reinterpret_cast<uint8_t*>(b_->CAND2 + size_t(2) * c.r0 * kDsaLd); };
    auto sel_pieces = [this, thr, thr_x](const PCtx& c, AgPiece* pc) {  // (dsa.sel's gather; P4881 dsa.selx)
      Bufs& b = *b_;
      if (thr(c)) {
        uint8_t* x = thr_x(c);
        pc[0] = AgPiece{x + kThrFx, x + kThrFx2, kThrRow, kThrRow, 0, kThrRec, kThrRec};
        return 1;
      }
      const long row = long(kDsaLd) * sizeof(DsaCand);
      pc[0] = AgPiece{b.CAND + size_t(c.r0) * kDsaLd, b.CAND2 + size_t(2) * c.r0 * kDsaLd, row, row, 0,
                      (long long)c.n * row, int(row)};
      return 1;
    };
    {
      // this rank's top-2048 of its own tokens → the lists of both ranks [2][rows][2048] (rank order) | P2971: this
      // rank's sorted list and fence record → both records
      POp o = op("dsa.sel", {b.bQ8, b.bWQ, b.bKEYS, b.bKST}, {b.bCAND, b.bCAND2}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        if (idense(c)) return;  // (P4881)
        Bufs& b = *b_;
        const SV q = sv(c);
        if (fk(c)) {  // P1448: this rank's attended rows, every key — the row's global top 2048 (the same rule)
          int ra, rn;
          fk_rows(c, ra, rn);
          if (rn > 0)
            idx_select(b.Q8 + size_t(ra) * kIqN, b.WQ + size_t(ra) * kIdxHeads, d_fkseq_ + c.lane, 1, rn, q.maxpos, true,
                       fk_keys(BW(c.layer).di), b.CAND + size_t(ra) * kDsaLd, idx_ws_, idx_ws_bytes_, c.s);
          return;
        }
        if (psel(c)) {  // P814: the scores only (the same iscore on the same operands) — dsa.psel selects and merges
          idx_score(R0(c, b.Q8, kIqN), R0(c, b.WQ, kIdxHeads), q.dseq, q.B, 0, c.n, q.maxpos, keys_.at(BW(c.layer).di),
                    static_cast<float*>(idx_ws_), idx_score_ld(q.maxpos, c.rank, 2), c.s);
          return;
        }
        idx_select(R0(c, b.Q8, kIqN), R0(c, b.WQ, kIdxHeads), q.dseq, q.B, c.n, q.maxpos, prefill_, keys_.at(BW(c.layer).di),
                   R0(c, b.CAND, kDsaLd), idx_ws_, idx_ws_bytes_, c.s);
        if (thr(c)) idx_thr_fence(R0(c, b.CAND, kDsaLd), c.n, thr_x(c), kThrRow, c.s);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bCAND, b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.pieces = sel_pieces;
      o.coll.off = patch::dsa_idx_dense;  // (P4881: dsa.selx's in its place)
      p380_first(o);
      v.push_back(o);
    }
    // P814 pers_sel: this rank's top 2048 from the scores → the lists' exchange → the rank merge (IDX, CNT) in one
    // launch (kernels/persist dsa_psel); dsa.selx and dsa.merge skip that layer. Declined (nothing issued): dsa.sel's
    // own selection here (it scored only), then dsa.selx / dsa.merge as without the patch
    v.push_back(persist::op(
        "dsa.psel", patch::pers_sel, comm_.get(), &ps_sel_,
        [this, psel](const PCtx& c, persist::Call& k) {
          if (!psel(c)) return false;
          k.buf = reinterpret_cast<bf16*>(b_->CAND), k.M = c.n, k.wl = kPselWire;
          return true;
        },
        [this, sv](const PCtx& c, const ArRowsDesc& d, cudaStream_t x) {
          Bufs& b = *b_;
          const SV q = sv(c);
          dsa_psel(d, static_cast<const float*>(idx_ws_), idx_score_ld(q.maxpos, c.rank, 2), q.dseq, q.B, c.rank, b.IDX,
                   b.CNT, x);
        },
        [this, sv](const PCtx& c) {
          Bufs& b = *b_;
          const SV q = sv(c);
          idx_select(b.Q8, b.WQ, q.dseq, q.B, c.n, q.maxpos, false, keys_.at(W_.blocks[c.layer].di), b.CAND, idx_ws_,
                     idx_ws_bytes_, c.s);
        }));
    {
      // P4881 on: dsa.sel's gather in every plan as a custom one — the same pieces and call; nothing in a dense step
      POp o = op("dsa.selx", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND, b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.need = patch::dsa_idx_dense;
      o.coll.custom = [this, idense, sel_pieces, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (idense(c) || ps_sel_.ran(c.layer)) return -1;  // (P814: dsa.psel exchanged and merged)
        if (fk(c)) return -1;  // (P1448: nothing to exchange)
        AgPiece pc[kAgMaxPieces];
        const int np = sel_pieces(c, pc);
        return cm.gather_rows(pc, np, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // P2971: both records → this rank's window → both windows (else nothing; decode plans never issue it)
      POp o = op("dsa.win", {b.bCAND, b.bCAND2}, {b.bCAND2}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (thr(c) && !fk(c)) idx_thr_window(R0(c, b_->CAND, kDsaLd), thr_x(c), kThrRow, c.n, c.rank, c.s);
      };
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.on = [] { return false; };
      o.coll.custom = [thr, thr_x, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (!thr(c) || fk(c)) return -1;
        uint8_t* x = thr_x(c);
        const AgPiece pc{x + kThrWx, x + kThrWx2, kThrRow, kThrRow, 0, kThrWin, kThrWin};
        return cm.gather_rows(&pc, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.merge", {b.bCAND, b.bCAND2}, {b.bIDX}, Rows::kHeads);  // (P2971: this rank's tokens)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const SV q = sv(c);
        if (ps_sel_.take(c.layer)) {  // (P814: dsa.psel wrote IDX / CNT)
          if (tapping(c)) {
            tap("idx.topk", c.layer, b.IDX, kDsaLd * 4, {kDsaLd}, 2, c.s);
            tap("idx.nsel", c.layer, b.CNT, 4, {}, 2, c.s);
          }
          return;
        }
        if (fk(c)) {  // P1448: the attended rows' lists from their global top 2048 (one list a row: tokens ascending)
          int ra, rn;
          fk_rows(c, ra, rn);
          if (rn > 0)  // (idx_merge(cand, 1, …)'s bytes by k_fk_list: dsa.cu)
            dsa_fk_list(b.CAND + size_t(ra) * kDsaLd, d_fkseq_ + c.lane, rn, b.IDX + size_t(ra) * kDsaLd, b.CNT + ra, c.s);
          return;
        }
        if (thr(c)) {  // (P4820: the share's record too — dsa.lx exchanges it)
          idx_thr_pick(R0(c, b.CAND, kDsaLd), thr_x(c), kThrRow, q.dseq, q.B, c.n, c.rank, 2, R0(c, b.IDX, kDsaLd),
                       b.CNT + c.r0, c.s, rs_n(c) > 0);
          return;
        }
        idx_merge(b.CAND2 + size_t(2) * c.r0 * kDsaLd, 2, q.dseq, q.B, c.n, R0(c, b.IDX, kDsaLd), b.CNT + c.r0, c.s);
        if (tapping(c)) {
          tap("idx.topk", c.layer, b.IDX, kDsaLd * 4, {kDsaLd}, 2, c.s);
          tap("idx.nsel", c.layer, b.CNT, 4, {}, 2, c.s);
        }
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      // P4820 (prompt rows in the split, P2971's share in a lane): this rank's record of each row ↔ the peer's — an
      // exchange (P261: a rank gets the peer's records of its own part's rows), else every row's; nothing otherwise
      POp o = op("dsa.lx", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bCAND2}, o.coll.writes = {b.bCAND2};
      o.coll.need = patch::dsa_rsplit;
      o.coll.on = [] { return false; };
      o.coll.custom = [this, thr, thr_x, rs_n, fk](const PCtx& c, PComm& cm, bool async) -> int {
        if (!rs_n(c) || !thr(c) || fk(c)) return -1;
        uint8_t* x = thr_x(c);
        const AgPiece pc{x + kRsSrc, x + kRsDst, kThrRow, kThrRow, 0, kRsRec, kRsRec};
        return rwp_step_ ? cm.exchange_rows(&pc, 1, c.n, c.s, async) : cm.gather_rows(&pc, 1, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // all 32 heads over the selected tokens this rank owns → fp32 partial + lse; both ranks' gathered (rank order).
      // P4820: the split's rows — this rank's rows of them (rs_rows) over every listed token → o directly (P2971's
      // shares merged first); the call's other rows (positions ≥ the reach: kRsMaxPos, P4872 kRsMaxPosHi) as before
      POp o = op("dsa.attn", {b.bQKV, b.bIDX, b.bKV, b.bCAND2, b.bHSP}, {b.bPART, b.bO, b.bIDX}, Rows::kHeads);
      o.causal = true;
      // P4836: row-owned in P4837's lanes plans (its rows are rs_rows' part: the call widened back to the lane below)
      o.sp = true, o.sp_own = patch::dsa_qp_step, o.sp_causal = patch::dsa_qp_step;
      o.run = [=](const PCtx& c0) {
        const PCtx c = lane_ctx(c0);
        Bufs& b = *b_;
        const int ns = rs_n(c);
        const DsaKv& kv = kv_.at(BW(c.layer).di);
        if (ns > 0) {
          int r0, n;
          rs_rows(c, ns, r0, n);
          const SV q = sv(c);
          if (thr(c) && !fk(c))  // (P1448: dsa.merge wrote the rows' lists)
            dsa_rs_merge(R0(c, b.IDX, kDsaLd), b.CNT + c.r0, thr_x(c), kThrRow, q.dseq, q.B, r0 - c.r0, n, c.rank, c.s);
          dsa_attn_rs(b.QKV + size_t(r0) * kQkvN, kQkvN, b.IDX + size_t(r0) * kDsaLd, b.CNT + r0, d_rslot_ + r0, n, kv,
                      rs_stage(BW(c.layer).di), b.O + size_t(r0) * kDsaQ, kDsaQ, c.s, q.maxpos);
        }
        if (ns == c.n) return;
        const size_t r = size_t(c.r0) + ns;
        DsaOut out;
        out.part = b.PART + r * kPart, out.part_bf16 = false, out.ldp = kPart;
        out.lse = b.LSE + r * kDsaHeads, out.ldl = kDsaHeads;
        dsa_attn(b.QKV + r * kQkvN, kQkvN, b.IDX + r * kDsaLd, b.CNT + r, d_rslot_ + r, c.n - ns, kv, out, dsa_ws_,
                 prefill_, c.s, sv(c).maxpos);
      };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.bPART}, o.coll.writes = {b.bPART2};
      o.coll.xchg = patch::dsa_pf_xchg;  // (P2992: dsa.omerge, an SP op, reads PART2 alone — a row exchange)
      o.coll.off = patch::dsa_rsplit;    // (P4820: dsa.attn.x's in its place)
      o.coll.pieces = [part_pieces](const PCtx& c, AgPiece* pc) { return part_pieces(c, 0, pc); };
      p380_first(o);
      v.push_back(o);
    }
    // P815 pers_pom: this rank's partials → the exchange → the rank merge into O in one launch (kernels/persist
    // dsa_pom); dsa.attn.x and dsa.omerge skip that layer (declined: they run as without the patch)
    v.push_back(persist::op(
        "dsa.pom", patch::pers_pom, comm_.get(), &ps_om_,
        [this, pom](const PCtx& c, persist::Call& k) {
          if (!pom(c)) return false;
          k.buf = reinterpret_cast<bf16*>(b_->PART), k.M = c.n, k.wl = kPomWire;
          return true;
        },
        [this](const PCtx& c, const ArRowsDesc& d, cudaStream_t x) {
          Bufs& b = *b_;
          dsa_pom(d, b.PART, kPart, b.LSE, kDsaHeads, c.rank, b.O, kDsaQ, x);
        },
        nullptr));
    {
      // P4820 on: dsa.attn's gather in every plan (decode too) as a custom one — the same pieces and call (P2992's
      // exchange in an SP lane plan, as core/program picks it for dsa.attn: lanes + SP + P2992), over the call's rows
      // outside the split (none: nothing)
      POp o = op("dsa.attn.x", {}, {}, Rows::kHeads);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bPART}, o.coll.writes = {b.bPART2};
      o.coll.need = patch::dsa_rsplit;
      o.prompt_none_on = patch::dsa_qp_step;  // (P4836: every row in the split — nothing to gather)
      o.coll.custom = [this, rs_n, part_pieces](const PCtx& c, PComm& cm, bool async) -> int {
        const int ns = rs_n(c);
        if (ns >= c.n || ps_om_.ran(c.layer)) return -1;  // (P815: dsa.pom exchanged and merged)
        AgPiece pc[2];
        part_pieces(c, ns, pc);
        if (c.lane >= 0 && rwp_step_ && patch::on(patch::dsa_pf_xchg)) return cm.exchange_rows(pc, 2, c.n - ns, c.s, async);
        return cm.gather_rows(pc, 2, c.n - ns, c.s, async);
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.omerge", {b.bPART2}, {b.bO}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const int ns = rs_n(c);  // (P4820: the split's rows have o already)
        if (!ps_om_.take(c.layer) && ns < c.n) {  // (P815: dsa.pom wrote O)
          const size_t r = size_t(c.r0) + ns;
          const float* p0 = b.PART2 + r * 2 * kPart;
          const float* l0 = b.LSE2 + r * 2 * kDsaHeads;
          dsa_merge(p0, l0, p0 + kPart, l0 + kDsaHeads, 2 * kPart, 2 * kDsaHeads, false, c.n - ns, 0, kDsaHeads,
                    b.O + r * kDsaQ, kDsaQ, c.s);
        }
        if (tapping(c)) tap("dsa.o", c.layer, b.O, kDsaQ * 2, {kDsaQ}, 0, c.s);
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      POp o = op("dsa.wo", {b.bO}, {b.bU}, Rows::kRep);  // (every head on every rank: no all-reduce)
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const DsaW& d = BW(c.layer).d;
        const bf16* x = R0(c, b.O, kDsaQ);
        bf16* y = R0(c, b.U, H);
        // P4866 dsa_wo_tp2: the official TP2's rounding — each K half (heads 0–15 | 16–31) its own bf16 partial, then
        // their fp32 sum to bf16 (common FitqLin::kcut, every call form below)
        auto tp2 = [](const QLin& w) {
          QLin q = w;
          if (q.fitq() && patch::on(patch::dsa_wo_tp2)) q.f.kcut = kDsaQh;
          return q;
        };
        if (!d.split) {
          x3(tp2(d.wo), c, x, kDsaQ, y, H);
          r1(d.wo_r1, c, x, kDsaQ, y, H);
        } else if (wsp(c)) {  // P4860: this rank's output half (its collective gathers the peer's)
          x3(tp2(d.oh[c.rank]), c, x, kDsaQ, y + c.rank * kHh, H);
          R1 h = d.wo_r1;  // (ablit: the correction's columns of this half — per column the whole call's)
          if (h.on()) h.q += c.rank * kHh, h.n = kHh;
          r1(h, c, x, kDsaQ, y + c.rank * kHh, H);
        } else {  // (the split layout, every column: the two halves — the whole call's bits)
          const QLin o0 = tp2(d.oh[0]), o1 = tp2(d.oh[1]);
          const QCall cs[2] = {{&o0, x, kDsaQ, y, H}, {&o1, x, kDsaQ, y + kHh, H}};
          if (!qlinear_n(cs, 2, ek(), c.n, c.s, ews(c.sid)))
            for (const QCall& q : cs) x3(*q.w, c, x, kDsaQ, q.y, H);
          r1(d.wo_r1, c, x, kDsaQ, y, H);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const DsaW& d = W_.blocks[L].d;
        if (!d.split) xw(d.wo, v);
        else if (patch::on(patch::dsa_wsplit)) xw(d.oh[c_.rank], v);
        else xw(d.oh[0], v), xw(d.oh[1], v);
      };
      // P4860 (decode / verify): the peer's output half into U — a row all-gather in place, 5.5 KiB a row a rank.
      // P4870 steps: also the experts' latent partial (RP: this rank's slot of [2][1536] a row, 3 KiB) — the latent
      // norm adds the two slots
      // (P4949: the side experts' latent partial in RP's slot — LAT, joined before it)
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.bU, b.bLAT}, o.coll.writes = {b.bU};
      o.coll.need = patch::dsa_wsplit;
      // (lanes plans: none — PColl::dec_only. Issued there, it kept dsa.wo out of P261's SP — every row on both ranks,
      // O gathered before it, 16 KiB a row — and the GDP-only blocks' gdp.wo all-reduce from being a reduce-scatter (dsa.wo
      // named U as read) — results/runs/2026-12-30-m5f-pfarc/B)
      o.coll.dec_only = true;
      o.coll.window = 2;  // (M5F_L2PF window 2: a window that spans the routed experts — model.cc)
      o.coll.custom = [this, wsp](const PCtx& c, PComm& cm, bool async) -> int {
        if (!wsp(c)) return -1;
        bf16* y = b_->U + size_t(c.r0) * H;
        AgPiece pc[2] = {AgPiece{y + c.rank * kHh, y, long(H) * 2, long(H) * 2, 0, long(kHh) * 2, kHh * 2}};
        int np = 1;
        if (lat_mix_) {
          bf16* l = b_->RP + size_t(c.r0) * 2 * kMoeLatent;
          const long ld = long(2 * kMoeLatent) * 2;
          pc[np++] = AgPiece{l + c.rank * kMoeLatent, l, ld, ld, 0, long(kMoeLatent) * 2, kMoeLatent * 2};
        }
        return cm.gather_rows(pc, np, c.n, c.s, async);
      };
      v.push_back(o);
    }
  };

  // ---- FFN: w1 (EXL3, the FFN read; then the clamped ReLU² on its bf16 rows — kernels/glue relu2c, the fork's
  // mlp.py form) → w2 (EXL3, input half) → all-reduce (dense: 11264 a rank, shared: 3584)
  // P1441 fitq_a8p (with P1440): the shared expert's w1 → relu2c → w2 as two calls through w2's A8 operand in H1's
  // bytes (common fitq_linear_a8o / a8i: the same bits) — decode-kind steps, the FITQ pack, no ablit correction on w2
  // (it reads H1's bf16 values) and no zero-statistics profiling (the same)
  auto a8p = [this](const PCtx& c) {
    const MoeW& m = W_.blocks[c.layer].m;
    return patch::on(patch::fitq_a8p) && !prefill_ && !zst_on_ && m.sh1.fitq() && m.sh2.fitq() && !m.sh2_r1.on() &&
           fitq_a8p_takes(m.sh1.f, m.sh2.f, ek(), c.n);
  };
  auto mlp_ops = [&](std::vector<POp>& v, bool shared) {
    const int hid = shared ? kShR : kFfnHidR;
    {
      // P4828 pf_ffn_a8 (prompt steps): w1 on ffn.a8's operand QA8 (common P1445's single-linear entry; with P1413 the
      // relu2c call's op) — the same operand bytes as the call's own quant_k: same bits. Before w1 in the table: in
      // decode-path plans a call that does nothing, without buffers (POp::dec_none: w1's side fork and the
      // prefetch as before; no weights named). Off (or decode / verify): it does nothing and a lanes plan leaves its buffers out
      POp o = op(shared ? "sh.w1q" : "dense.w1q", {b.bQA8}, {b.bH1}, Rows::kCols);
      o.prompt_none_off = patch::pf_ffn_a8, o.dec_none = true;
      o.run = [=](const PCtx& c) {
        if (!prefill_ || !patch::on(patch::pf_ffn_a8)) return;
        Bufs& b = *b_;
        const QLin& L = shared ? BW(c.layer).m.sh1 : BW(c.layer).f.w1;
        bf16* h = R0(c, b.H1, hid);
        const FitqOp8 op8{R0(c, b.QA8, kQa8Row), kQa8Row};
        if (patch::on(patch::fitq_relu2c) &&
            fitq_linear_relu2c(L.f, ek(), R0(c, b.FN, H), c.n, H, h, kRelu2C, c.s, ews(c.sid), hid, &op8))
          return;
        // (P1413 off, or not taken — e.g. lanes under the decode cache's rows: the base's w1 call then the relu2c pass)
        const FitqCall fc{&L.f, R0(c, b.FN, H), H, h, hid};
        if (fitq_linear_n(&fc, 1, ek(), c.n, c.s, ews(c.sid), &op8)) {
          relu2c(h, hid, h, hid, c.n, hid, c.s);
          return;
        }
        // (not taken — a call of ≤ 64 rows: a step without lanes, or a lane of a step model.cc runs without SP for
        // it; FN holds every row) w1 on FN as the base calls it
        if (c.lane >= 0 && rwp_step_) qlog::fail("model", "P4828: w1 on the given operand not taken in an SP lane (%d rows)", c.n);
        if (!(patch::on(patch::fitq_relu2c) &&
              qlinear_relu2c(L, ek(), R0(c, b.FN, H), c.n, H, h, kRelu2C, c.s, ews(c.sid), hid))) {
          x3(L, c, R0(c, b.FN, H), H, h, hid);
          relu2c(h, hid, h, hid, c.n, hid, c.s);
        }
      };
      v.push_back(o);
    }
    {
      POp o = op(shared ? "sh.w1" : "dense.w1", {b.bFN}, {b.bH1}, Rows::kCols);
      o.prompt_none_on = patch::pf_ffn_a8;  // (P4828: sh.w1q / dense.w1q in its place in prompt steps)
      o.run = [=](const PCtx& c) {
        if (prefill_ && patch::on(patch::pf_ffn_a8)) return;
        Bufs& b = *b_;
        const QLin& L = shared ? BW(c.layer).m.sh1 : BW(c.layer).f.w1;
        bf16* h = R0(c, b.H1, hid);
        if (shared && a8p(c)) {  // P1441: w2's A8 operand rows into H1's bytes (no bf16 h, no relu2c launch)
          const MoeW& m = BW(c.layer).m;
          fitq_linear_a8o(m.sh1.f, m.sh2.f, ek(), R0(c, b.FN, H), c.n, H, kRelu2C, h, hid * 2, c.s, ews(c.sid));
          return;
        }
        // P1413 fitq_relu2c (prompt chunks, FITQ A8 + P1410): the clamped ReLU² in the GEMM's bf16 store — same bits
        if (!(prefill_ && patch::on(patch::fitq_relu2c) &&
              qlinear_relu2c(L, ek(), R0(c, b.FN, H), c.n, H, h, kRelu2C, c.s, ews(c.sid), hid))) {
          x3(L, c, R0(c, b.FN, H), H, h, hid);
          relu2c(h, hid, h, hid, c.n, hid, c.s);
        }
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        xw(shared ? W_.blocks[L].m.sh1 : W_.blocks[L].f.w1, v);
      };
      if (shared) {  // P4683 shared_side: beside the routed experts on side stream 3 (P4999: up to kSideSplit rows)
        o.side = true, o.stream = 3, o.side_rows = kDecMaxRows, o.gate = patch::shared_side;
        o.side_at = [](int M) { return !patch::on(patch::side_split) || M <= kSideSplit; };
      }
      v.push_back(o);
    }
    {
      // (the MoE's shared output: SF — with P4670 its all-reduce carries the experts' latent partial too)
      const int out = shared ? b.bSF : b.bF;
      POp o = op(shared ? "sh.w2" : "dense.w2", {b.bH1}, {out}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const QLin& L = shared ? BW(c.layer).m.sh2 : BW(c.layer).f.w2;
        const int ld = shared ? sf_ld() : H;
        if (zst_on_ && zst_ && !prefill_ && sync_mode())  // (test-only profiling: model.h M5F_PROF_ZSTAT)
          zstat_rows(R0(c, b.H1, hid), hid, c.n, hid, zst_ + (shared ? 0 : 6), c.s);
        if (shared && a8p(c))  // P1441: from the operand rows sh.w1 wrote
          fitq_linear_a8i(L.f, BW(c.layer).m.sh1.f, ek(), R0(c, b.H1, hid), hid * 2, c.n, R0(c, b.SF, ld), ld, c.s,
                          ews(c.sid));
        else
          x3(L, c, R0(c, b.H1, hid), hid, R0(c, shared ? b.SF : b.F, ld), ld);  // (a partial: the input half)
        if (shared) r1(BW(c.layer).m.sh2_r1, c, R0(c, b.H1, hid), hid, R0(c, b.SF, ld), ld);  // (ablit: its share)
      };
      o.weights = [this, shared](int L, std::vector<L2Range>& v) {
        xw(shared ? W_.blocks[L].m.sh2 : W_.blocks[L].f.w2, v);
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = out;
      o.coll.on = no_plain;
      v.push_back(o);
    }
    // P4871: the all-reduce of F / SF with wr.ffn's step — an MoE block's only in P4870's steps (shared ‖ up: the
    // latent norm and up ran before it; otherwise they run after this all-reduce and wr.ffn takes the step)
    v.push_back(ar_wres(
        "ar.ffn", [this, shared, sf_ld, R0](const PCtx& c) {
          return shared ? R0(c, b_->SF, sf_ld()) : R0(c, b_->F, H); },
        [shared, sf_ld](const PCtx&) { return shared ? sf_ld() : H; },
        [this, shared](const PCtx&) { return !shared || lat_mix_; },
        [this, shared, ffn_args](const PCtx& c, WresWrite& w, WresRead* r) {
          return ffn_args(c, shared, c.layer == kBlocks - 1, w, r); },
        &wf_ffn_));
    v.back().coll.reads = {b.bSFT};  // (P4937: the side experts' latent partial in SF's tail — joined before it)
  };
  // ---- MoE (kernels/moe): the routing path on the shortcut c — the block's first ops: it reads S before the mixer
  // (the previous boundary's second read), so in the table it goes ahead of the mixer (the fork's order: the routed
  // path beside the mixer); then, after the mixer's write, the experts (a partial), the shared expert on the FFN read,
  // and the latent norm + up after the experts' all-reduce (base: its own, RP; P4670: the shared one's, SF)
  // P4681 moe_route_side: the three on side stream 1 in decode / verify plans (pm.sides), beside the mixer
  // (P4999 side_split: there only above kSideSplit rows, without P4681)
  auto route_side = [this](POp& o) {
    o.side = true, o.stream = 1, o.side_rows = kDecMaxRows, o.side_at = [this](int M) { return route_side_at(M); };
  };
  // P4862 moe_rsplit: this call's router / latent down by halves (decode / verify, the split layout, TP2)
  auto rsp = [this](const PCtx& c) {
    // (≤ 8 rows: at 16 rows its gather cost what the halves saved — C–D 12-29 f2, staged trunk +0.39 ms; same bits either way)
    return patch::on(patch::moe_rsplit) && !route_side_at(c.n) && !prefill_ && c.lane < 0 && c.n <= 8 &&
           W_.blocks[c.layer].m.rsplit && pc_ && pc_->world() == 2;
  };
  // P4880 moe_rdpar: with P4862's halves, the router half beside the latent down half (one op: moe.down)
  auto rdp = [rsp](const PCtx& c) { return rsp(c) && patch::on(patch::moe_rdpar); };
  // P4901 moe_router_pair: the split layout's every-expert call of a decode / verify step (above P4862's rows) as one
  // pair launch into RLT's halves, read there by the route (no copies into RL; taps: the old calls)
  auto rpair = [this, rsp](const PCtx& c) {
    return patch::on(patch::moe_router_pair) && !prefill_ && c.lane < 0 && W_.blocks[c.layer].m.rsplit && !rsp(c) &&
           !tapping(c);
  };
  // P4934 moe_route_plan: the dec kind's plan made by the route (moe.experts then skips it) — decode / verify plans (no
  // lanes, no SP's RWP rows), one call over the step's rows, ≤ 8 rows (its one CTA routes 16 rows a pass: unit graph µs
  // −1.9 at 1 / 4 rows, ±0 at 16, +3.2 at 28 — r3/fuse u1)
  auto rplan = [this](const PCtx& c) {
    return patch::on(patch::moe_route_plan) && !prefill_ && c.lane < 0 && !rwp_step_ && c.r0 == 0 && c.n <= 8;
  };
  // P4932 moe_rx_async (Engine::rx_late_: a decode-path step with the patch, not P4930's): moe.route runs right before
  // moe.experts instead of ahead of the mixer, so moe.rx's gather — joined before the mixer's collective — has the mixer
  // to hide under (the same kernel on the same RL: nothing between writes RL, RID, RW or reads RID, RW)
  auto rx_late = [this, rsp](const PCtx& c) { return rx_late_ && rsp(c); };
  auto route_run = [=](const PCtx& c) {  // (moe.route's call: at its place, or P4932's moved one)
    Bufs& b = *b_;
    if (tapping(c)) tap("moe.rl", c.layer, b.RL, kMoeExperts * 4, {kMoeExperts}, 1, c.s);  // (the router logits: tie checks)
    // P4901: the logits in RLT's halves (the pair launch); else RL. P4900: the route also makes the experts' plan
    const float* lo = R0(c, b.RL, kMoeExperts);
    const float* hi = nullptr;
    int ldl = kMoeExperts;
    if (rpair(c)) lo = R0(c, b.RLT, kExpH), hi = lo + size_t(c_.max_rows) * kExpH, ldl = kExpH;
    if (rplan(c))
      moe_route_plan(lo, hi, ldl, BW(c.layer).m.bias, c.n, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), msc_, c.s);
    else if (hi)
      moe_route_h(lo, hi, ldl, BW(c.layer).m.bias, c.n, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.s);
    else
      moe_route(lo, ldl, BW(c.layer).m.bias, c.n, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.s);
    if (rwp_step_) {
      gather_rows(b.RID, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp), kRwp, kMoeTopK * 4, c.s);
      gather_rows(b.RW, kMoeTopK * 4, d_iota_ + c.r0, c.n, R0(c, b.RWP, kRwp) + 48, kRwp, kMoeTopK * 4, c.s);
    }
    if (tapping(c)) {
      tap("moe.ids", c.layer, b.RID, kMoeTopK * 4, {kMoeTopK}, 2, c.s);
      tap("moe.w", c.layer, b.RW, kMoeTopK * 4, {kMoeTopK}, 1, c.s);
    }
  };
  auto moe_route_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.router", {b.bC}, {b.bRL}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("moe.c", c.layer, b.C, H * 2, {H}, 0, c.s);
        if (rdp(c)) return;  // (P4880: moe.down runs this rank's half beside its own)
        const MoeW& m = BW(c.layer).m;
        const bf16* x = R0(c, b.C, H);
        if (!m.rsplit) {
          lin_forward_f32(m.router, x, R0(c, b.RL, kMoeExperts), c.n, c.s);
        } else if (rsp(c)) {  // P4862: this rank's 256 experts (moe.rx gathers both halves into RL)
          lin_forward_f32(m.rh[c.rank], x, R0(c, b.RLT, kExpH), c.n, c.s);
        } else if (rpair(c)) {  // P4901: both halves in one launch, left in RLT (the route reads them there)
          float* t0 = R0(c, b.RLT, kExpH);
          lin_forward_f32_pair(m.rh[0], m.rh[1], x, t0, t0 + size_t(c_.max_rows) * kExpH, c.n, c.s);
        } else if (prefill_ && m.rall.w && patch::on(patch::pf_router_whole)) {  // P4825: one call, straight into RL
          lin_forward_f32(m.rall, x, R0(c, b.RL, kMoeExperts), c.n, c.s);
        } else {  // (the split layout, every expert: both halves, then into RL's rows — the whole router's values)
          float* t0 = R0(c, b.RLT, kExpH);
          float* t1 = t0 + size_t(c_.max_rows) * kExpH;  // (RLT holds 2 · max_rows rows: model.cc)
          lin_forward_f32(m.rh[0], x, t0, c.n, c.s);
          lin_forward_f32(m.rh[1], x, t1, c.n, c.s);
          float* y = R0(c, b.RL, kMoeExperts);
          CUDA_CHECK(cudaMemcpy2DAsync(y, kMoeExperts * 4, t0, kExpH * 4, kExpH * 4, c.n, cudaMemcpyDeviceToDevice, c.s));
          CUDA_CHECK(cudaMemcpy2DAsync(y + kExpH, kMoeExperts * 4, t1, kExpH * 4, kExpH * 4, c.n, cudaMemcpyDeviceToDevice,
                                       c.s));
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const MoeW& m = W_.blocks[L].m;
        if (!m.rsplit) lw(m.router, v);
        else if (patch::on(patch::moe_rsplit)) lw(m.rh[c_.rank], v);
        else lw(m.rh[0], v), lw(m.rh[1], v);
      };
      route_side(o);
      v.push_back(o);
    }
    {
      POp o = op("moe.down", {b.bC}, {b.bZ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        const MoeW& m = BW(c.layer).m;
        const bf16* x = R0(c, b.C, H);
        bf16* y = R0(c, b.Z, kMoeLatent);
        if (!m.rsplit) {
          x3(m.down, c, x, H, y, kMoeLatent);
        } else if (rdp(c)) {  // P4880: the router half on the fork stream beside it, joined here
          CUDA_CHECK(cudaEventRecord(rd_ev_[0], c.s));
          CUDA_CHECK(cudaStreamWaitEvent(rd_s_, rd_ev_[0], 0));
          lin_forward_f32(m.rh[c.rank], x, R0(c, b.RLT, kExpH), c.n, rd_s_);
          CUDA_CHECK(cudaEventRecord(rd_ev_[1], rd_s_));
          x3(m.dh[c.rank], c, x, H, y + c.rank * kLatH, kMoeLatent);
          CUDA_CHECK(cudaStreamWaitEvent(c.s, rd_ev_[1], 0));
        } else if (rsp(c)) {  // P4862: this rank's 768 latent columns
          x3(m.dh[c.rank], c, x, H, y + c.rank * kLatH, kMoeLatent);
        } else {
          const QCall cs[2] = {{&m.dh[0], x, H, y, kMoeLatent}, {&m.dh[1], x, H, y + kLatH, kMoeLatent}};
          if (!qlinear_n(cs, 2, ek(), c.n, c.s, ews(c.sid)))
            for (const QCall& q : cs) x3(*q.w, c, x, H, q.y, kMoeLatent);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const MoeW& m = W_.blocks[L].m;
        if (!m.rsplit) xw(m.down, v);
        else if (patch::on(patch::moe_rsplit)) xw(m.dh[c_.rank], v);
        else xw(m.dh[0], v), xw(m.dh[1], v);
      };
      route_side(o);
      v.push_back(o);
    }
    {
      // P4862 moe_rsplit (decode / verify): both ranks' router halves (RLT → RL) and latent halves (Z, in place) — one
      // row all-gather of two pieces (1 KiB + 1.5 KiB a row a rank); nothing in prompt steps or with the patch off
      POp o = op("moe.rx", {}, {}, Rows::kHeads);
      // (no buffers declared: the prompt plans' SP analysis never sees it; decode plans run router, down, it and the route in
      // order on the main stream — rsp() needs P4681 off, so none of them moves to a side stream)
      // P4932 moe_rx_async (decode-path plans): with a ticket — naming no buffers, the async pass joins it before the next
      // collective (the mixer's: ar.mix / gdp.wo's, dsa.qx); its readers come after: the moved moe.route (RL, after
      // wr.attn) and moe.experts (Z); the mixer and the side ops between read / write none of RL, RLT, Z. Not with P4930
      // (its experts read Z and the route's ids right after it). Window 1 (M5F_L2PF)
      o.coll.async = [this] { return patch::on(patch::moe_rx_async) && !lat_mix_on(); };
      o.coll.window = 1;
      o.coll.kind = PColl::kCustom;
      o.coll.need = patch::moe_rsplit;
      o.coll.dec_only = true;  // (lanes plans: none — issued there it ended a segment a lane for a call that does nothing)
      o.coll.custom = [this, rsp](const PCtx& c, PComm& cm, bool async) -> int {
        if (!rsp(c)) return -1;
        Bufs& b = *b_;
        bf16* z = b.Z + size_t(c.r0) * kMoeLatent;
        const AgPiece pc[2] = {
            AgPiece{b.RLT + size_t(c.r0) * kExpH, b.RL + size_t(c.r0) * kMoeExperts, long(kExpH) * 4,
                    long(kMoeExperts) * 4, 0, long(kExpH) * 4, kExpH * 4},
            AgPiece{z + c.rank * kLatH, z, long(kMoeLatent) * 2, long(kMoeLatent) * 2, 0, long(kLatH) * 2, kLatH * 2}};
        return cm.gather_rows(pc, 2, c.n, c.s, async);
      };
      v.push_back(o);
    }
    {
      // (SP steps: its rows also into RWP — the program's view of ids / w, 16-byte rows for SP's gather; P4932's steps:
      // the second moe.route before moe.experts runs it instead)
      POp o = op("moe.route", {b.bRL}, {b.bRID, b.bRW, b.bRWP}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (!rx_late(c)) route_run(c);
      };
      route_side(o);
      p380_first(o);
      v.push_back(o);
    }
    // P4937 moe_mix_side (Engine::mx_ steps: decode / verify, P4670 + P4931 on, not with P4681 / P4930): the routed
    // experts on side stream 1, forked after the base moe.route (they name RWP: its writer — prompt lanes' SP gather of
    // RWP is the one the base experts take, at the same place), beside the mixer; their latent partial into SF's tail
    // (P4670's place), joined before ar.ffn (it names SFT); the base moe.experts skips those steps. The same kernels on
    // the same operands (nothing on main or the other side streams between fork and join writes Z, RID, RW, the experts'
    // scratch or SF's tail, nor reads the last two): same bits. Every other plan has it as a call that does nothing
    {
      POp o = op("moe.xexperts", {b.bRWP}, {b.bSFT}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!mx_) return;
        Bufs& b = *b_;
        moe_experts(BW(c.layer).m.ex, msc_, R0(c, b.Z, kMoeLatent), kMoeLatent, R0(c, b.RID, kMoeTopK),
                    R0(c, b.RW, kMoeTopK), c.n, true, R0(c, b.SF, kSfJoin) + H, kSfJoin, c.s, rplan(c));
        if (ecount_) moe_count_used(BW(c.layer).m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
      };
      o.side = true, o.stream = 1, o.side_rows = kDecMaxRows, o.gate = patch::moe_mix_side;
      o.prompt_none = true;  // (nothing in prompt steps — mx_: decode / verify; see moe.experts below)
      v.push_back(o);
    }
  };
  // ---- P4870 moe_lat_mix (Engine::lat_mix_ steps: decode / verify, TP2): the moved calls. They declare no buffers — they
  // run only in such steps, on the main stream in the table's order (no side op touches Z / ids / U / RP / RN / SF:
  // P4682's indexer ops, P4683's sh.w1), and in every other plan (lanes, SP, prompt steps) they are calls that do
  // nothing (the SP / reduce-scatter analysis sees no new reads or writes); the base ops below skip in such steps
  // the experts right after the routing (their inputs): the latent partial into U's tail (GDP: gdp.wo's all-reduce
  // carries it) or this rank's RP slot (DSA: dsa.wo's gather)
  // P4949 moe_lat_side (P4930's steps): these experts on side stream 1, forked after the base moe.route (they name RWP:
  // its writer — prompt lanes' SP gather of RWP is the one the base experts take, at the same place), beside the
  // mixer, joined before the mixer's collective that carries their partial (ar.mix / dsa.wo name LAT)
  auto lat_experts = [&](std::vector<POp>& v) {
    POp o = op("moe.experts", {b.bRWP}, {b.bLAT}, Rows::kHeads);
    o.side = true, o.stream = 1, o.side_rows = kDecMaxRows, o.gate = patch::moe_lat_side;
    // (core/program POp::prompt_none: nothing in prompt steps — lat_mix_ is decode / verify only — so a lanes plan
    // leaves its RWP read out: otherwise that read made the routing's SP gather of RWP run right after moe.route,
    // before the mixer, joined at once (the base experts' place before P4949) — C–D 12-30 m5f-sd served call_trace:
    // an 8K prompt chunk 2,668 ms (813d1582) → 2,788 (1.0.19), 4K 1,550 → 1,603)
    o.prompt_none = true;
    o.run = [=](const PCtx& c) {
      if (!lat_mix_) return;
      Bufs& b = *b_;
      const BlockW& B = BW(c.layer);
      bf16* part = B.dsa ? R0(c, b.RP, 2 * kMoeLatent) + c.rank * kMoeLatent : R0(c, b.U, kUJoin) + H;
      moe_experts(B.m.ex, msc_, R0(c, b.Z, kMoeLatent), kMoeLatent, R0(c, b.RID, kMoeTopK), R0(c, b.RW, kMoeTopK), c.n,
                  true, part, B.dsa ? 2 * kMoeLatent : kUJoin, c.s, rplan(c));
      if (ecount_) moe_count_used(B.m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
    };
    v.push_back(o);
  };
  // after the mixer's write: the latent norm of the summed latent (DSA: the two gathered slots added first) — its
  // kernel also writes −0.0 into the peer's half of SF's up columns — and this rank's half of the up into SF's tail
  auto lat_up = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.norm", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!lat_mix_) return;
        Bufs& b = *b_;
        const BlockW& B = BW(c.layer);
        bf16* lat = B.dsa ? R0(c, b.RP, 2 * kMoeLatent) : R0(c, b.U, kUJoin) + H;
        const int ld = B.dsa ? 2 * kMoeLatent : kUJoin;
        bf16* z = R0(c, b.SF, kSfUp) + H + (1 - c.rank) * kHh;
        moe_latent_norm_x(lat, ld, B.dsa ? lat + kMoeLatent : nullptr, ld, B.m.lnorm, c.n, R0(c, b.RN, kMoeLatent),
                          kMoeLatent, z, kSfUp, kHh, c.s);
        if (tapping(c)) tap("moe.lat", c.layer, lat, kMoeLatent * 2, {kMoeLatent}, 0, c.s, size_t(ld) * 2);
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      POp o = op("moe.up", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (!lat_mix_) return;
        Bufs& b = *b_;
        const MoeW& m = BW(c.layer).m;
        const bf16* x = R0(c, b.RN, kMoeLatent);
        bf16* y = R0(c, b.SF, kSfUp) + H + c.rank * kHh;
        x3(m.uh[c.rank], c, x, kMoeLatent, y, kSfUp);
        R1 h = m.up_r1;  // (ablit: the correction's columns of this half — per column the whole call's)
        if (h.on()) h.q += c.rank * kHh, h.n = kHh;
        r1(h, c, x, kMoeLatent, y, kSfUp);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (lat_mix_on()) xw(W_.blocks[L].m.uh[c_.rank], v);  // (decode plans: the half it reads)
      };
      v.push_back(o);
    }
  };
  auto moe_ops = [&](std::vector<POp>& v) {
    lat_up(v);
    {
      // P4932 (Engine::rx_late_ steps, ≤ 8 rows): moe.route here, after the mixer (moe.rx's gather joined before the
      // mixer's collective). It declares no buffers (as P4870's moved calls): it runs only in decode-path steps, on the
      // main stream in the table's order — RL as moe.rx left it, RID / RW read first by moe.experts right after; in every
      // other step (prompt, lanes, eager, sync) a call that does nothing, the first moe.route runs
      POp o = op("moe.route", {}, {}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (rx_late(c)) route_run(c);
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      // the rank's half of every expert's hidden over all rows of the step (the experts' weights read once a chunk) →
      // a partial latent, all-reduced bf16 (P4670: written into SF's latent columns, its all-reduce off — the shared
      // w2's carries it)
      // (reads ids / w as RWP: an SP step takes every row back from it into RID / RW first; otherwise RID / RW as
      // the route wrote them)
      POp o = op("moe.experts", {b.bZ, b.bRWP}, {b.bRID, b.bRW, b.bRP, b.bSF}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        if (lat_mix_ || mx_) return;  // (P4870: ran before the mixer · P4937: moe.xexperts)
        Bufs& b = *b_;
        if (rwp_step_) {
          gather_rows(b.RWP, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RID, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
          gather_rows(b.RWP + 48, kRwp, d_iota_ + c.r0, c.n, R0(c, b.RW, kMoeTopK), kMoeTopK * 4, kMoeTopK * 4, c.s);
        }
        bf16* part = join() ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        moe_experts(BW(c.layer).m.ex, msc_, R0(c, b.Z, kMoeLatent), kMoeLatent, R0(c, b.RID, kMoeTopK),
                    R0(c, b.RW, kMoeTopK), c.n, !prefill_, part, join() ? kSfJoin : kMoeLatent, c.s, rplan(c));
        if (ecount_) moe_count_used(BW(c.layer).m.ex, msc_, ecnt_ + 2 * c.layer, c.s);  // (tests: expert_count)
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bRP, o.coll.off = patch::moe_join;
      v.push_back(o);
    }
    mlp_ops(v, true);
    {
      POp o = op("moe.norm", {b.bRP, b.bSF}, {b.bRN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (lat_mix_) return;  // (P4870: ran before the FFN's all-reduce)
        Bufs& b = *b_;
        const bool j = join();
        const bf16* lat = j ? R0(c, b.SF, kSfJoin) + H : R0(c, b.RP, kMoeLatent);
        const int ld = j ? kSfJoin : kMoeLatent;
        if (tapping(c)) tap("moe.lat", c.layer, lat, kMoeLatent * 2, {kMoeLatent}, 0, c.s, size_t(ld) * 2);
        moe_latent_norm(lat, ld, BW(c.layer).m.lnorm, c.n, R0(c, b.RN, kMoeLatent), kMoeLatent, c.s);
      };
      p380_first(o);
      v.push_back(o);
    }
    {
      POp o = op("moe.up", {b.bRN}, {b.bRT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (lat_mix_) return;  // (P4870: its half ran before the FFN's all-reduce)
        Bufs& b = *b_;
        const MoeW& m = BW(c.layer).m;
        const bf16* x = R0(c, b.RN, kMoeLatent);
        bf16* y = R0(c, b.RT, H);
        if (!m.usplit) {
          x3(m.up, c, x, kMoeLatent, y, H);
        } else {  // (P4870's layout, every column: the two halves — the whole call's bits)
          const QCall cs[2] = {{&m.uh[0], x, kMoeLatent, y, H}, {&m.uh[1], x, kMoeLatent, y + kHh, H}};
          if (!qlinear_n(cs, 2, ek(), c.n, c.s, ews(c.sid)))
            for (const QCall& q : cs) x3(*q.w, c, x, kMoeLatent, q.y, H);
        }
        r1(m.up_r1, c, x, kMoeLatent, y, H);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const MoeW& m = W_.blocks[L].m;
        if (!m.usplit) xw(m.up, v);
        else if (!lat_mix_on()) xw(m.uh[0], v), xw(m.uh[1], v);  // (P4870's decode plans: the early half)
      };
      v.push_back(o);
    }
  };

  // ---- SP (P261, lanes): the replicated row-wise ops a rank runs for its half of each lane's rows (by name: the DSA ops
  // are dsa_ops' own), each with the patch its SP also needs (0: none). Chosen by the bytes: an op whose output a non-SP
  // op reads costs that output's gather — the boundaries (S stays on the own half; the mixer / FFN all-reduces before
  // them become reduce-scatters), the routing path up to the experts (their z / ids / w gathered: 1.6 KB a row), the
  // latent norm + up (the experts' all-reduce a reduce-scatter), DSA o-merge + wo (nothing gathered: wr.attn reads U);
  // dsa.qkv only with P4671 (q ‖ k ‖ v gathered, 17 KB a row, instead of the read, 11 KB) or P4836 (P4838: its gate);
  // P4836 (P4837): the KV rows' pack and the indexer's projections (KVP 528 B, KW 272 B, q8 ‖ wq 1,056 B gathered)
  static const std::pair<const char*, int> kSpOps[] = {
      {"wr.init", 0},     {"wr.attn", 0},  {"wr.ffn", 0}, {"moe.router", 0}, {"moe.route", 0},
      {"moe.down", 0},    {"moe.norm", 0}, {"moe.up", 0}, {"dsa.omerge", 0}, {"dsa.wo", 0},
      {"dsa.qkv", patch::dsa_qkv_sp}, {"dsa.kvp", patch::dsa_qp_step}, {"dsa.qn", patch::dsa_qp_step},
      {"dsa.iq", patch::dsa_qp_step}, {"dsa.ikw", patch::dsa_qp_step}, {"dsa.query", patch::dsa_qp_step},
      {"gdp.a8", patch::pf_gdp_a8}, {"gdp.db", patch::pf_gdp_a8}, {"ffn.a8", patch::pf_ffn_a8}};
  auto mark_sp = [](std::vector<POp>& v) {
    for (POp& o : v)
      for (const auto& [n, g] : kSpOps)
        if (o.name == n) o.sp = true, o.sp_gate = g;
  };
  auto make = [&](bool dsa, char ffn, bool last) {
    std::vector<POp> v;
    const int ub = !dsa && ffn == 'm' ? b.bUL : b.bU;  // (P4870: a GDP + MoE block's U under its own name)
    if (ffn == 'm') moe_route_ops(v), lat_experts(v);
    if (dsa) dsa_ops(v);
    else gdp_ops(v, ub);
    v.push_back(wr_attn(ffn != 0, ub));
    if (ffn) v.push_back(ffn_a8());
    if (ffn == 'd') mlp_ops(v, false);
    else if (ffn == 'm') moe_ops(v);
    if (ffn) v.push_back(wr_ffn(ffn == 'm', last));
    mark_sp(v);
    return v;
  };
  const int k_gd = p.kind("gdp_dense", make(false, 'd', false));
  const int k_gl = p.kind("gdp_dense_last", make(false, 'd', true));
  const int k_g = p.kind("gdp", make(false, 0, false));
  const int k_gm = p.kind("gdp_moe", make(false, 'm', false));
  const int k_dm = p.kind("dsa_moe", make(true, 'm', false));
  std::vector<int> kinds(kBlocks);
  for (int L = 0; L < kBlocks; L++) {
    const BlockW& B = W_.blocks[L];
    const bool last = L == kBlocks - 1;
    if (last && (B.dsa || B.ffn != 'd')) qlog::fail("model", "the last block is not GDP + dense");
    if (B.dsa && B.ffn != 'm') qlog::fail("model", "block %d: DSA without an MoE", L);
    kinds[L] = last ? k_gl : B.dsa ? k_dm : !B.ffn ? k_g : B.ffn == 'd' ? k_gd : k_gm;
  }
  p.layers(kinds);

  // ---- pre: embed (vocab half + all-reduce; the tower's rows) → S = [e, e, e] + block 0's reads
  {
    std::vector<POp> pre;
    {
      POp o = op("embed", {}, {b.bE}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        embed_half(W_.embed, c.rank * kVocabHalf, kVocabHalf, H, d_ids_ + c.r0, c.n, R0(c, b.E, H), c.s);
        // vision: the given rows (image tokens) — the tower's output on rank 1, zeros on rank 0 (no lanes in such a step)
        if (nv_) vis::put_rows(b.E, H, d_vrows_, nv_, vemb_, vemb_ == nullptr, c.s);
      };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.bE;
      pre.push_back(o);
    }
    {
      POp o = op("wr.init", {b.bE}, {b.bS, b.bA, b.bC}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        Bufs& b = *b_;
        if (tapping(c)) tap("embed", -1, b.E, H * 2, {H}, 0, c.s);
        WresRead r[2];
        const int nr = reads_for(0, c, r);
        wres_step(R0(c, b.S, kStreams * H), kStreams * H, c.n, R0(c, b.E, H), H, nullptr, r, nr, c.s);
      };
      pre.push_back(o);
    }
    mark_sp(pre);
    p.pre(std::move(pre));
  }
  // ---- post: the head (EXL3 6 bits over the logit rows, vocab half fp32 → all-gather; the dec chain at any R: a row's
  // logits never depend on the step's kind)
  {
    std::vector<POp> post;
    POp o = op("head.lm", {b.bHN}, {b.bHEAD}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      Bufs& b = *b_;
      if (R_ <= 0) return;
      gather_rows(b.HN, H * 2, d_lr_, R_, b.HR, H * 2, H * 2, c.s);
      qlinear(W_.head, kExl3Dec, b.HR, R_, H, b.LOGH, c.s, ews(c.sid));
    };
    o.weights = [this](int, std::vector<L2Range>& v) { xw(W_.head, v); };
    o.coll.kind = PColl::kCustom, o.coll.reads = {b.bHEAD}, o.coll.writes = {b.bHEAD};
    o.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
      Bufs& b = *b_;
      if (R_ <= 0 || vpart_) return -1;  // (P812: the round's accept reads this rank's half — target() part)
      const long hw = long(kVocabHalf) * 4;
      const AgPiece pp{b.LOGH, b.LOG, hw, 2 * hw, 0, hw, int(hw)};
      return pc.gather_rows(&pp, 1, R_, c.s, async);
    };
    post.push_back(o);
    p.post(std::move(post));
  }
}

}  // namespace PLUS_NS

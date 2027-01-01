// fitq.cu — Mistral 5 Flash's instance of the common FITQ 2.0 dense library (kernels/fitq/fitq_dense.h): every trunk
// linear and the head of the served FITQ 2.0 pack (Mia FITQ2 3.5bpw: fq5 trunk, fq6 head / indexer wq_b). Its switches:
// pdl with the EXL3 library's (P1300 exl3_pdl — one launch rule for the trunk's linears); dk = P1401 fitq_dk; serve.toml
// server.fitq_act (cfg.extra["fitq_act"], set once at init by fitq_set_act — lossy forms, default a16): "a8" = every call
// and the routed experts A8 (moe_fitq_a8, before the MoE scratch is made); "a8_prefill" = the prompt-chunk calls A8
// (a8_pf), the routed experts' prompt chunks A8 too when kFitqMoePfA8 (moe_fitq_a8_prefill) — verify / draft / decode
// stay A16. pf8n = P1410 fitq_pf8n with pf_res = P4798 fitq_pf_res (kPfRes SMs; Muse Glimmer's P1410 / P4796). Glimmer's
// decode switches stay off here: dkf / dws measured no gain at Flash's verify widths (patches.def's retired notes),
// dk64 / dk128 / dcs / dsw take rows past 32, fq4 tiles or 49 … 64 rows (no Flash verify width).
#include <string>

#include "kernels/fitq/fitq_impl.cuh"
#include "kernels/moe/moe.h"
#include "model/load.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
bool g_fitq_a8 = false, g_fitq_a8_pf = false;
// P4798: the SMs P1410's persistent prompt GEMM leaves to the collectives (Muse Glimmer's P4796 value)
constexpr int kPfRes = 1;
}

void fitq_set_act(const std::string& form) {
  if (form != "a16" && form != "a8" && form != "a8_prefill")
    qlog::fail("fitq", "fitq_act \"%s\": a16, a8 or a8_prefill", form.c_str());
  g_fitq_a8 = form == "a8";
  g_fitq_a8_pf = form == "a8_prefill";
  moe_fitq_a8(g_fitq_a8);
  moe_fitq_a8_prefill(g_fitq_a8_pf && kFitqMoePfA8);
}

FitqModel fitq_model() {
  FitqModel m;
  m.pdl = patch::on(patch::exl3_pdl);
  m.a8 = g_fitq_a8 || patch::on(patch::fitq_dec_a8);  // (P4863: the decode kinds too — a8_pf keeps the prompt's)
  m.dk = patch::on(patch::fitq_dk);
  // P1411 / P1421 / P1430 (Muse Glimmer's, common): gemm_wc on dense.w1 and q | k | v (≥ 64 blocks on ≥ 4 splits),
  // and the head (rot_out 1, 131072 outputs a rank) by gemm_wc pieces at ≤ 40 rows — the same bits; Glimmer's dk64 /
  // dkf / dcs / dsw stay off (slower on Flash's narrow calls: dsa.iq, sh.w1 / w2 past 16 rows — mg15-spd u9-flat.log)
  m.dws = patch::on(patch::fitq_dws), m.wseq = patch::on(patch::fitq_wseq), m.whd = patch::on(patch::fitq_whd);
  // P1434 (common FitqModel::wt_end): gemm_wt's PDL trigger after its epilogue — an a16 prompt step of ≤ 32 rows runs
  // the GDP input group member by member (fitq_linear_n takes the prompt kind only past 64 rows), GDP wk alone by
  // gemm_wt and wv / wz right behind it on the same workspace (session28 m5f-pdl: its k wrong run to run with the
  // trigger at its start; decode-kind steps never take gemm_wt here)
  m.wt_end = patch::on(patch::fitq_wt_end);
  m.a8_pf = g_fitq_a8_pf;
  // P1440 fitq_a8d (lossy, off): the small linears' decode kinds A8 by gemm8d, the A8 operand from the fp32 x_rot
  // (FORMAT.md §4, Mia's — Muse Glimmer's a8_xr) for every A8 call then
  m.a8d = patch::on(patch::fitq_a8d);
  m.a8_xr = m.a8d;
  m.a8p = m.a8d && patch::on(patch::fitq_a8p);  // (P1441: the shared expert's pair — layer.cc mlp_ops)
  m.tune = patch::on(patch::tune);  // (P900: gemm8d's picks from model/tune_table.h, kFitqA8)
  m.pf8n = patch::on(patch::fitq_pf8n);
  m.pf8m = m.pf8s = patch::on(patch::fitq_pf8m);  // (P1427, Glimmer's: the sums from 1.5 · 2^23 + the stage released in parts)
  m.pf_res = patch::on(patch::fitq_pf_res) ? kPfRes : 0;
  m.grp9 = patch::on(patch::pf_lane_fit);  // (P4981: a 2,080-row lane's 17th row block in the group before)
  // P1442 (common): the A8 prompt decode cache at ≥ 1024 rows and K ≥ 1024 as a ring — gdp.wo (K 1280), the latent up
  // (K 1536) and the SP halves (moe.down, dsa.wo at 1,024 / 1,040 rows) by gemm8r_k instead of gemm8w_k; the cache's
  // size unchanged (model.cc: the dense FFN's set stays the largest)
  if (patch::on(patch::fitq_dc_rows)) m.dc_min_rows = 1024, m.dc_min_in = 1024;
  m.g16 = patch::on(patch::fitq_g16);  // (P1443: row-block groups of 16 — a lane's weights streamed once a call)
  // P1444 (common; sum order: gate --pf + golden): the prompt kind's A8 calls as one chain over the K128 blocks, the
  // cached ones by gemm8q_k's 256 × 128 tiles
  m.ch1 = m.q256 = patch::on(patch::fitq_q256);
  return m;
}

}  // namespace PLUS_NS

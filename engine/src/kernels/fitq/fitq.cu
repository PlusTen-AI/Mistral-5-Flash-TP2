// fitq.cu — Mistral 5 Flash's instance of the common FITQ 2.0 dense library (kernels/fitq/fitq_dense.h): every trunk
// linear and the head of the served FITQ 2.0 pack (Mia FITQ2 3.5bpw: fq5 trunk, fq6 head / indexer wq_b). Its switches:
// pdl with the EXL3 library's (P1300 exl3_pdl — one launch rule for the trunk's linears); dk = P1401 fitq_dk; serve.toml
// server.fitq_act (cfg.extra["fitq_act"], set once at init by fitq_set_act — lossy forms, default a16): "a8" = every call
// and the routed experts A8 (moe_fitq_a8, before the MoE scratch is made); "a8_prefill" = the prompt-chunk calls A8
// (a8_pf), the routed experts' prompt chunks A8 too when kFitqMoePfA8 (moe_fitq_a8_prefill) — verify / draft / decode
// stay A16.
#include <string>

#include "kernels/fitq/fitq_impl.cuh"
#include "kernels/moe/moe.h"
#include "model/load.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
bool g_fitq_a8 = false, g_fitq_a8_pf = false;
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
  m.a8 = g_fitq_a8;
  m.dk = patch::on(patch::fitq_dk);
  m.a8_pf = g_fitq_a8_pf;
  return m;
}

}  // namespace PLUS_NS

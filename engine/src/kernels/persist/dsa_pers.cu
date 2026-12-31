// dsa_pers.cu — Mistral 5 Flash's DSA chains on the common persistent workers (dsa_pers.h; common kernels/persist).
#include "kernels/persist/dsa_pers.h"

#include "core/log.h"
#include "kernels/latent/math.cuh"
#include "kernels/persist/pom.cuh"
#include "kernels/persist/psel.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
using Psel = persist::PselPol<DsaRule, 1024, kPselLocal>;
using Pom = persist::PomPol<kDsaHeads, kDsaDim, latent::Exp2>;  // (MqaPol's exponent, dsa.cu k_merge's)
using PomR = persist::PomPol<kDsaHeads, kDsaDim, latent::Exp2, 1024, true>;  // (P4867 dsa_rcp: k_merge's RCP form)
static_assert(Psel::kWire == kPselWire && Pom::kWire == kPomWire && PomR::kWire == kPomWire, "dsa_pers.h's wire widths");
}  // namespace

bool dsa_psel_fits(int max_pos, int rank) { return persist::psel_fits<DsaRule, kPselLocal>(max_pos, rank); }

void dsa_psel(const ArRowsDesc& d, const float* L, int ldl, const DsaSeq* seqs, int B, int rank, int* idx, int* cnt,
              cudaStream_t s) {
  if (d.c.wl != kPselWire || d.c.rows < 1 || ldl < 1) qlog::fail("dsa", "psel: wire %d, rows %d, ldl %d", d.c.wl, d.c.rows, ldl);
  persist::PselArgs a;
  a.L = L, a.ldl = ldl, a.seqs = seqs, a.B = B, a.rank = rank, a.idx = idx, a.cnt = cnt;
  persist::launch<Psel>(d, a, s);
}

void dsa_pom(const ArRowsDesc& d, const float* part, long ldp, const float* lse, long ldl, int rank, bf16* o, long ldo,
             cudaStream_t s) {
  if (d.c.wl != kPomWire || d.c.rows < 1 || ldp % 4 || ldl % 4 || ldo % 4)
    qlog::fail("dsa", "pom: wire %d, rows %d, ld %ld %ld %ld", d.c.wl, d.c.rows, ldp, ldl, ldo);
  persist::PomArgs a;
  a.part = part, a.ldp = ldp, a.lse = lse, a.ldl = ldl, a.rank = rank, a.o = o, a.ldo = ldo;
  if (patch::on(patch::dsa_rcp)) persist::launch<PomR>(d, a, s);
  else persist::launch<Pom>(d, a, s);
}

}  // namespace PLUS_NS

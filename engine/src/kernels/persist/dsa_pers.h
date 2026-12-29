// dsa_pers.h — Mistral 5 Flash's uses of the common persistent decode workers (common kernels/persist, persist.h):
// the DSA mixer's two chains across collectives, decode / verify, TP2 over the pair's fused path (model/layer.cc wires
// them: dsa.psel, dsa.pom).
//   P814 pers_sel  idx score (dsa.sel) → [this rank's top 2048 → the lists' exchange → the rank merge] in one launch:
//                  in place of idxsel's dense path / k_dsel, dsa.selx's gather and dsa.merge's idx_merge (the same idx /
//                  cnt: idxsel's exact sets) — the rule DsaRule, rows ≤ kPselRows, local keys a row ≤ kPselLocal
//   P815 pers_pom  dsa.attn's partials (fp32 [32 × 256] ‖ lse [32]) → [exchange → the rank merge] in one launch: in
//                  place of dsa.attn.x's gather and dsa.omerge's k_merge (the same split.h lse rule, Exp2: its bytes)
#pragma once
#include "core/common.h"
#include "kernels/dsa/dsa.h"

namespace PLUS_NS {

struct ArRowsDesc;  // core/transport.h (kernels/comm/rdma_ar_dev.cuh)

constexpr int kPselLocal = 16384;                                 // local keys a row the select worker holds
constexpr int kPselWire = kDsaLd * 8 / 2;                         // its wire row: the list, bf16 slots (16 KiB)
constexpr int kPomWire = 2 * (kDsaHeads * kDsaDim + kDsaHeads);   // the partial ‖ lse, bf16 slots (32,896 B)
// a step whose largest position is max_pos: every row's local keys fit the select worker
bool dsa_psel_fits(int max_pos, int rank);
// L [M][ldl]: idx_score's fp32 scores of the call's rows (rows 0 … M − 1 = d's rows); seqs / B the call's view →
// idx [M][kDsaLd], cnt [M] (idx_merge's)
void dsa_psel(const ArRowsDesc& d, const float* L, int ldl, const DsaSeq* seqs, int B, int rank, int* idx, int* cnt,
              cudaStream_t s);
// part [M][ldp] fp32 (head h at 256h), lse [M][ldl] (dsa_attn's partial) → o [M][ldo] bf16 (dsa_merge's)
void dsa_pom(const ArRowsDesc& d, const float* part, long ldp, const float* lse, long ldl, int rank, bf16* o, long ldo,
             cudaStream_t s);

}  // namespace PLUS_NS

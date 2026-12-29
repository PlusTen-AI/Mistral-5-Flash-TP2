// pers_k.cu — test_pers.py's reference launches: idxsel's dense-path select (k_sel0 + the k_mergew tree past 8192 local
// keys) and the final rank merge (merge_final) with Flash's rule — the kernels idx_select's dense path and idx_merge
// launch (dsa.cu), from fp32 scores the test writes.
#include <algorithm>

#include "kernels/dsa/dsa.h"
#include "kernels/idxsel/idxsel.cuh"

namespace PLUS_NS {
namespace perstest {

void ref_select(const float* L, int ldl, const DsaSeq* seqs, int B, int M, int max_pos, int rank, DsaCand* cand,
                DsaCand* la, DsaCand* lb, cudaStream_t s) {
  const int nmax = std::max(1, idxsel::row_local<DsaRule>(max_pos, rank, 2));
  const int nch = (nmax + idxsel::kC0 - 1) / idxsel::kC0;
  idxsel::select_dense<DsaRule>(L, ldl, seqs, B, 0, M, rank, 2, nch, la, lb, cand, false, s);
  CUDA_CHECK(cudaGetLastError());
}
void ref_merge(const DsaCand* cand2, const DsaSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s) {
  idxsel::merge_final<DsaRule>(cand2, 2, seqs, B, M, idx, cnt, false, s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace perstest
}  // namespace PLUS_NS

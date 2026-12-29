// Test binding for test_pers.py: P814 pers_sel / P815 pers_pom (common kernels/persist with Flash's DSA shapes,
// kernels/persist/dsa_pers.cu) against the ops they replace, on both ranks (TP2 over the pair's RDMA transport):
//   sel  the reference: idxsel's dense select (pers_k.cu) → Comm::all_gather_rows (dsa.selx's piece) → merge_final;
//        the worker: Comm::ar_rows → dsa_psel
//   pom  the reference: Comm::all_gather_rows (dsa.attn.x's two pieces) → dsa_merge (dsa.cu k_merge); the worker:
//        Comm::ar_rows → dsa_pom
// µs a call back-to-back (both ranks issue the same calls). Calls on torch's current stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "core/comm.h"
#include "kernels/comm/rdma_ar.h"
#include "kernels/dsa/dsa.h"
#include "kernels/persist/dsa_pers.h"
#include "model/patches.h"

namespace PLUS_NS {
namespace perstest {
void ref_select(const float* L, int ldl, const DsaSeq* seqs, int B, int M, int max_pos, int rank, DsaCand* cand,
                DsaCand* la, DsaCand* lb, cudaStream_t s);
void ref_merge(const DsaCand* cand2, const DsaSeq* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s);
}  // namespace perstest
}  // namespace PLUS_NS

namespace {
namespace P = PLUS_NS;
constexpr int kMaxRows = 64, kLL = P::kDsaLd, kPart = P::kDsaHeads * P::kDsaDim, kNH = P::kDsaHeads;
std::unique_ptr<P::Comm> C;
int g_rank = 0;
cudaEvent_t E0, E1;
P::DsaCand *cand = nullptr, *cand2 = nullptr, *la = nullptr, *lb = nullptr;
float *part2 = nullptr, *lse2 = nullptr;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
void init(int rank, const std::string& ip, int port) {
  g_rank = rank;
  C = std::make_unique<P::Comm>(rank, ip, port);
  CUDA_CHECK(cudaEventCreate(&E0));
  CUDA_CHECK(cudaEventCreate(&E1));
  CUDA_CHECK(cudaMalloc(&cand, size_t(kMaxRows) * kLL * sizeof(P::DsaCand)));
  CUDA_CHECK(cudaMalloc(&cand2, size_t(2) * kMaxRows * kLL * sizeof(P::DsaCand)));
  CUDA_CHECK(cudaMalloc(&la, size_t(kMaxRows) * 4 * kLL * sizeof(P::DsaCand)));
  CUDA_CHECK(cudaMalloc(&lb, size_t(kMaxRows) * 4 * kLL * sizeof(P::DsaCand)));
  CUDA_CHECK(cudaMalloc(&part2, size_t(kMaxRows) * 2 * kPart * 4));
  CUDA_CHECK(cudaMalloc(&lse2, size_t(kMaxRows) * 2 * kNH * 4));
}
void close_all() {
  CUDA_CHECK(cudaDeviceSynchronize());
  for (void* p : {(void*)cand, (void*)cand2, (void*)la, (void*)lb, (void*)part2, (void*)lse2}) CUDA_CHECK(cudaFree(p));
  C.reset();
}
void set_patch(const std::string& n, bool on) { P::patch::set(n, on); }
const P::DsaSeq* sq(const torch::Tensor& t) { return reinterpret_cast<const P::DsaSeq*>(t.data_ptr<int>()); }

// ---- sel: L [M][ldl] fp32, seqs int32 [B][4] (slot, pos0, row0, n) on the device, idx [M][2048], cnt [M]
struct Sel {
  const float* L;
  int ldl, B, M, max_pos;
  const P::DsaSeq* seqs;
  int *idx, *cnt;
};
Sel mk_sel(torch::Tensor L, torch::Tensor seqs, int max_pos, torch::Tensor idx, torch::Tensor cnt) {
  TORCH_CHECK(L.dim() == 2 && L.size(0) <= kMaxRows && seqs.dim() == 2 && seqs.size(1) == 4, "sel shapes");
  return Sel{L.data_ptr<float>(), int(L.size(1)), int(seqs.size(0)), int(L.size(0)), max_pos, sq(seqs),
             idx.data_ptr<int>(), cnt.data_ptr<int>()};
}
void sel_select(const Sel& c, cudaStream_t s) {
  P::perstest::ref_select(c.L, c.ldl, c.seqs, c.B, c.M, c.max_pos, g_rank, cand, la, lb, s);
}
void sel_gather(const Sel& c, cudaStream_t s) {
  const long row = long(kLL) * sizeof(P::DsaCand);
  const P::AgPiece pc{cand, cand2, row, row, 0, (long long)c.M * row, int(row)};  // (layer.cc sel_pieces)
  C->all_gather_rows(&pc, 1, c.M, s);
}
void sel_merge(const Sel& c, cudaStream_t s) { P::perstest::ref_merge(cand2, c.seqs, c.B, c.M, c.idx, c.cnt, s); }
void sel_ref(const Sel& c, cudaStream_t s) { sel_select(c, s), sel_gather(c, s), sel_merge(c, s); }
bool sel_new(const Sel& c, cudaStream_t s) {
  return C->ar_rows(reinterpret_cast<P::bf16*>(cand), c.M, P::kPselWire, P::kPselWire, s,
                    [&](const P::ArRowsDesc& d, cudaStream_t x) {
                      P::dsa_psel(d, c.L, c.ldl, c.seqs, c.B, g_rank, c.idx, c.cnt, x);
                    });
}
// worker 0: the reference chain, 1: the worker; part (reference only): 1 select, 2 gather, 3 merge
bool sel(torch::Tensor L, torch::Tensor seqs, int max_pos, torch::Tensor idx, torch::Tensor cnt, bool worker) {
  const Sel c = mk_sel(L, seqs, max_pos, idx, cnt);
  if (!worker) return sel_ref(c, cur()), true;
  return sel_new(c, cur());
}

// ---- pom: part [M][8192] fp32, lse [M][32] fp32 → o [M][8192] bf16
struct Pom {
  const float *part, *lse;
  int M;
  P::bf16* o;
};
Pom mk_pom(torch::Tensor part, torch::Tensor lse, torch::Tensor o) {
  TORCH_CHECK(part.size(0) <= kMaxRows && part.size(1) == kPart && lse.size(1) == kNH && o.size(1) == kPart, "pom shapes");
  return Pom{part.data_ptr<float>(), lse.data_ptr<float>(), int(part.size(0)), reinterpret_cast<P::bf16*>(o.data_ptr())};
}
void pom_gather(const Pom& c, cudaStream_t s) {  // (layer.cc part_pieces)
  const long pr = long(kPart) * 4, lr = long(kNH) * 4;
  const P::AgPiece pc[2] = {P::AgPiece{c.part, part2, pr, 2 * pr, 0, pr, int(pr)},
                            P::AgPiece{c.lse, lse2, lr, 2 * lr, 0, lr, int(lr)}};
  C->all_gather_rows(pc, 2, c.M, s);
}
void pom_merge(const Pom& c, cudaStream_t s) {
  P::dsa_merge(part2, lse2, part2 + kPart, lse2 + kNH, 2 * kPart, 2 * kNH, false, c.M, 0, kNH, c.o, kPart, s);
}
bool pom_new(const Pom& c, cudaStream_t s) {
  return C->ar_rows(reinterpret_cast<P::bf16*>(const_cast<float*>(c.part)), c.M, P::kPomWire, P::kPomWire, s,
                    [&](const P::ArRowsDesc& d, cudaStream_t x) {
                      P::dsa_pom(d, c.part, kPart, c.lse, kNH, g_rank, c.o, kPart, x);
                    });
}
bool pom(torch::Tensor part, torch::Tensor lse, torch::Tensor o, bool worker) {
  const Pom c = mk_pom(part, lse, o);
  if (!worker) return pom_gather(c, cur()), pom_merge(c, cur()), true;
  return pom_new(c, cur());
}

// µs a call (median, min of reps after one warm rep), back-to-back calls of f
template <class F>
std::vector<double> timed(F f, int iters, int reps) {
  const cudaStream_t s = cur();
  std::vector<double> ts;
  for (int rep = 0; rep < reps + 1; rep++) {
    C->barrier(s);
    CUDA_CHECK(cudaEventRecord(E0, s));
    for (int i = 0; i < iters; i++) f(s);
    CUDA_CHECK(cudaEventRecord(E1, s));
    CUDA_CHECK(cudaEventSynchronize(E1));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, E0, E1));
    if (rep) ts.push_back(ms * 1000.0 / iters);
  }
  std::sort(ts.begin(), ts.end());
  return {ts[ts.size() / 2], ts.front()};
}
// what: 0 the reference chain, 1 the worker, 2 select alone, 3 gather alone, 4 merge alone
std::vector<double> time_sel(torch::Tensor L, torch::Tensor seqs, int max_pos, torch::Tensor idx, torch::Tensor cnt,
                             int what, int iters, int reps) {
  const Sel c = mk_sel(L, seqs, max_pos, idx, cnt);
  switch (what) {
    case 0: return timed([&](cudaStream_t s) { sel_ref(c, s); }, iters, reps);
    case 1: return timed([&](cudaStream_t s) { TORCH_CHECK(sel_new(c, s), "not on the fused path"); }, iters, reps);
    case 2: return timed([&](cudaStream_t s) { sel_select(c, s); }, iters, reps);
    case 3: return timed([&](cudaStream_t s) { sel_gather(c, s); }, iters, reps);
    default: return timed([&](cudaStream_t s) { sel_merge(c, s); }, iters, reps);
  }
}
// what: 0 the reference (gather + merge), 1 the worker, 2 gather alone, 3 merge alone
std::vector<double> time_pom(torch::Tensor part, torch::Tensor lse, torch::Tensor o, int what, int iters, int reps) {
  const Pom c = mk_pom(part, lse, o);
  switch (what) {
    case 0: return timed([&](cudaStream_t s) { pom_gather(c, s), pom_merge(c, s); }, iters, reps);
    case 1: return timed([&](cudaStream_t s) { TORCH_CHECK(pom_new(c, s), "not on the fused path"); }, iters, reps);
    case 2: return timed([&](cudaStream_t s) { pom_gather(c, s); }, iters, reps);
    default: return timed([&](cudaStream_t s) { pom_merge(c, s); }, iters, reps);
  }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("close", &close_all);
  m.def("set_patch", &set_patch);
  m.def("sel", &sel);
  m.def("pom", &pom);
  m.def("time_sel", &time_sel);
  m.def("time_pom", &time_pom);
}

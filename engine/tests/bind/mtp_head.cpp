// mtp_head.cpp — tests/test_mtp_head.py: P3241's draft head shortlist (kernels/mtp lr_topsel / lr_rerank / lr_expand)
// at the engine's shapes on one GPU — the factor (lr_b [R][5632], each rank's lr_a [131072][R], bf16 Lins as
// model/mtp.cc makes them), two NVFP4 head halves (lin_load_nvfp4), the head_step calls in its order, and µs a call
// (CUDA events around back-to-back calls on the current stream).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/linear/linear.h"
#include "kernels/mtp/mtp_k.h"
#include "model/patches.h"

namespace {
using namespace PLUS_NS;
constexpr int kH = 5632, kVH = 131072, kK = 1024;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

struct St {
  Lin lrb, lra[2], hdn[2];
  int R = 0, BM = 0;
  float *SCR = nullptr, *LH = nullptr, *LRV = nullptr, *CGV = nullptr, *LF = nullptr;
  int *LRI = nullptr, *CGI = nullptr;
  bf16* UB = nullptr;
  bf16* G = nullptr;
} g;

template <typename T>
T* dm(size_t n) {
  T* p = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

// lrb bf16 [R][5632], lra0 / lra1 bf16 [131072][R] (cpu); codes uint8 [131072][2816], scales uint8 [131072][352] (cpu,
// one pair a rank), gs the global scales; bm rows at most
void setup(torch::Tensor lrb, torch::Tensor lra0, torch::Tensor lra1, std::vector<torch::Tensor> codes,
           std::vector<torch::Tensor> scales, std::vector<double> gs, int bm) {
  g.R = int(lrb.size(0)), g.BM = bm;
  auto bytes = [](torch::Tensor t) { return reinterpret_cast<const uint8_t*>(t.contiguous().data_ptr()); };
  lrb = lrb.contiguous(), lra0 = lra0.contiguous(), lra1 = lra1.contiguous();
  g.lrb = lin_make(WMat::BF16, g.R, kH, bytes(lrb), nullptr);
  g.lra[0] = lin_make(WMat::BF16, kVH, g.R, bytes(lra0), nullptr);
  g.lra[1] = lin_make(WMat::BF16, kVH, g.R, bytes(lra1), nullptr);
  for (int r = 0; r < 2; r++) {
    auto c = codes[r].contiguous(), s = scales[r].contiguous();
    g.hdn[r] = lin_load_nvfp4(kVH, kH, c.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), float(gs[r]), 0);
  }
  g.SCR = dm<float>(size_t(bm) * kVH), g.LH = dm<float>(size_t(bm) * kVH), g.LRV = dm<float>(size_t(bm) * kK);
  g.CGV = dm<float>(size_t(bm) * 2 * kK), g.CGI = dm<int>(size_t(bm) * 2 * kK), g.LRI = dm<int>(size_t(bm) * kK);
  g.LF = dm<float>(size_t(bm) * 2 * kVH), g.UB = dm<bf16>(size_t(bm) * g.R), g.G = dm<bf16>(size_t(bm) * kH);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
}

// head_step's P3241 calls for rank r on g rows x [B][5632]: (list [B][K], lh [B][131072] or, comp, cv [B][K])
std::vector<torch::Tensor> head(torch::Tensor x, int r, bool cluster, bool comp) {
  const int B = int(x.size(0));
  TORCH_CHECK(B <= g.BM && x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.size(1) == kH);
  auto s = cur();
  const bf16* xp = reinterpret_cast<const bf16*>(x.contiguous().data_ptr());
  C10_CUDA_CHECK(cudaMemsetAsync(g.LH, 0x7f, size_t(B) * kVH * 4, s));  // (stale bytes: what a fill must overwrite)
  lin_forward(g.lrb, xp, g.UB, B, s);
  lin_forward_f32(g.lra[r], g.UB, g.SCR, B, s);
  lr_topsel(g.SCR, B, kVH, kK, g.LRI, comp ? nullptr : g.LH, s, cluster);
  lr_rerank(g.hdn[r].w, g.hdn[r].s, g.hdn[r].gs, kH, xp, kH, g.LRI, kK, B, g.LH, kVH, s, comp ? g.LRV : nullptr);
  auto o = torch::TensorOptions().device(torch::kCUDA);
  auto li = torch::empty({B, kK}, o.dtype(torch::kInt32));
  C10_CUDA_CHECK(cudaMemcpyAsync(li.data_ptr(), g.LRI, size_t(B) * kK * 4, cudaMemcpyDeviceToDevice, s));
  torch::Tensor v;
  if (comp) {
    v = torch::empty({B, kK}, o.dtype(torch::kFloat32));
    C10_CUDA_CHECK(cudaMemcpyAsync(v.data_ptr(), g.LRV, size_t(B) * kK * 4, cudaMemcpyDeviceToDevice, s));
  } else {
    v = torch::empty({B, kVH}, o.dtype(torch::kFloat32));
    C10_CUDA_CHECK(cudaMemcpyAsync(v.data_ptr(), g.LH, size_t(B) * kVH * 4, cudaMemcpyDeviceToDevice, s));
  }
  auto sc = torch::empty({B, kVH}, o.dtype(torch::kFloat32));
  C10_CUDA_CHECK(cudaMemcpyAsync(sc.data_ptr(), g.SCR, size_t(B) * kVH * 4, cudaMemcpyDeviceToDevice, s));
  return {li, v, sc};
}

// lr_topsel alone on given scores sc [B][n] (fp32 cuda): (list, lh)
std::vector<torch::Tensor> topsel(torch::Tensor sc, int K, bool cluster) {
  sc = sc.contiguous();
  const int B = int(sc.size(0)), n = int(sc.size(1));
  auto li = torch::empty({B, K}, sc.options().dtype(torch::kInt32));
  auto lh = torch::full({B, n}, 7.f, sc.options());
  lr_topsel(sc.data_ptr<float>(), B, n, K, li.data_ptr<int>(), lh.data_ptr<float>(), cur(), cluster);
  return {li, lh};
}

// lr_expand: ci int32 / cv fp32 [B][2][K] → [B][2 · 131072]
torch::Tensor expand(torch::Tensor ci, torch::Tensor cv) {
  ci = ci.contiguous(), cv = cv.contiguous();
  const int B = int(ci.size(0));
  auto lf = torch::full({B, 2 * kVH}, 7.f, cv.options());
  lr_expand(ci.data_ptr<int>(), cv.data_ptr<float>(), kK, 2, B, kVH, lf.data_ptr<float>(), 2 * kVH, cur());
  return lf;
}

// µs a call of `what` at B rows (rank 0; inputs: the last head() call's buffers): lrb · lra · ts (one CTA, with the
// fill) · ts_cl (with the fill) · ts_cl0 (no fill) · rerank · rerank_c · expand · old (lrb, lra, ts, rerank: the P3241
// head) · cl (P3243) · comp (P3243 + P3244: ts_cl0, rerank_c, expand — the gather not included: 512 → 8 KiB a row)
double bench(const std::string& what, int B, int iters) {
  auto s = cur();
  auto one = [&] {
    const bool L = what == "lrb" || what == "old" || what == "cl" || what == "comp";
    const bool A = what == "lra" || (L && what != "lrb");
    if (L) lin_forward(g.lrb, g.G, g.UB, B, s);
    if (A) lin_forward_f32(g.lra[0], g.UB, g.SCR, B, s);
    if (what == "ts" || what == "old") lr_topsel(g.SCR, B, kVH, kK, g.LRI, g.LH, s, false);
    if (what == "ts_cl" || what == "cl") lr_topsel(g.SCR, B, kVH, kK, g.LRI, g.LH, s, true);
    if (what == "ts_cl0" || what == "comp") lr_topsel(g.SCR, B, kVH, kK, g.LRI, nullptr, s, true);
    if (what == "rerank" || what == "old" || what == "cl")
      lr_rerank(g.hdn[0].w, g.hdn[0].s, g.hdn[0].gs, kH, g.G, kH, g.LRI, kK, B, g.LH, kVH, s);
    if (what == "rerank_c" || what == "comp")
      lr_rerank(g.hdn[0].w, g.hdn[0].s, g.hdn[0].gs, kH, g.G, kH, g.LRI, kK, B, g.LH, kVH, s, g.LRV);
    if (what == "expand" || what == "comp") lr_expand(g.CGI, g.CGV, kK, 2, B, kVH, g.LF, 2 * kVH, s);
  };
  for (int i = 0; i < 3; i++) one();
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  C10_CUDA_CHECK(cudaEventRecord(e0, s));
  for (int i = 0; i < iters; i++) one();
  C10_CUDA_CHECK(cudaEventRecord(e1, s));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return 1e3 * ms / iters;
}

// the bench inputs: g rows x [B][5632] and expand's ci / cv [B][2][K] (cuda)
void bench_in(torch::Tensor x, torch::Tensor ci, torch::Tensor cv) {
  auto s = cur();
  C10_CUDA_CHECK(cudaMemcpyAsync(g.G, x.contiguous().data_ptr(), size_t(x.numel()) * 2, cudaMemcpyDeviceToDevice, s));
  C10_CUDA_CHECK(cudaMemcpyAsync(g.CGI, ci.contiguous().data_ptr(), size_t(ci.numel()) * 4, cudaMemcpyDeviceToDevice, s));
  C10_CUDA_CHECK(cudaMemcpyAsync(g.CGV, cv.contiguous().data_ptr(), size_t(cv.numel()) * 4, cudaMemcpyDeviceToDevice, s));
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
}

void close_all() {
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  for (Lin* L : {&g.lrb, &g.lra[0], &g.lra[1], &g.hdn[0], &g.hdn[1]}) lin_free(*L);
  for (void* p : {(void*)g.SCR, (void*)g.LH, (void*)g.LRV, (void*)g.CGV, (void*)g.CGI, (void*)g.LRI, (void*)g.LF,
                  (void*)g.UB, (void*)g.G})
    cudaFree(p);
  g = St{};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("setup", &setup);
  m.def("head", &head);
  m.def("topsel", &topsel);
  m.def("expand", &expand);
  m.def("bench", &bench);
  m.def("bench_in", &bench_in);
  m.def("close", &close_all);
}

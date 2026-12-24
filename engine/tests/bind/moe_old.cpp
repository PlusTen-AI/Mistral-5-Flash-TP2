// Test binding for kernels/moe as it was at an older revision (tests/test_moe.py check 0: the old path's bits): the staged
// TU scratch/moe_old/moe_old_wrap.cu (test_moe.py --prep-old) compiles that revision's kernels/moe, fmt_exl3.cuh,
// moe_common and core headers in namespace m5f_old; this file binds its wrapper moe_old::* (plain types only — none of
// the current tree's headers). Layers and scratch are handles (int64); every call on the current stream.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace moe_old {
const char* rev();
void* experts_new(const int* k1, const int* k2);
void experts_free(void* E);
void expert_put(void* E, int e, const int16_t* t1, const int16_t* t2, cudaStream_t s);
void vectors(void* E, const void* suh1, const void* svh1, const void* suh2, const void* svh2);
void* scratch_new(int rows);
void scratch_free(void* S);
void experts(void* E, void* S, const void* z, const int* ids, const float* w, int M, bool dec, bool f32, void* out,
             cudaStream_t s);
}  // namespace moe_old

namespace {
constexpr int kLat = 1536;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
void chk(const torch::Tensor& t, at::ScalarType d, bool cuda = true) {
  TORCH_CHECK(t.is_cuda() == cuda && t.is_contiguous() && t.scalar_type() == d, "tensor: device, contiguous, dtype");
}
void* hp(int64_t h) { return reinterpret_cast<void*>(h); }

std::string rev() { return moe_old::rev(); }
int64_t experts_new(torch::Tensor k1, torch::Tensor k2) {  // int32 CPU [512] each
  chk(k1, torch::kInt32, false), chk(k2, torch::kInt32, false);
  TORCH_CHECK(k1.numel() == 512 && k2.numel() == 512, "512 widths each");
  return reinterpret_cast<int64_t>(moe_old::experts_new(k1.data_ptr<int>(), k2.data_ptr<int>()));
}
void experts_free(int64_t h) { moe_old::experts_free(hp(h)); }
// CUDA int16 rank slices, shaped as the old path's widths (the test passes the widths it gave experts_new)
void expert_put(int64_t h, int e, torch::Tensor t1, torch::Tensor t2) {
  chk(t1, torch::kInt16), chk(t2, torch::kInt16);
  moe_old::expert_put(hp(h), e, t1.data_ptr<int16_t>(), t2.data_ptr<int16_t>(), st());
}
void experts_vectors(int64_t h, torch::Tensor suh1, torch::Tensor svh1, torch::Tensor suh2, torch::Tensor svh2) {
  for (auto* t : {&suh1, &svh1, &suh2, &svh2})
    TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat16 && t->dim() == 2 && t->size(0) == 512,
                "vectors: fp16 [512, n]");
  cudaStreamSynchronize(st());
  moe_old::vectors(hp(h), suh1.data_ptr(), svh1.data_ptr(), suh2.data_ptr(), svh2.data_ptr());
}
int64_t scratch_new(int rows) { return reinterpret_cast<int64_t>(moe_old::scratch_new(rows)); }
void scratch_free(int64_t h) { moe_old::scratch_free(hp(h)); }
// z bf16 [M, 1536], ids int32 / w fp32 [M, 10] → part [M, 1536] (fp32 or bf16)
torch::Tensor experts(int64_t he, int64_t hs, torch::Tensor z, torch::Tensor ids, torch::Tensor w, bool dec, bool f32) {
  chk(z, torch::kBFloat16), chk(ids, torch::kInt32), chk(w, torch::kFloat32);
  const int M = int(z.size(0));
  TORCH_CHECK(z.size(1) == kLat && ids.size(0) == M && w.size(0) == M, "shapes");
  auto out = torch::empty({M, kLat}, z.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  moe_old::experts(hp(he), hp(hs), z.data_ptr(), ids.data_ptr<int>(), w.data_ptr<float>(), M, dec, f32, out.data_ptr(),
                   st());
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rev", &rev);
  m.def("experts_new", &experts_new);
  m.def("experts_free", &experts_free);
  m.def("expert_put", &expert_put);
  m.def("experts_vectors", &experts_vectors);
  m.def("scratch_new", &scratch_new);
  m.def("scratch_free", &scratch_free);
  m.def("experts", &experts);
}

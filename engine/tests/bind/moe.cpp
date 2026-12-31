// Test binding for kernels/moe (tests/test_moe.py; the routing reference: tests/bind/moe_k.cu). Layers and scratch are
// handles (int64); every call on the current stream.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace PLUS_NS {
void moe_test_route_ref(const float* lg, const float* bias, int M, int* ids, float* w, cudaStream_t s);
}  // namespace PLUS_NS

namespace {
namespace n = PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
void chk(const torch::Tensor& t, at::ScalarType d, bool cuda = true) {
  TORCH_CHECK(t.is_cuda() == cuda && t.is_contiguous() && t.scalar_type() == d, "tensor: device, contiguous, dtype");
}
template <class T>
T* hp(int64_t h) { return reinterpret_cast<T*>(h); }
const half* hptr(const torch::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr()); }

// k1 / k2: int32 CPU [512], the widths (2·K) of every expert's w1 / w2; nh: int32 CPU [512] this rank's hidden of each
// (n_e = N_e / 2) or an empty tensor (all 3584)
int64_t experts_new(torch::Tensor k1, torch::Tensor k2, torch::Tensor nh) {
  chk(k1, torch::kInt32, false), chk(k2, torch::kInt32, false);
  TORCH_CHECK(k1.numel() == n::kMoeExperts && k2.numel() == n::kMoeExperts, "512 widths each");
  if (nh.numel() == 0) return reinterpret_cast<int64_t>(n::moe_alloc(k1.data_ptr<int>(), k2.data_ptr<int>()));
  chk(nh, torch::kInt32, false);
  TORCH_CHECK(nh.numel() == n::kMoeExperts, "512 hidden widths");
  return reinterpret_cast<int64_t>(n::moe_alloc(k1.data_ptr<int>(), k2.data_ptr<int>(), nh.data_ptr<int>()));
}
int hidden(int64_t h, int e) { return n::moe_hidden(hp<n::MoeExperts>(h), e); }
void experts_free(int64_t h) { n::moe_free(hp<n::MoeExperts>(h)); }
int64_t experts_bytes(int64_t h) { return int64_t(n::moe_expert_bytes(hp<n::MoeExperts>(h))); }
// expert e's rank slices as the tensor table gives them (CUDA int16): t1 [96, n/16, 8·k2_w1], t2 [n/16, 96, 8·k2_w2]
void expert_put(int64_t h, int e, torch::Tensor t1, torch::Tensor t2) {
  chk(t1, torch::kInt16), chk(t2, torch::kInt16);
  auto* E = hp<n::MoeExperts>(h);
  const int nt = n::moe_hidden(E, e) / 16;
  TORCH_CHECK(t1.dim() == 3 && t1.size(0) == n::kMoeLatent / 16 && t1.size(1) == nt &&
                  t1.size(2) == 8 * (n::moe_k2(E, e, false) & 0x7f),
              "w1 slice shape");
  TORCH_CHECK(t2.dim() == 3 && t2.size(0) == nt && t2.size(1) == n::kMoeLatent / 16 &&
                  t2.size(2) == 8 * (n::moe_k2(E, e, true) & 0x7f),
              "w2 slice shape");
  n::moe_pack_expert(E, e, t1.data_ptr<int16_t>(), t2.data_ptr<int16_t>(), st());
}
// fp16 (CPU or CUDA): suh1 [512, 1536], svh2 [512, 1536]; svh1, suh2 every expert's n back to back (any shape of Σ n
// values: [512, 3584] when all are 3584) — this rank's
void experts_vectors(int64_t h, torch::Tensor suh1, torch::Tensor svh1, torch::Tensor suh2, torch::Tensor svh2) {
  for (auto* t : {&suh1, &svh1, &suh2, &svh2})
    TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat16, "vectors: fp16, contiguous");
  const int64_t ns = int64_t(n::moe_hidden_sum(hp<n::MoeExperts>(h)));
  TORCH_CHECK(suh1.numel() == int64_t(n::kMoeExperts) * n::kMoeLatent && svh1.numel() == ns && suh2.numel() == ns &&
                  svh2.numel() == int64_t(n::kMoeExperts) * n::kMoeLatent,
              "vector lengths");
  cudaStreamSynchronize(st());  // (the copies are synchronous on the legacy stream)
  n::moe_set_vectors(hp<n::MoeExperts>(h), hptr(suh1), hptr(svh1), hptr(suh2), hptr(svh2));
}
// FITQ layers (moe_set_fitq): sin1 / sout2 fp16 [512, 1536], srow2 fp32 [512, 1536]; srow1 fp32 / sout1 / sin2 fp16 every
// expert's n back to back; unit1 / unit2 fp32 [512] — this rank's
void experts_fitq(int64_t h, torch::Tensor sin1, torch::Tensor srow1, torch::Tensor unit1, torch::Tensor sout1,
                  torch::Tensor sin2, torch::Tensor srow2, torch::Tensor unit2, torch::Tensor sout2) {
  const int64_t ns = int64_t(n::moe_hidden_sum(hp<n::MoeExperts>(h))), nl = int64_t(n::kMoeExperts) * n::kMoeLatent;
  for (auto* t : {&sin1, &sout1, &sin2, &sout2}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat16, "fp16");
  for (auto* t : {&srow1, &srow2, &unit1, &unit2}) TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kFloat32, "fp32");
  TORCH_CHECK(sin1.numel() == nl && sout2.numel() == nl && srow2.numel() == nl && srow1.numel() == ns &&
                  sout1.numel() == ns && sin2.numel() == ns && unit1.numel() == n::kMoeExperts &&
                  unit2.numel() == n::kMoeExperts, "FITQ vector lengths");
  cudaStreamSynchronize(st());
  n::moe_set_fitq(hp<n::MoeExperts>(h), hptr(sin1), srow1.data_ptr<float>(), unit1.data_ptr<float>(), hptr(sout1),
                  hptr(sin2), srow2.data_ptr<float>(), unit2.data_ptr<float>(), hptr(sout2));
}
int64_t scratch_new(int rows) { return reinterpret_cast<int64_t>(n::moe_scratch(rows)); }
void scratch_free(int64_t h) { n::moe_scratch_free(hp<n::MoeScratch>(h)); }
int64_t scratch_bytes(int rows) { return int64_t(n::moe_scratch_bytes(rows)); }
void poison(int64_t h) { n::moe_scratch_poison(hp<n::MoeScratch>(h), st()); }

std::vector<torch::Tensor> route(torch::Tensor lg, torch::Tensor bias) {
  chk(lg, torch::kFloat32), chk(bias, torch::kFloat32);
  const int M = int(lg.size(0));
  auto ids = torch::empty({M, n::kMoeTopK}, lg.options().dtype(torch::kInt32));
  auto w = torch::empty({M, n::kMoeTopK}, lg.options());
  n::moe_route(lg.data_ptr<float>(), int(lg.size(1)), bias.data_ptr<float>(), M, ids.data_ptr<int>(),
               w.data_ptr<float>(), st());
  return {ids, w};
}
std::vector<torch::Tensor> route_ref(torch::Tensor lg, torch::Tensor bias) {
  chk(lg, torch::kFloat32), chk(bias, torch::kFloat32);
  TORCH_CHECK(lg.size(1) == 512, "[M, 512]");
  const int M = int(lg.size(0));
  auto ids = torch::empty({M, 10}, lg.options().dtype(torch::kInt32));
  auto w = torch::empty({M, 10}, lg.options());
  n::moe_test_route_ref(lg.data_ptr<float>(), bias.data_ptr<float>(), M, ids.data_ptr<int>(), w.data_ptr<float>(), st());
  return {ids, w};
}
// z bf16 [M, 1536], ids int32 / w fp32 [M, 10] → part [M, 1536] (fp32 or bf16)
torch::Tensor experts(int64_t he, int64_t hs, torch::Tensor z, torch::Tensor ids, torch::Tensor w, bool dec, bool f32) {
  chk(z, torch::kBFloat16), chk(ids, torch::kInt32), chk(w, torch::kFloat32);
  const int M = int(z.size(0));
  TORCH_CHECK(z.size(1) == n::kMoeLatent && ids.size(0) == M && w.size(0) == M, "shapes");
  auto out = torch::empty({M, n::kMoeLatent}, z.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  auto* z_ = reinterpret_cast<const n::bf16*>(z.data_ptr());
  if (f32)
    n::moe_experts_f32(hp<n::MoeExperts>(he), hp<n::MoeScratch>(hs), z_, n::kMoeLatent, ids.data_ptr<int>(),
                       w.data_ptr<float>(), M, dec, out.data_ptr<float>(), n::kMoeLatent, st());
  else
    n::moe_experts(hp<n::MoeExperts>(he), hp<n::MoeScratch>(hs), z_, n::kMoeLatent, ids.data_ptr<int>(),
                   w.data_ptr<float>(), M, dec, reinterpret_cast<n::bf16*>(out.data_ptr()), n::kMoeLatent, st());
  return out;
}
// expert e's W' as the kernels decode it: w1 [1536, n] / w2 (down) [n, 1536] fp16
torch::Tensor wprime(int64_t he, int e, bool down) {
  const int64_t nh = n::moe_hidden(hp<n::MoeExperts>(he), e);
  const int64_t r = down ? nh : n::kMoeLatent, c = down ? n::kMoeLatent : nh;
  auto out = torch::empty({r, c}, torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA));
  n::moe_wprime(hp<n::MoeExperts>(he), e, down, reinterpret_cast<half*>(out.data_ptr()), st());
  return out;
}
// copies of the scratch after a call over M rows: info [4] (CPU), members [P], items [info[0], 4], xh [rows, 1536] (the
// first min(members, xr) rows: a dec call's every member), y [P, 1536] (bf16 under P4845 moe_y_bf16, else fp32)
std::vector<torch::Tensor> view(int64_t hs, int M) {
  const n::MoeView v = n::moe_view(hp<n::MoeScratch>(hs));
  const int64_t P = int64_t(M) * n::kMoeTopK;
  auto oi = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto blob = [&](const void* p, std::vector<int64_t> shape, torch::TensorOptions o) {
    return torch::from_blob(const_cast<void*>(p), shape, o).clone();
  };
  auto info = blob(v.info, {4}, oi).cpu();
  const int64_t ni = info[0].item<int>(), nm = info[2].item<int>();
  return {info,
          blob(v.members, {P}, oi),
          blob(v.items, {ni, 4}, oi),
          blob(v.xh, {std::min<int64_t>(nm, v.xr), n::kMoeLatent}, oi.dtype(torch::kFloat16)),
          blob(v.y, {P, n::kMoeLatent}, oi.dtype(v.ybf ? torch::kBFloat16 : torch::kFloat32))};
}
torch::Tensor latent_norm(torch::Tensor r, torch::Tensor w) {
  chk(r, torch::kBFloat16), chk(w, torch::kBFloat16);
  auto out = torch::empty_like(r);
  n::moe_latent_norm(reinterpret_cast<const n::bf16*>(r.data_ptr()), int(r.size(1)),
                     reinterpret_cast<const n::bf16*>(w.data_ptr()), int(r.size(0)),
                     reinterpret_cast<n::bf16*>(out.data_ptr()), int(out.size(1)), st());
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("experts_new", &experts_new);
  m.def("hidden", &hidden);
  m.def("experts_free", &experts_free);
  m.def("experts_bytes", &experts_bytes);
  m.def("expert_put", &expert_put);
  m.def("experts_vectors", &experts_vectors);
  m.def("experts_fitq", &experts_fitq);
  m.def("fitq_a8", [](bool on) { n::moe_fitq_a8(on); });
  m.def("scratch_new", &scratch_new);
  m.def("scratch_free", &scratch_free);
  m.def("scratch_bytes", &scratch_bytes);
  m.def("poison", &poison);
  m.def("route", &route);
  m.def("route_ref", &route_ref);
  m.def("experts", &experts);
  m.def("wprime", &wprime);
  m.def("view", &view);
  m.def("latent_norm", &latent_norm);
  m.def("stages", [](int mask) { n::moe_test_stages(mask); });
  m.def("patch", [](const std::string& name, bool on) { n::patch::set(name, on); });
}

// Test binding of kernels/glue relu2c and r1_apply (engine/tests/test_glue.py): one call on caller-owned tensors.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/glue/glue.h"

namespace {
namespace n = PLUS_NS;
// x [M, ≥ n] bf16 (row stride x.stride(0)) → y [M, ≥ n] (y.stride(0)); y may be x (in place)
void relu2c(torch::Tensor x, torch::Tensor y, int n) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda() && x.scalar_type() == torch::kBFloat16 &&
                  y.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 && y.stride(1) == 1 && x.size(0) == y.size(0),
              "x, y: cuda bf16 [M, ≥ n], unit last stride");
  n::relu2c(reinterpret_cast<const n::bf16*>(x.data_ptr()), x.stride(0), reinterpret_cast<n::bf16*>(y.data_ptr()),
            y.stride(0), int(x.size(0)), n, c10::cuda::getCurrentCUDAStream().stream());
}
float c() { return n::kRelu2C; }
// (the ablit sidecar's rank-1 correction) x [M, ≥ k] bf16, z [k] / q [n] fp32, y [M, ≥ n] bf16 in place
void r1_apply(torch::Tensor x, int k, torch::Tensor z, torch::Tensor q, double c, torch::Tensor y, int n) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda() && z.is_cuda() && q.is_cuda() && x.scalar_type() == torch::kBFloat16 &&
                  y.scalar_type() == torch::kBFloat16 && z.scalar_type() == torch::kFloat32 &&
                  q.scalar_type() == torch::kFloat32 && x.stride(1) == 1 && y.stride(1) == 1 && x.size(0) == y.size(0),
              "x, y: cuda bf16 [M, …] unit last stride; z, q: cuda fp32");
  n::r1_apply(reinterpret_cast<const n::bf16*>(x.data_ptr()), x.stride(0), k, z.data_ptr<float>(), q.data_ptr<float>(),
              float(c), reinterpret_cast<n::bf16*>(y.data_ptr()), y.stride(0), n, int(x.size(0)),
              c10::cuda::getCurrentCUDAStream().stream());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("relu2c", &relu2c);
  m.def("c", &c);
  m.def("r1_apply", &r1_apply);
}

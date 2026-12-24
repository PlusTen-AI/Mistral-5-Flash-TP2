// moe_k.cu — reference kernel for tests/test_moe.py (kernels/moe): the routing written plainly (a thread a row: 10 argmax
// rounds over the 512 keys l + bias (logit space), NaN → +inf, ties → the lower id; σ by Triton's lowering, the 16-slot
// tree sum, div.full · 3.16) — Mistral 5 Nano's k_route_ref with Flash's key.
#include <cuda_runtime.h>

#include "core/common.h"

namespace PLUS_NS {
namespace {
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float tl_sigmoid(float x) {
  float e;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(-x, 1.4426950408889634f)));
  return div_full(1.0f, __fadd_rn(1.0f, e));
}
__global__ void k_route_ref(const float* lg, const float* bias, int M, int* ids, float* w) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  float key[512];
  bool taken[512];
  for (int e = 0; e < 512; e++) {
    const float k = __fadd_rn(lg[size_t(row) * 512 + e], bias[e]);
    key[e] = k != k ? __int_as_float(0x7f800000) : k;
    taken[e] = false;
  }
  float a[16];
  for (int i = 0; i < 16; i++) a[i] = 0.f;
  int sel[10];
  for (int k = 0; k < 10; k++) {
    int b = -1;
    for (int e = 0; e < 512; e++)  // the larger key; equal keys: the first (lower id) stays; −0 below +0
      if (!taken[e] && (b < 0 || key[e] > key[b] ||
                        (key[e] == key[b] && __float_as_int(key[e]) == 0 && __float_as_int(key[b]) < 0)))
        b = e;
    taken[b] = true, sel[k] = b, a[k] = tl_sigmoid(lg[size_t(row) * 512 + b]);
  }
  for (int i = 0; i < 8; i++) a[i] = __fadd_rn(a[i], a[i + 8]);
  for (int i = 0; i < 4; i++) a[i] = __fadd_rn(a[i], a[i + 4]);
  for (int i = 0; i < 2; i++) a[i] = __fadd_rn(a[i], a[i + 2]);
  const float t = __fadd_rn(a[0], a[1]);
  for (int k = 0; k < 10; k++) {
    ids[size_t(row) * 10 + k] = sel[k];
    w[size_t(row) * 10 + k] = __fmul_rn(div_full(tl_sigmoid(lg[size_t(row) * 512 + sel[k]]), t), 3.16f);
  }
}
}  // namespace

void moe_test_route_ref(const float* lg, const float* bias, int M, int* ids, float* w, cudaStream_t s) {
  k_route_ref<<<cdiv(M, 64), 64, 0, s>>>(lg, bias, M, ids, w);
}

}  // namespace PLUS_NS

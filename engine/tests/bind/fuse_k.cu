// fuse_k.cu — tests/test_fuse.py's no-op kernels: what one launch costs inside a CUDA graph (plain, and as a
// programmatic dependent with P380's entry: launch_dependents, then wait).
#include <cuda_runtime.h>

#include "core/common.h"

namespace PLUS_NS {
namespace {
__global__ void k_noop() {}
__global__ void k_noop_pdl() {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
}  // namespace

void fuse_test_noop(bool pdl, cudaStream_t s) {
  if (!pdl) {
    k_noop<<<1, 32, 0, s>>>();
    return;
  }
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{dim3(1), dim3(32), 0, s, at, 1};
  cudaLaunchKernelEx(&cfg, k_noop_pdl);
}

}  // namespace PLUS_NS

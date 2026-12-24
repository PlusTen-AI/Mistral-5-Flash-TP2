// wres.cu — Mistral 5 Flash's build of the wide-residual library (common kernels/wres, contract wres.h): hidden 5632,
// three streams (params.json dim, residual.wide_residual.num_residuals). 5632 = 22 · 256 (the library's H rule: 704
// threads, 22 warps a row). Flash's linears take bf16 inputs (EXL3 A16): the library's MXFP8 read outputs stay unused.
#define PLUS_WRES_H 5632
#define PLUS_WRES_NS 3
#include "kernels/wres/wres_impl.cuh"

// tune_table.h — Mistral 5 Flash: P900 tune's table (core/tune.h), read by the build. The calls below are this model's
// bf16 kernels/linear calls a rank makes (TP2; P004 prefill tile, P115 / P165 decode warps) — the linears the pack keeps
// as stored. Every other linear is EXL3 (common kernels/exl3: its own shape rules, no family here); the routed experts
// (kernels/moe) have one schedule: no family. tools/tune.py measures the same-bit candidates on one GPU with random
// weights and writes the rows after its mark (edit the calls only) — none yet (the rule).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("gdp.db", lin, bf16, "80", 5632, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("dsa.ikw / mtp.ikw", lin, bf16, "136", 5632, bf16, "dec pf", none, 0)
PLUS_TUNE_CALL("moe.router / mtp.router", lin, bf16, "512", 5632, f32, "dec pf", none, 0)
// P1440 fitq_a8d (the A8 decode GEMM's pieces and pre-pass, kFitqA8) — its linears in a decode / verify step, the weights
// L2-resident as P350 leaves them (w); the latent up as its two halves' set (Σ 5632)
PLUS_TUNE_CALL("gdp.wo", fitq, fq5, "5632", 1280, bf16, "dec", w, 0)
PLUS_TUNE_CALL("moe.up", fitq, fq5, "5632", 1536, bf16, "dec", w, 0)
PLUS_TUNE_CALL("sh.w1", fitq, fq5, "3584", 5632, bf16, "dec", w, 0)
PLUS_TUNE_CALL("sh.w2", fitq, fq5, "5632", 3584, bf16, "dec", w, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)

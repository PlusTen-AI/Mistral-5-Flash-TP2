// moe_fqr.cuh — P4843 moe_fqr (12-31, results/runs/2026-12-30-m5f-pfarc/E): the FITQ A8 prompt chunks' routed experts
// as row-owner warps on decoded weights in shared memory. Included by moe.cu after k_fq8t (its namespace, ExpArgs, the
// token / member operand rows of k_rq8_t and k_fq8t's up, k_tiles' table, the fq8 / fq8t helpers).
//
// k_fq8t's tiles (item ≤ 128 rows × 128 columns, the launch's counter, P2985's window), int sums, T / total chains and
// epilogue operations, arranged so a tile's totals stay in registers and the weights are decoded once a tile by warps
// of their own (16 warps, 4 a sub-partition — warp w on w % 4):
//   consumers (warps 0 … 7) warp w owns row tile w of the item (16 rows × all 128 columns): per K128 block 64 MMAs (16
//            n8 blocks × 4 k32 steps), the A fragments by ldmatrix from the operand ring (the rows' 128 bytes, 144-B
//            row stride: conflict-free), the B fragments from the fragment ring (16 B a lane a step and n8 pair); T /
//            total of its 16 × 128 outputs in registers; the epilogue in registers (a row's 128 columns in a lane quad:
//            column 8j + 2t + e — H128's strides 1 (e) and 8 … 64 (j) in the lane, 2 and 4 by shuffles, in fwht128's
//            order; the xd bytes through a quad transpose into 16-B stores; the column constants from the tile's slot).
//            An item of r row tiles takes warps 0 … r − 1 (one a sub-partition while r ≤ 4); the others keep the
//            rings' turns
//   decoders (warps 8 … 11) warp p decodes pair p's 16 tiles of each block (FTile::frag8: the same values) from the
//            packed ring into the fragment ring — lane L's 4 words of a (k32 step, n8 pair) are consumer lane L's
//   producer (warp 12) k_fq8t's tile take one tile ahead (the tile, its rows' operand offsets, pairs and (up) S, the
//            rows' first blocks and the down's c values requested into L2; the column constants by a bulk copy into
//            the slot), then the column block's packed group rows by bulk copies (.shared::cta: the hardware copy)
//            through the packed ring, WST blocks ahead of the decoders
//   copiers (warps 13 … 15) each block's 128 bytes of the item's rows through the operand ring by cp.async (16-B
//            pieces, zeros for a row without a member — k_fq8t's copies), block kb + 3 requested into L2 (a per-lane
//            bulk copy takes its addresses through uniform registers: the warp's lanes one after another)
// Same int sums, the same T = fma(fl(acc), s, T) chains over a K1024 split's blocks and total = +0 + T, + T …, the same
// epilogue operations on the same values (v = fma(−c8, S, v), · f, H128, the act, H128, fp16, quant8 — or · σ kHad →
// y): same bits as k_fq8t (test_moe_fitq --ab moe_fqr=…).
// P4843 switches the up, P4844 the down (the up's xd rows are k_fq8t's bytes). 12-31 (results/runs/2026-12-30-m5f-pfarc/E):
// engine C–D step_prof 8,192-row chunk @0, one load: k_fq8t 2,715.3 → up 2,704.5 / down 2,692.2 / both 2,684.0 ms
// (logits bitwise), eager moe.experts 834 ms. Timing-only knockouts (unit, 8,192 skew): no MMAs −18 % (up) / −14 %
// (down), no fragment loads −3 %, no decode −3 / −5 %, no epilogue −17 / −29 % (the down sits ~1.14× its bytes:
// weights + xd + fp32 y); IMMA m16n8k32 s8: 16 cycles a sub-partition from 2 chains a warp (latency ~28).
namespace fqr {
constexpr int NCW = 8, NDW = 4, NTH = 512, WP = NCW + NDW;  // consumers, decoders, the producer (+ 3 copier warps)
constexpr int NPC = 96, NPI = 128 * 8 / NPC + 1;    // copier threads, a thread's 16-B operand pieces of a block (≤ 11)
constexpr int RC = 192, RD = 80, RP = 40;           // setmaxnreg: consumers, decoders, producer / copiers (16 × 128 at entry)
constexpr int GWD = fq8::GWD, R = kRowsF2;
constexpr int WROW = 4 * GWD * 4, W_ST = 4 * WROW;  // a k32 group row of the column block's 4 pairs (1,792 B); a block
constexpr int AS = 144, A_ST = R * AS;              // the operand ring: 128 rows of a block's 128 bytes (+ 16)
constexpr int B_ST = 4 * 8 * 32 * 16;               // a block's fragments: [k32 step 4][n8 pair 8][lane 32] × 16 B
constexpr int WST = 3, AST = 2, BST = 2;            // ring stages (K128 blocks): packed groups, operands, fragments
struct Slot {  // a tile handed from the producer to the consumers, decoders and the operand producer
  fq8::TQ q;
  int nv, pad[3];  // the tile's rows with an operand row (the operand ring's bytes a block: 128 nv)
  int ra[R];       // the rows' operand offsets in bytes (UP: the token row in xh's memory; else the member row in xd's), −1
  int pr[R];       // the rows' pairs (−1: none)
  float S[R];      // UP: the rows' token S (the down's: the consumers' tree)
  float cf[R];     // the column block's f (bulk copy)
  half c1[R];      // σ_out1 (up) | σ_out2 (down) (bulk copy)
  half c2[R];      // σ_in2 (up)
};
constexpr int O_W = AST * A_ST, O_B = O_W + WST * W_ST, O_SL = O_B + BST * B_ST, O_BAR = O_SL + 2 * int(sizeof(Slot));
constexpr int SMEM = O_BAR + (2 * (WST + AST + BST) + 4) * 8;
static_assert(sizeof(Slot) % 16 == 0 && offsetof(Slot, cf) % 16 == 0 && offsetof(Slot, c1) % 16 == 0 &&
                  offsetof(Slot, c2) % 16 == 0 && O_W % 128 == 0 && O_B % 128 == 0 && O_SL % 16 == 0 && O_BAR % 8 == 0 &&
                  SMEM <= kSmemBlock && (65536 / NTH) / 8 * 8 == 128 && 2 * RC + RD + RP <= 4 * 128 &&
                  NPI * NPC >= 128 * 8 && NTH == 32 * (WP + 1) + NPC && R == 16 * NCW && kLat == 12 * 128 && kD8C % 16 == 0 &&
                  kT8Row % 16 == 0 && kD8Row % 128 == 0 && AS % 16 == 0 && (AS / 4) % 32 == 4,
              "k_fqr layout");
// (M5F_MOE_PROF — a test build only, tests/prof_moe_fq8.py) phase cycles summed over a launch's CTAs into g_fqrp[UP]:
// consumers (active warps) 0 tile-queue wait, 1 main loop, 2 its operand / fragment waits, 3 epilogue, 4 tiles, 5
// blocks; 6 inactive warps' ring turns; decoders 7 packed waits, 8 fragment-slot waits, 9 busy, 10 blocks; producer
// 11 packed-slot waits, 12 tile-slot waits, 13 tile take; 14 CTA cycles, 15 CTAs; operand producer 16 operand-slot
// waits, 17 busy; consumers 18 the fragment waits alone (of 2: operand + fragment waits; m5f-pfE3's split);
// g_fqrn[UP][0 | 1][r − 1]: the main loop's cycles / tiles by the item's row tiles r
#ifdef M5F_MOE_PROF
// counters a warp in shared memory past SMEM (lane 0 adds to its own; flushed once at the warp's end): no registers
// held, no contended atomics
constexpr int PQ = 19, PSM = 16 * (PQ + 16) * 8;
static_assert(SMEM + PSM <= kSmemBlock, "k_fqr profiling counters");
#define FQRP(k, v) (lane == 0 ? (void)(pq_[k] += (unsigned long long)(v)) : (void)0)
#define FQRN(r, v) (lane == 0 ? (void)(pq_[fqr::PQ + (r)] += (unsigned long long)(v), pq_[fqr::PQ + 8 + (r)] += 1ull) : (void)0)
#define FQRFLUSH()                                                                                                      \
  do {                                                                                                                  \
    if (lane == 0) {                                                                                                    \
      for (int k_ = 0; k_ < fqr::PQ; ++k_)                                                                              \
        if (pq_[k_]) atomicAdd(&fqr::g_fqrp[UP][k_], pq_[k_]);                                                          \
      for (int k_ = 0; k_ < 8; ++k_)                                                                                    \
        if (pq_[fqr::PQ + 8 + k_])                                                                                      \
          atomicAdd(&fqr::g_fqrn[UP][0][k_], pq_[fqr::PQ + k_]), atomicAdd(&fqr::g_fqrn[UP][1][k_], pq_[fqr::PQ + 8 + k_]); \
    }                                                                                                                   \
  } while (0)
__device__ unsigned long long g_fqrp[2][PQ];
__device__ unsigned long long g_fqrn[2][2][8];
// (the same build) the int8 m16n8k32 IMMA rate: each warp NCH independent accumulators, `iters` rounds, register
// operands only; the warps' clock64 cycles summed into cyc
template <int NCH>
__global__ void __launch_bounds__(512, 1) k_immaprobe(int iters, int* out, unsigned long long* cyc) {
  const uint32_t x = threadIdx.x;
  const uint32_t a[4] = {x, x * 3u, x ^ 7u, 0x01010101u}, b[2] = {x * 5u, 0x02020202u};
  int c[NCH][4] = {};
  __syncthreads();
  const long long t0 = clock64();
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int i = 0; i < NCH; ++i) exl3::mma8(c[i], a, b);
  const long long t1 = clock64();
  int sum = 0;
#pragma unroll
  for (int i = 0; i < NCH; ++i) sum += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (sum == 0x12345) out[0] = sum;
  if ((x & 31) == 0) atomicAdd(cyc, (unsigned long long)(t1 - t0));
}
// the main loop's operand pattern: 4 chains, k32 step st's A quad, B pair st·4 + jj (16 distinct), per round 16 MMAs
__global__ void __launch_bounds__(512, 1) k_immaprobe2(int iters, int* out, unsigned long long* cyc) {
  const uint32_t x = threadIdx.x;
  uint32_t a[4][4], b[16][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k) a[i][k] = x * (3u + i) + k;
#pragma unroll
  for (int i = 0; i < 16; ++i) b[i][0] = x ^ (5u * i), b[i][1] = x + 7u * i;
  int c[4][4] = {};
  __syncthreads();
  const long long t0 = clock64();
  for (int it = 0; it < iters; ++it)
#pragma unroll
    for (int st = 0; st < 4; ++st)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) exl3::mma8(c[jj], a[st], b[st * 4 + jj]);
  const long long t1 = clock64();
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (sum == 0x12345) out[0] = sum;
  if ((x & 31) == 0) atomicAdd(cyc, (unsigned long long)(t1 - t0));
}
#endif
__device__ __forceinline__ void bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(bytes), "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
               : "memory");
}
__device__ __forceinline__ uint4 ldg16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float ldgf(const uint8_t* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ uint32_t ldgh2(const half* p) { return __ldg(reinterpret_cast<const unsigned int*>(p)); }
// H128 of the lane quad's rows: v[j][2r + e] = column 8j + 2t + e of row r (0: g, 1: g + 8) — fwht128's butterflies in
// its order: stride 1 (e), 2 and 4 (lanes t ^ 1, t ^ 2, one fma by ±1 as fwht16x8f: fl(lo + hi) / fl(lo − hi)), 8 …
// 64 (j); lo + hi, lo − hi — the same values as fwht128 on the row
__device__ __forceinline__ void fwht_q(float (&v)[16][4], int t) {
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int r = 0; r < 4; r += 2) {
      const float lo = v[j][r], hi = v[j][r + 1];
      v[j][r] = __fadd_rn(lo, hi), v[j][r + 1] = __fsub_rn(lo, hi);
    }
#pragma unroll
  for (int mk = 1; mk < 4; mk <<= 1) {
    const float sg = (t & mk) ? -1.0f : 1.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) v[j][e] = __fmaf_rn(v[j][e], sg, __shfl_xor_sync(0xffffffffu, v[j][e], mk));
  }
#pragma unroll
  for (int st = 1; st < 16; st <<= 1)
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if (!(j & st))
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float lo = v[j][e], hi = v[j + st][e];
          v[j][e] = __fadd_rn(lo, hi), v[j + st][e] = __fsub_rn(lo, hi);
        }
}
// a lane quad's 4 × 4 word transpose: afterwards lane t's A[t'] = lane t''s A[t] before (two xor rounds)
__device__ __forceinline__ void qx4(uint32_t (&A)[4], int t) {
#pragma unroll
  for (int b = 1; b <= 2; b <<= 1) {
    const bool hi = (t & b) != 0;
#pragma unroll
    for (int J = 0; J < 4; ++J) {
      if (J & b) continue;
      const uint32_t x = A[J], y = A[J ^ b];
      const uint32_t r = __shfl_xor_sync(0xffffffffu, hi ? x : y, b);
      A[J] = hi ? r : x;
      A[J ^ b] = hi ? y : r;
    }
  }
}
// k_q8's butterfly over a member row's c values (blocks past n_e +0) — k_fq8t's down S, the same tree
__device__ __forceinline__ float ctree(const uint8_t* row, int nkb) {
  float v[32];
  const float4* cp = reinterpret_cast<const float4*>(row + kD8C);
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    const float4 c4 = 4 * jj < nkb ? __ldg(cp + jj) : make_float4(0.f, 0.f, 0.f, 0.f);
    v[4 * jj] = c4.x, v[4 * jj + 1] = c4.y, v[4 * jj + 2] = c4.z, v[4 * jj + 3] = c4.w;
  }
#pragma unroll
  for (int jj = 0; jj < 32; ++jj)
    if (jj >= nkb) v[jj] = 0.f;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1)
#pragma unroll
    for (int i = 0; i < 32; i += 2 * d) v[i] = __fadd_rn(v[i], v[i + d]);
  return v[0];
}
// fmt_fitq quant8 on a row of the lane quad (32 values a lane: x[j][2r + e]): amax over the row, s, the bytes, Σa — the
// operations of quant8x16 (max and Σa exact in any order)
template <int RR>
__device__ __forceinline__ void quant_q(const float (&x)[16][4], int (&q)[16][2], float& s, int& sa) {
  float m = fabsf(x[0][2 * RR]);
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) m = fmaxf(m, fabsf(x[j][2 * RR + e]));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const float amax = fmaxf(m, 1e-8f), inv = __fdiv_rn(127.0f, amax);
  s = __fdiv_rn(amax, 127.0f);
  int t = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) q[j][e] = __float2int_rn(__fmul_rn(x[j][2 * RR + e], inv)), t += q[j][e];
  t += __shfl_xor_sync(0xffffffffu, t, 1);
  t += __shfl_xor_sync(0xffffffffu, t, 2);
  sa = t;
}
// a row's 128 bytes from the quad (q: column 8j + 2t + e) → lane t's bytes 16t … + 15 and 64 + 16t … + 15 (two 16-B
// stores whose quad covers 64 contiguous bytes each)
__device__ __forceinline__ void bytes_q(const int (&q)[16][2], int t, uint4& lo, uint4& hi) {
  uint32_t X[8];  // X[K] = bytes of columns 16K + 2t + {0, 1}, 16K + 8 + 2t + {0, 1}
#pragma unroll
  for (int K = 0; K < 8; ++K)
    X[K] = __byte_perm(__byte_perm(q[2 * K][0], q[2 * K][1], 0x0040), __byte_perm(q[2 * K + 1][0], q[2 * K + 1][1], 0x0040),
                       0x5410);
  uint32_t A[4] = {X[0], X[1], X[2], X[3]}, B[4] = {X[4], X[5], X[6], X[7]};
  qx4(A, t), qx4(B, t);  // A[t'] = lane t''s X[t]: columns 16t + 2t' + {0, 1}, 16t + 8 + 2t' + {0, 1}
  lo = make_uint4(__byte_perm(A[0], A[1], 0x5410), __byte_perm(A[2], A[3], 0x5410), __byte_perm(A[0], A[1], 0x7632),
                  __byte_perm(A[2], A[3], 0x7632));
  hi = make_uint4(__byte_perm(B[0], B[1], 0x5410), __byte_perm(B[2], B[3], 0x5410), __byte_perm(B[0], B[1], 0x7632),
                  __byte_perm(B[2], B[3], 0x7632));
}
// FTile<fq3p5>::frag8s on the 4 tiles of a group at once (word i of tile c = 2 kk + m at ws[4i + c], k_fq8t's group
// layout): the lane's words by 16-B shared loads (word i of the 4 tiles in one), its two steps of each tile — the same
// words, windows, nibble sums and fine fields as frag8 (its shuffles fetch these words from the lanes that hold them)
__device__ __forceinline__ void dec4(const uint32_t* ws, const fitq::FLane<kMoeFq3p5>& L, uint32_t (&c0)[4],
                                     uint32_t (&c1)[4]) {
  using C = fitq::Code<kMoeFq3p5>;
  static_assert(C::F == 2 && C::NIB == 2 && !C::kWide, "dec4: fq3p5's decode");
  const uint4 a0 = *reinterpret_cast<const uint4*>(ws + 4 * L.cw[0]), a1 = *reinterpret_cast<const uint4*>(ws + 4 * L.cw[1]);
  const uint4 a2 = *reinterpret_cast<const uint4*>(ws + 4 * L.cw[2]), a3 = *reinterpret_cast<const uint4*>(ws + 4 * L.cw[3]);
  const uint4 u0 = *reinterpret_cast<const uint4*>(ws + 4 * L.fw[0]), u2 = *reinterpret_cast<const uint4*>(ws + 4 * L.fw[2]);
  const uint32_t w0[4] = {a0.x, a0.y, a0.z, a0.w}, w1[4] = {a1.x, a1.y, a1.z, a1.w};
  const uint32_t w2[4] = {a2.x, a2.y, a2.z, a2.w}, w3[4] = {a3.x, a3.y, a3.z, a3.w};
  const uint32_t f0[4] = {u0.x, u0.y, u0.z, u0.w}, f2[4] = {u2.x, u2.y, u2.z, u2.w};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    c0[c] = fitq::step_qk<kMoeFq3p5>(fitq::window<kMoeFq3p5>(w0[c], w1[c], L.off), (f0[c] >> L.sh0) & L.m0, L.k0v, L.k1v);
    c1[c] = fitq::step_qk<kMoeFq3p5>(fitq::window<kMoeFq3p5>(w2[c], w3[c], L.off), (f2[c] >> L.sh0) & L.m0, L.k0v, L.k1v);
  }
}
__device__ __forceinline__ void ldsm4a(uint32_t (&a)[4], const unsigned char* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}
}  // namespace fqr

template <bool UP>
__global__ void __launch_bounds__(fqr::NTH, 1) k_fqr(const ExpArgs a, const int2 mr, const int* __restrict__ rw, int j,
                                                     const int* __restrict__ toff, const int* __restrict__ tl,
                                                     int* __restrict__ ctr) {
  using namespace fqr;
  using fq8::TQ;
  constexpr int K2 = kMoeFq3p5;
  extern __shared__ __align__(128) unsigned char smem[];
  Slot* sl = reinterpret_cast<Slot*>(smem + O_SL);
  uint64_t* wfull = reinterpret_cast<uint64_t*>(smem + O_BAR);
  uint64_t* wempty = wfull + WST;
  uint64_t* afull = wempty + WST;
  uint64_t* aempty = afull + AST;
  uint64_t* bfull = aempty + AST;
  uint64_t* bempty = bfull + BST;
  uint64_t* tfull = bempty + BST;
  uint64_t* tempty = tfull + 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t* src = reinterpret_cast<const uint8_t*>(UP ? a.xh : a.xd);
#ifdef M5F_MOE_PROF
  unsigned long long* pq_ = reinterpret_cast<unsigned long long*>(smem + SMEM) + warp * (PQ + 16);
  if (lane == 0)
    for (int k = 0; k < PQ + 16; ++k) pq_[k] = 0;
#endif
#if defined(M5F_MOE_PROF) || defined(M5F_FQR_KO)
  const int ko = a.pf;  // (test builds, timing only) 1 no MMAs, 2 no fragment loads, 3 no decode, 4 no epilogue, 5 no waits;
                        // (m5f-pfE4) 9 the consumers alone: no packed copies, decoders and copiers take tiles only, the
                        // consumers neither wait on nor release the rings (they read stale stages); 10 = 9 + the block's
                        // T = fma(fl(acc), s, T) as one int xor; 11 = 9 + no MMAs (1's xors); 12 = 9 + no fragment loads
#else
  constexpr int ko = 0;
#endif
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < WST; ++b) latent::mb_init(&wfull[b], 1), latent::mb_init(&wempty[b], NDW);
#pragma unroll
    for (int b = 0; b < AST; ++b) latent::mb_init(&afull[b], NPC), latent::mb_init(&aempty[b], NCW);
#pragma unroll
    for (int b = 0; b < BST; ++b) latent::mb_init(&bfull[b], NDW), latent::mb_init(&bempty[b], NCW);
#pragma unroll
    for (int s = 0; s < 2; ++s) latent::mb_init(&tfull[s], 1), latent::mb_init(&tempty[s], NCW + NDW + NPC / 32);
    latent::mb_fence_init();
  }
  __syncthreads();
  pdl_wait();
  // warps 12 … 15 (one warpgroup: the producer and the 3 copiers) — one setmaxnreg instruction for the whole warpgroup
  // (PTX .sync.aligned: every thread of the warpgroup the same instruction; REVIEW s26 item 4: it was two, one a role)
  if (warp >= WP) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
  if (warp == WP) {  // ================= tile + packed-group producer =================
    const int ni = a.info[0];
    const int i0 = rw ? rw[j] : 0, i1 = rw ? min(rw[j + 1] + 1, ni) : ni;
    const int t0 = UP ? toff[i0] : i0 * (kLat / 128), t1 = UP ? toff[i1] : i1 * (kLat / 128);
    int wi = 0;
    FQ8P(const long long pc0_ = clock64());
    for (int seq = 0;; ++seq) {
      const int s = seq & 1;
      FQ8P(const long long pt0_ = clock64());
      int k = 0;
      if (lane == 0) k = atomicAdd(ctr, 1);
      k = __shfl_sync(0xffffffffu, k, 0);
      TQ q;
      q.t = t0 + k < t1 ? t0 + k : -1;
      q.nb = 0, q.pad0 = 0, q.pad1 = 0;
      q.it = make_int4(0, 0, 0, 0);
      q.x = make_uint4(0u, 0u, 0u, 0u);
      if (q.t >= 0) {
        int i;
        if (UP) {
          const int v = tl[q.t];
          i = v & 0xffff, q.nb = v >> 16;
        } else {
          i = q.t / (kLat / 128), q.nb = q.t - i * (kLat / 128);
        }
        q.it = a.items[i];
        q.x = a.et[q.it.x];
        if (q.it.y + q.it.z <= mr.x || q.it.y >= mr.y) q.it.z = 0;  // (a window's end item outside the range)
      }
      // the rows' operand offsets, pairs, (up) S (lane: rows lane + 32 rr); their first blocks (the down: and c) into L2
      int ra[4], pr[4];
      float sv[4];
      int nv = 0;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int r = lane + 32 * rr;
        int m = r < q.it.z ? q.it.y + r : -1;
        if (m < mr.x || m >= mr.y) m = -1;
        pr[rr] = m >= 0 ? a.members[m] : -1;
        ra[rr] = m < 0 ? -1 : UP ? (pr[rr] / kTK) * kT8Row : (m - mr.x) * kD8Row;
        sv[rr] = 0.f;
        nv += __popc(__ballot_sync(0xffffffffu, ra[rr] >= 0));
        if (ra[rr] >= 0) {
          const uint8_t* rp = src + ra[rr];
          fq8t::l2pf(rp), fq8t::l2pf(rp + 128), fq8t::l2pf(rp + 256);
          if constexpr (UP) {
            fq8t::l2pf(rp + 383);
            sv[rr] = ldgf(rp + kT8SS);
          } else {
            fq8t::l2pf(rp + kD8C), fq8t::l2pf(rp + kD8C + 111);
          }
        }
      }
      FQ8P(const long long pt1_ = clock64());
      FQ8P(FQRP(13, pt1_ - pt0_));
      if (seq >= 2) latent::mb_wait(&tempty[s], ((seq >> 1) & 1) ^ 1);  // tile seq − 2 done by every reader
      FQ8P(FQRP(12, clock64() - pt1_));
      Slot& S_ = sl[s];
      if (lane == 0) S_.q = q, S_.nv = nv;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr)
        S_.ra[lane + 32 * rr] = ra[rr], S_.pr[lane + 32 * rr] = pr[rr], S_.S[lane + 32 * rr] = sv[rr];
      __syncwarp();
      if (lane == 0) {  // (release: the warp's slot stores) + the column constants by bulk copies into the slot
        const bool live = q.t >= 0 && q.it.z;
        const uint32_t cb = live ? (UP ? 1024u : 768u) : 0u;
        latent::mb_expect(&tfull[s], cb);
        if (live) {
          const size_t co = UP ? size_t(q.x.w) + size_t(q.nb) * 128 : size_t(q.it.x) * kLat + size_t(q.nb) * 128;
          bulk(S_.cf, (UP ? a.f1 : a.f2) + co, 512, &tfull[s]);
          bulk(S_.c1, (UP ? a.svh1 : a.svh2) + co, 256, &tfull[s]);
          if constexpr (UP) bulk(S_.c2, a.suh2 + co, 256, &tfull[s]);
        }
      }
      if (q.t < 0) break;
      if (!q.it.z) continue;
      if (lane == 0 && ko < 9) {  // the tile's blocks: 4 group rows of the column block's 4 pairs each (1,792 contiguous bytes)
        const int ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128;
        const uint32_t* wb = (UP ? a.w1 + q.x.x : a.w2 + q.x.y) + size_t(q.nb * 4) * GWD;
        const size_t ks = size_t((UP ? ne : kLat) / 32) * GWD;  // words of a group row
        for (int kb = 0; kb < nkb; ++kb, ++wi) {
          const int b = wi % WST;
          FQ8P(const long long pw0_ = clock64());
          if (wi >= WST) latent::mb_wait(&wempty[b], uint32_t((wi / WST - 1) & 1));
          FQ8P(FQRP(11, clock64() - pw0_));
          latent::mb_expect(&wfull[b], uint32_t(W_ST));
#pragma unroll
          for (int qq = 0; qq < 4; ++qq)
            bulk(smem + O_W + b * W_ST + qq * WROW, wb + size_t(4 * kb + qq) * ks, WROW, &wfull[b]);
        }
      }
      __syncwarp();
    }
#ifdef M5F_MOE_PROF
    FQRP(14, clock64() - pc0_), FQRP(15, 1);
    FQRFLUSH();
#endif
    return;
  }
  if (warp > WP) {  // ================= operand copiers (warps 13 … 15) =================
    const int pt = tid - 32 * (WP + 1);  // 0 … NPC − 1
    int ai = 0;
    for (int seq = 0;; ++seq) {
      const int s = seq & 1;
      latent::mb_wait(&tfull[s], (seq >> 1) & 1);
      const int qt = sl[s].q.t, qz = sl[s].q.it.z;
      const uint4 qx = sl[s].q.x;
      // this thread's 16-B pieces u = pt + NPC i of each block (row u / 8, piece u % 8) over the item's row tiles: the
      // rows' operand offsets once a tile (−2: no row tile there; −1: a row without a member — zeros)
      const int nrow = 16 * ((qz + 15) >> 4);
      int o[NPI];
#pragma unroll
      for (int i = 0; i < NPI; ++i) {
        const int r = (pt + NPC * i) >> 3;
        o[i] = r < nrow ? sl[s].ra[r] : -2;
      }
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&tempty[s]);
      if (qt < 0) break;
      if (!qz || ko >= 9) continue;
      const int nkb = (UP ? kLat : ent_n(qx)) / 128;
      for (int kb = 0; kb < nkb; ++kb, ++ai) {
        const int b = ai % AST;
        FQ8P(const long long a0_ = clock64());
        if (ai >= AST) latent::mb_wait(&aempty[b], uint32_t((ai / AST - 1) & 1));
        FQ8P(const long long a1_ = clock64());
        FQ8P(FQRP(16, a1_ - a0_));
        unsigned char* As = smem + b * A_ST;
#pragma unroll
        for (int i = 0; i < NPI; ++i) {
          const int u = pt + NPC * i, r = u >> 3, pc = (u & 7) * 16;
          if (o[i] != -2) {
            const uint8_t* g = src + (o[i] < 0 ? 0 : o[i] + kb * 128 + pc);
            cp16(As + r * AS + pc, g, o[i] >= 0);
            if (pc == 0 && o[i] >= 0 && kb + 3 < nkb) {  // block kb + 3 of the row into L2
              fq8t::l2pf(g + 3 * 128);
              if constexpr (UP) fq8t::l2pf(g + 3 * 128 + 127);
            }
          }
        }
        latent::cp_arrive(&afull[b]);  // (the thread's pieces land: one of the NPC arrivals)
        FQ8P(FQRP(17, clock64() - a1_));
      }
    }
    cp_wait<0>();
#ifdef M5F_MOE_PROF
    if (pt < 32) FQRFLUSH();  // (one copier warp's)
#endif
    return;
  }
  if (warp >= NCW) {  // ================= decoders =================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RD));
    const int p = warp - NCW;
    const fitq::FLane<K2> L(lane);
    int wi = 0, bi = 0;
    for (int seq = 0;; ++seq) {
      const int s = seq & 1;
      latent::mb_wait(&tfull[s], (seq >> 1) & 1);
      const int qt = sl[s].q.t, qz = sl[s].q.it.z;
      const uint4 qx = sl[s].q.x;
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&tempty[s]);
      if (qt < 0) break;
      if (!qz || ko >= 9) continue;
      const int nkb = (UP ? kLat : ent_n(qx)) / 128;
      for (int kb = 0; kb < nkb; ++kb, ++wi, ++bi) {
        const int wb = wi % WST, bb = bi % BST;
        FQ8P(const long long d0_ = clock64());
        latent::mb_wait(&wfull[wb], uint32_t((wi / WST) & 1));
        FQ8P(const long long d1_ = clock64());
        if (bi >= BST) latent::mb_wait(&bempty[bb], uint32_t((bi / BST - 1) & 1));
        FQ8P(const long long d2_ = clock64());
        FQ8P(FQRP(7, d1_ - d0_));
        FQ8P(FQRP(8, d2_ - d1_));
        const uint32_t* Ws = reinterpret_cast<const uint32_t*>(smem + O_W + wb * W_ST) + p * GWD;
        uint4* Bs = reinterpret_cast<uint4*>(smem + O_B + bb * B_ST) + 2 * p * 32 + lane;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
          // tiles c = 2 kk + m of group row qq: c0 = column 32p + 16m + g, c1 = + 8; k 32 qq + 16 kk + 4t … + 3 — the
          // MMA's b0 (kk 0) / b1 (kk 1) of n8 blocks 4p + 2m and + 1 at k32 step qq
          uint32_t c0[4], c1[4];
          if (ko == 3) {
#pragma unroll
            for (int c = 0; c < 4; ++c) c0[c] = c1[c] = uint32_t(lane * 0x01010101u);
          } else {
            fqr::dec4(Ws + qq * (WROW / 4), L, c0, c1);
          }
#pragma unroll
          for (int m = 0; m < 2; ++m) Bs[(qq * 8 + m) * 32] = make_uint4(c0[m], c0[2 + m], c1[m], c1[2 + m]);
        }
        __syncwarp();
        if (lane == 0) latent::mb_arrive(&wempty[wb]), latent::mb_arrive(&bfull[bb]);  // (release: the warp's reads / stores)
        FQ8P(FQRP(9, clock64() - d2_));
        FQ8P(FQRP(10, 1));
      }
    }
#ifdef M5F_MOE_PROF
    FQRFLUSH();
#endif
    return;
  }
  // ================= consumers =================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t = lane & 3;
  constexpr float c8 = fitq::c8<K2>();
  int cq;  // 1.5 · 2^23 (opaque: one register for the 4 c operands of a block's first MMA)
  asm volatile("mov.b32 %0, 0x4B400000;\n" : "=r"(cq));
  const int cqa[4] = {cq, cq, cq, cq};
  constexpr int so = UP ? kT8S : kD8S;
  uint8_t* d8 = reinterpret_cast<uint8_t*>(a.xd);
  // the lane's ldmatrix row of its row tile (rows lane & 15, k chunk lane >> 4) and its B slot
  const int aoff = (16 * warp + (lane & 15)) * AS + 16 * (lane >> 4);
  int ai = 0, bi = 0;
  for (int seq = 0;; ++seq) {
    const int s = seq & 1;
    FQ8P(const long long c0_ = clock64());
    latent::mb_wait(&tfull[s], (seq >> 1) & 1);
    FQ8P(FQRP(0, clock64() - c0_));
    const Slot& S_ = sl[s];
    const TQ q = S_.q;
    if (q.t < 0) {
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&tempty[s]);
      break;
    }
    const int4 it = q.it;
    const int nb = q.nb, ne = ent_n(q.x), nkb = (UP ? kLat : ne) / 128;
    if (16 * warp >= it.z) {  // no row tile of this item (or an empty item): the rings' turns only
      FQ8P(const long long i0_ = clock64());
      if (it.z && ko < 9)
        for (int kb = 0; kb < nkb; ++kb, ++ai, ++bi) {
          const int ab = ai % AST, bb = bi % BST;
          latent::mb_wait(&afull[ab], uint32_t((ai / AST) & 1));
          latent::mb_wait(&bfull[bb], uint32_t((bi / BST) & 1));
          __syncwarp();
          if (lane == 0) latent::mb_arrive(&aempty[ab]), latent::mb_arrive(&bempty[bb]);
        }
      FQ8P(FQRP(6, clock64() - i0_));
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&tempty[s]);
      continue;
    }
    FQ8P(const long long l0_ = clock64());
    const int rg = 16 * warp + g;
    const int ra0 = S_.ra[rg], ra1 = S_.ra[rg + 8];
    const bool v0 = ra0 >= 0, v1 = ra1 >= 0;
    const uint8_t* p0 = src + (v0 ? ra0 : 0);
    const uint8_t* p1 = src + (v1 ? ra1 : 0);
    // the rows' S (UP: the token's, from the slot; else k_q8's tree over the member row's c) — no member: 0 (not stored)
    float S0, S1;
    if constexpr (UP) {
      S0 = S_.S[rg], S1 = S_.S[rg + 8];
    } else {
      S0 = v0 ? ctree(p0, nkb) : 0.f;
      S1 = v1 ? ctree(p1, nkb) : 0.f;
    }
    float sa0 = v0 ? ldgf(p0 + so) : 0.f, sa1 = v1 ? ldgf(p1 + so) : 0.f;  // block 0's scales (no member: 0)
    float T[16][4], tot[16][4];
#pragma unroll
    for (int jj = 0; jj < 16; ++jj)
#pragma unroll
      for (int e = 0; e < 4; ++e) T[jj][e] = 0.f, tot[jj][e] = 0.f;
#pragma unroll 1
    for (int kb = 0; kb < nkb; ++kb, ++ai, ++bi) {
      float n0 = 0.f, n1 = 0.f;  // block kb + 1's scales under this block's MMAs
      if (kb + 1 < nkb) {
        if (v0) n0 = ldgf(p0 + so + 4 * (kb + 1));
        if (v1) n1 = ldgf(p1 + so + 4 * (kb + 1));
      }
      const int ab = ai % AST, bb = bi % BST;
      FQ8P(const long long w0_ = clock64());
      FQ8P(long long w1_ = w0_);
      if (ko != 5 && ko < 9) {
        latent::mb_wait(&afull[ab], uint32_t((ai / AST) & 1));
        FQ8P(w1_ = clock64());
        latent::mb_wait(&bfull[bb], uint32_t((bi / BST) & 1));
      }
      FQ8P(const long long w2_ = clock64());
      FQ8P(FQRP(2, w2_ - w0_));
      FQ8P(FQRP(18, w2_ - w1_));
      uint32_t af[4][4];  // k32 step st: rows g, g + 8 × k 32st + 4t … | + 16 (ldmatrix of the operand ring)
#pragma unroll
      for (int st = 0; st < 4; ++st) fqr::ldsm4a(af[st], smem + ab * A_ST + aoff + 32 * st);
      const uint4* Bs = reinterpret_cast<const uint4*>(smem + O_B + bb * B_ST) + lane;
#pragma unroll
      for (int jg = 0; jg < 4; ++jg) {  // n8 blocks 4 jg … 4 jg + 3
        int c[4][4];
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const bool kl = ko == 2 || ko == 12;
          const uint4 u0 = kl ? make_uint4(st, jg, lane, 1u) : Bs[(st * 8 + 2 * jg) * 32];
          const uint4 u1 = kl ? make_uint4(jg, st, lane, 2u) : Bs[(st * 8 + 2 * jg + 1) * 32];
          const uint32_t b0[2] = {u0.x, u0.y}, b1[2] = {u0.z, u0.w}, b2[2] = {u1.x, u1.y}, b3[2] = {u1.z, u1.w};
          if (ko == 1 || ko == 11) {
#pragma unroll
            for (int x = 0; x < 4; ++x)
              c[x][0] = int(b0[0] ^ af[st][0]), c[x][1] = int(b1[1] ^ af[st][1]), c[x][2] = int(b2[0]), c[x][3] = int(b3[1]);
          } else if (st == 0) {
            fq8t::mma8_c(c[0], af[0], b0, cqa), fq8t::mma8_c(c[1], af[0], b1, cqa);
            fq8t::mma8_c(c[2], af[0], b2, cqa), fq8t::mma8_c(c[3], af[0], b3, cqa);
          } else {
            exl3::mma8(c[0], af[st], b0), exl3::mma8(c[1], af[st], b1);
            exl3::mma8(c[2], af[st], b2), exl3::mma8(c[3], af[st], b3);
          }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {  // the block's int sums done: T = fma(fl(acc), s, T) (c = i2f22's bits)
          float(&Tj)[4] = T[4 * jg + jj];
          if (ko == 10) {
#pragma unroll
            for (int e = 0; e < 4; ++e) Tj[e] = __int_as_float(__float_as_int(Tj[e]) ^ c[jj][e]);
            continue;
          }
          Tj[0] = __fmaf_rn(__fsub_rn(__int_as_float(c[jj][0]), 12582912.0f), sa0, Tj[0]);
          Tj[1] = __fmaf_rn(__fsub_rn(__int_as_float(c[jj][1]), 12582912.0f), sa0, Tj[1]);
          Tj[2] = __fmaf_rn(__fsub_rn(__int_as_float(c[jj][2]), 12582912.0f), sa1, Tj[2]);
          Tj[3] = __fmaf_rn(__fsub_rn(__int_as_float(c[jj][3]), 12582912.0f), sa1, Tj[3]);
        }
      }
      __syncwarp();
      if (lane == 0 && ko < 9) latent::mb_arrive(&aempty[ab]), latent::mb_arrive(&bempty[bb]);
      if ((kb & 7) == 7 || kb + 1 == nkb) {  // a K1024 split ends: total += T (from +0), T = +0
#pragma unroll
        for (int jj = 0; jj < 16; ++jj)
#pragma unroll
          for (int e = 0; e < 4; ++e) tot[jj][e] = __fadd_rn(tot[jj][e], T[jj][e]), T[jj][e] = 0.f;
      }
      sa0 = n0, sa1 = n1;
    }
    FQ8P(const long long e0_ = clock64());
    FQ8P(FQRP(1, e0_ - l0_));
    FQ8P(FQRP(4, 1));
    FQ8P(FQRP(5, nkb));
    FQ8P(FQRN((it.z + 15) / 16 - 1, e0_ - l0_));
    // ---- epilogue (registers): v = fma(−c8, S, v) · f, H128, then (up) the act, H128, fp16, quant8 → xd; (down) · σ kHad
    // → y; the column constants from the slot (lane: columns 8j + 2t + e of the block)
    if (ko == 4) {
      __syncwarp();
      if (lane == 0) latent::mb_arrive(&tempty[s]);
      continue;
    }
#pragma unroll
    for (int jj = 0; jj < 16; ++jj) {
      const float2 f = *reinterpret_cast<const float2*>(S_.cf + 8 * jj + 2 * t);
      tot[jj][0] = __fmul_rn(__fmaf_rn(-c8, S0, tot[jj][0]), f.x);
      tot[jj][1] = __fmul_rn(__fmaf_rn(-c8, S0, tot[jj][1]), f.y);
      tot[jj][2] = __fmul_rn(__fmaf_rn(-c8, S1, tot[jj][2]), f.x);
      tot[jj][3] = __fmul_rn(__fmaf_rn(-c8, S1, tot[jj][3]), f.y);
    }
    fwht_q(tot, t);
    if constexpr (UP) {
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {  // σ_out1 (±kHad), σ_in2 (±1)
        const uint32_t h1 = *reinterpret_cast<const uint32_t*>(S_.c1 + 8 * jj + 2 * t);
        const uint32_t h2 = *reinterpret_cast<const uint32_t*>(S_.c2 + 8 * jj + 2 * t);
        const float k1a = fq8t::sgkf(h1 & 0xffffu), k1b = fq8t::sgkf(h1 >> 16);
        const float k2a = fq8t::sg1f(h2 & 0xffffu), k2b = fq8t::sg1f(h2 >> 16);
        tot[jj][0] = __fmul_rn(act_crelu2(__fmul_rn(tot[jj][0], k1a)), k2a);
        tot[jj][1] = __fmul_rn(act_crelu2(__fmul_rn(tot[jj][1], k1b)), k2b);
        tot[jj][2] = __fmul_rn(act_crelu2(__fmul_rn(tot[jj][2], k1a)), k2a);
        tot[jj][3] = __fmul_rn(act_crelu2(__fmul_rn(tot[jj][3], k1b)), k2b);
      }
      fwht_q(tot, t);
#pragma unroll
      for (int jj = 0; jj < 16; ++jj)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {  // fp16(v · 2^-3.5) — the A16 xd row's values (pack_h4)
          const float2 hf =
              __half22float2(__floats2half2_rn(__fmul_rn(tot[jj][e], kHad), __fmul_rn(tot[jj][e + 1], kHad)));
          tot[jj][e] = hf.x, tot[jj][e + 1] = hf.y;
        }
      // the down's operand rows (member m − mr.x of xd's memory): bytes, s, c = fma(s, Σa, +0) of block nb
      const int m0 = it.y + rg, m1 = m0 + 8;
      {
        int qb[16][2];
        float sc;
        int sa;
        quant_q<0>(tot, qb, sc, sa);
        uint4 lo, hi;
        bytes_q(qb, t, lo, hi);
        if (v0) {
          uint8_t* row = d8 + size_t(m0 - mr.x) * kD8Row;
          *reinterpret_cast<uint4*>(row + nb * 128 + 16 * t) = lo;
          *reinterpret_cast<uint4*>(row + nb * 128 + 64 + 16 * t) = hi;
          if (t == 0) {
            reinterpret_cast<float*>(row + kD8S)[nb] = sc;
            reinterpret_cast<float*>(row + kD8C)[nb] = __fmaf_rn(sc, float(sa), 0.f);
          }
        }
      }
      {
        int qb[16][2];
        float sc;
        int sa;
        quant_q<1>(tot, qb, sc, sa);
        uint4 lo, hi;
        bytes_q(qb, t, lo, hi);
        if (v1) {
          uint8_t* row = d8 + size_t(m1 - mr.x) * kD8Row;
          *reinterpret_cast<uint4*>(row + nb * 128 + 16 * t) = lo;
          *reinterpret_cast<uint4*>(row + nb * 128 + 64 + 16 * t) = hi;
          if (t == 0) {
            reinterpret_cast<float*>(row + kD8S)[nb] = sc;
            reinterpret_cast<float*>(row + kD8C)[nb] = __fmaf_rn(sc, float(sa), 0.f);
          }
        }
      }
    } else {
      const int pr0 = S_.pr[rg], pr1 = S_.pr[rg + 8];
      const YAt y0 = a.y + size_t(v0 ? pr0 : 0) * kLat + nb * 128 + 2 * t;
      const YAt y1 = a.y + size_t(v1 ? pr1 : 0) * kLat + nb * 128 + 2 * t;
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {  // σ_out2 (±kHad); y fp32 or P4845 bf16 (one rounding)
        const uint32_t h = *reinterpret_cast<const uint32_t*>(S_.c1 + 8 * jj + 2 * t);
        const float k1a = fq8t::sgkf(h & 0xffffu), k1b = fq8t::sgkf(h >> 16);
        if (v0) st2(y0 + 8 * jj, __fmul_rn(tot[jj][0], k1a), __fmul_rn(tot[jj][1], k1b));
        if (v1) st2(y1 + 8 * jj, __fmul_rn(tot[jj][2], k1a), __fmul_rn(tot[jj][3], k1b));
      }
    }
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&tempty[s]);  // (the slot read: its rows, constants)
    FQ8P(FQRP(3, clock64() - e0_));
  }
#ifdef M5F_MOE_PROF
  FQRFLUSH();
#endif
  pdl_trigger();
}

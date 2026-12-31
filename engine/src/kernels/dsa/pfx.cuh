// pfx.cuh — P2974 dsa_pfx: Mistral 5 Flash's sparse MQA prefill attention (32 query heads, Fp8x128f [K 256 | V 256]
// rows) as k_pfz: k_pf's arithmetic (kernels/latent/pf.cuh, the base) run two key tiles a round. Included by dsa.cu
// only (after kernels/latent/pf.cuh; internal linkage).
//
// The bits are k_pf's: per (row, head) the same compacted list in order, tiles of KT = 16 keys (the last one zero past
// its keys), the QK chains (four dims quarters × 4 k16 steps from +0, ((q0 + q1) + (q2 + q3)) · kScale), the online
// softmax (the tile's max, its ref, ex2 against it, the 4-lane sum tree), bf16(P)·V chains onto o·f, the end (pf_head,
// pf_out2) — each head's operations and their order. Only the schedule changes: a round = two tiles (a 32-row buffer:
// bulk copies, FP8 rows expanded in place by 4 warps, their rows' loads first), both tiles' QK chains issued together,
// one barrier, the two tiles' softmax on the two warp halves, one barrier, P·V of the two tiles in order; the groups on
// their own barriers (no turns). k_pf: a barrier pair and a tensor-core turn every 16 keys, 2 expanders a row at a time.
// Measured forms (m5fdev3, U3 rank 0; results/runs/2026-12-23-m5fdev/dev3.md) — kept: k_pfz; tried and slower or no gain:
// the groups without turns at 16 keys a round, 2 CTAs an SM (NB 2), k_pfr's raw rows for both groups in one CTA, the
// loader's list on the fly, cp.async pieces instead of bulk copies, a raw ring decoupled from the expanded tiles.
#pragma once

namespace PLUS_NS {
namespace latent {

namespace pfx {
constexpr int KT = 16, RB = 528;
template <int NE>
constexpr int threads() { return 32 * (8 + 1 + NE); }  // 8 consumer warps, the loader, NE expanders
// k_pfz's shared memory: NB buffers of two tiles (32 key rows: bf16 slots, the FP8 rows in their upper bytes)
template <class Pol, int NB>
struct SmemZ {
  bf16 k[NB][2 * KT][dec::row_stride<Pol>()];
  float s[2][2][4][16][KT + 4];  // [group][tile][dims quarter][head][key]
  bf16 p[2][2][16][KT + 8];      // [group][tile]
  float f[2][2][16], fin[2][16];
  int key[Pol::kKeyPad];
  int wcnt[16], nkey;
  int n[NB];
  uint64_t full[NB], empty[NB], ready[NB];
};

}  // namespace pfx

// grid M (a CTA a row), pfx::threads<NE>() threads. A buffer holds tiles 2ρ and 2ρ + 1 (32 rows); each consumer warp
// issues both tiles' QK chains together, one barrier, the online softmax of tile 2ρ on lanes 0 … 15 and of tile 2ρ + 1
// on lanes 16 … 31 (the second half computes tile 2ρ's state update itself from the same operands — the same operations,
// so the same values — then its own; the state is replicated in both halves), one barrier, then o·f + bf16(P)·V for tile
// 2ρ, then for tile 2ρ + 1. TURNS: the groups take turns on the tensor cores (QK of both tiles, P·V of both) as k_pf's.
// CTA (P4927 pf_bulk_cta): the loader's bulk copies with a .shared::cta destination (latent dev.cuh bulk_row_cta: the
// hardware copy, no driver routine) — the same bytes into the same slots on the same mbarrier: the same bits; the
// .shared::cluster form (CTA false) is linked as __cuda_syscall_cp_async_bulk_unicast on sm_121 and its first launch
// raises the context's per-thread stack limit (1.23 GiB of device memory a rank at the first prompt, every start)
template <class Pol, int NB, int NE, bool TURNS, bool CTA = false>
__global__ void __launch_bounds__(pfx::threads<NE>(), 1) k_pfz(typename Pol::Params P) {
  using namespace pfx;
  using E = typename Pol::Exp;
  constexpr int QQ = Pol::kQk / 4, KS = QQ / 16, kRS = dec::row_stride<Pol>(), NC = 8, kThr = threads<NE>();
  constexpr int VD = vdims<Pol>(), VO = voff<Pol>(), VW = VD / 4, NJ = VD / 32, NJJ = VW / 16, OFF = kRS * 2 - RB;
  constexpr int K2 = 2 * KT;
  static_assert(check_shape<Pol>() && groups<Pol>() == 2 && Pol::kFp8 && !Kinds2<Pol>::value &&
                    Pol::kRowBytes == RB && row_bytes_max<Pol>() == RB,
                "k_pfz: two 16-head groups over Fp8x128f rows");
  extern __shared__ __align__(128) uint8_t smraw[];
  SmemZ<Pol, NB>& S = *reinterpret_cast<SmemZ<Pol, NB>*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r = blockIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], 1), mb_init(&S.empty[b], NC), mb_init(&S.ready[b], 32 * NE);
    mb_fence_init();
  }
  pdl_wait();
  const typename Pol::Row rw = Pol::row(P, r);
  const int grp = (warp >> 2) & 1, wg = warp & 3, kq = wg, hb = 16 * grp;
  uint32_t qb[2][KS][2];
  if (warp < NC) {
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      const bf16* q0 = Pol::q(P, r, hb + g + 8 * nt) + QQ * kq + 2 * t;
#pragma unroll
      for (int kk = 0; kk < KS; kk++)
        qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk)),
        qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk + 8));
    }
  }
  {  // k_pf's compaction (all threads; each ≤ 8 consecutive entries, in list order)
    constexpr int KE = 8;
    static_assert((Pol::kMaxList + kThr - 1) / kThr <= KE, "list entries a thread");
    const int w = Pol::width(P, rw);
    const int ept = (w + kThr - 1) / kThr, e0 = tid * ept;
    int c[KE], cnt = 0;
#pragma unroll
    for (int k = 0; k < KE; k++) {
      const int i = e0 + k;
      c[k] = -1;
      if (k < ept && i < w) c[k] = Pol::pf_code(P, rw, r, i);
      cnt += c[k] >= 0;
    }
    int inc = cnt;
#pragma unroll
    for (int x = 1; x < 32; x <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, x);
      if (lane >= x) inc += v;
    }
    if (lane == 31) S.wcnt[warp] = inc;
    __syncthreads();
    int pre = inc - cnt;
    for (int w2 = 0; w2 < warp; w2++) pre += S.wcnt[w2];
#pragma unroll
    for (int k = 0; k < KE; k++)
      if (c[k] >= 0) S.key[pre++] = c[k];
    if (tid == kThr - 1) S.nkey = pre;
  }
  __syncthreads();

  if (warp == NC) {  // the loader: round ρ (32 rows) → buffer ρ % NB after the consumers released round ρ − NB
    const uint64_t pol = pol_last();
    const int nk = S.nkey;
    for (int ti = 0;; ti++) {
      const int n = max(0, min(K2, nk - ti * K2)), b = ti % NB;
      if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
      if (n > 0 && n < K2) {  // the row's last round: rows n … 31 zero (a tile's rows past its keys read as 0)
        for (int i = lane; i < (K2 - n) * (row_vals<Pol>() / 8); i += 32) {
          const int kk = n + i / (row_vals<Pol>() / 8), part = i % (row_vals<Pol>() / 8);
          *reinterpret_cast<uint4*>(&S.k[b][kk][part * 8]) = make_uint4(0, 0, 0, 0);
        }
        fence_async_smem();
      }
      __syncwarp();
      const int code = lane < n ? S.key[ti * K2 + lane] : -1;
      if (lane == 0) {
        S.n[b] = n;
        mb_expect(&S.full[b], uint32_t(n) * RB);
      }
      __syncwarp();
      if (lane < n) {
        if constexpr (CTA)
          bulk_row_cta<RB>(reinterpret_cast<uint8_t*>(&S.k[b][lane][0]) + OFF, Pol::key(P, rw, code), &S.full[b], pol);
        else
          bulk_row<RB>(reinterpret_cast<uint8_t*>(&S.k[b][lane][0]) + OFF, Pol::key(P, rw, code), &S.full[b], pol);
      }
      if (n == 0) return;
    }
  }
  if (warp > NC) {  // expanders: rows e, e + NE, … of each round, the rows' loads first, then ready[b]
    const int e = warp - NC - 1;
    constexpr int RM = (K2 + NE - 1) / NE;
    for (int ti = 0;; ti++) {
      const int b = ti % NB;
      mb_wait(&S.full[b], (ti / NB) & 1);
      const int n = S.n[b];
      uint4 xs[RM];
      float ss[RM];
#pragma unroll
      for (int j = 0; j < RM; j++) {
        const int kk = e + NE * j;
        if (kk < n) {
          const uint8_t* b8 = reinterpret_cast<const uint8_t*>(&S.k[b][kk][0]);
          xs[j] = *reinterpret_cast<const uint4*>(b8 + OFF + 16 * lane);
          ss[j] = reinterpret_cast<const float*>(b8 + OFF + 512)[lane >> 3];
        }
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < RM; j++) {
        const int kk = e + NE * j;
        if (kk < n) {
          uint8_t* b8 = reinterpret_cast<uint8_t*>(&S.k[b][kk][0]);
          *reinterpret_cast<uint4*>(b8 + 32 * lane) = kf::deq8_fp8(make_uint2(xs[j].x, xs[j].y), ss[j]);
          *reinterpret_cast<uint4*>(b8 + 32 * lane + 16) = kf::deq8_fp8(make_uint2(xs[j].z, xs[j].w), ss[j]);
        }
      }
      __syncwarp();
      mb_arrive(&S.ready[b]);
      if (n == 0) return;
    }
  }

  // consumers
  float o[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const int half = lane >> 4, l16 = lane & 15;
  const int sh = 4 * wg + ((l16 >> 2) & 3), kg = l16 & 3;  // softmax: head sh, keys 4·kg … of tile 2ρ + half
  float m = -INFINITY, l = 0.f, rp = -INFINITY;               // the head's state (both halves)
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;
  if constexpr (TURNS)
    if (grp == 1) bar_arrive(1, 256);
  for (int ti = 0;; ti++) {
    const int b = ti % NB;
    if constexpr (TURNS) bar_sync(bt, 256);
    mb_wait(&S.ready[b], (ti / NB) & 1);
    const int n2 = S.n[b];
    if (n2 == 0) {
      if constexpr (TURNS)
        if (grp == 0) bar_arrive(bo, 256);
      break;
    }
    const int na = min(KT, n2), nb = n2 - na;  // keys of tile 2ρ, of tile 2ρ + 1 (0: none)
    {  // Sᵀ partials of both tiles (dims QQ·kq …): four chains in flight
      float acc[2][2][4];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int nt = 0; nt < 2; nt++) acc[u][nt][0] = acc[u][nt][1] = acc[u][nt][2] = acc[u][nt][3] = 0.f;
      const bf16* kr0 = &S.k[b][lane & 15][QQ * kq + (lane >> 4) * 8];
      const bf16* kr1 = &S.k[b][KT + (lane & 15)][QQ * kq + (lane >> 4) * 8];
      const bool two = nb > 0;
#pragma unroll
      for (int kk = 0; kk < KS; kk++) {
        uint32_t a0[4], a1[4];
        ldsm_x4(a0[0], a0[1], a0[2], a0[3], kr0 + 16 * kk);
        mma_bf16(acc[0][0], a0[0], a0[1], a0[2], a0[3], qb[0][kk][0], qb[0][kk][1]);
        mma_bf16(acc[0][1], a0[0], a0[1], a0[2], a0[3], qb[1][kk][0], qb[1][kk][1]);
        if (two) {
          ldsm_x4(a1[0], a1[1], a1[2], a1[3], kr1 + 16 * kk);
          mma_bf16(acc[1][0], a1[0], a1[1], a1[2], a1[3], qb[0][kk][0], qb[0][kk][1]);
          mma_bf16(acc[1][1], a1[0], a1[1], a1[2], a1[3], qb[1][kk][0], qb[1][kk][1]);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; u++) {
        if (u == 1 && !two) break;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
          const int hh = 8 * nt + 2 * t;
          S.s[grp][u][kq][hh][g] = acc[u][nt][0], S.s[grp][u][kq][hh + 1][g] = acc[u][nt][1];
          S.s[grp][u][kq][hh][g + 8] = acc[u][nt][2], S.s[grp][u][kq][hh + 1][g + 8] = acc[u][nt][3];
        }
      }
    }
    if constexpr (TURNS) bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // online softmax: half 0 tile 2ρ, half 1 tile 2ρ + 1 (k_pf's per-tile operations)
      const int nn = half ? nb : na;
      float sc[4];
      {
        const float4 a0 = *reinterpret_cast<const float4*>(&S.s[grp][half][0][sh][4 * kg]);
        const float4 a1 = *reinterpret_cast<const float4*>(&S.s[grp][half][1][sh][4 * kg]);
        const float4 a2 = *reinterpret_cast<const float4*>(&S.s[grp][half][2][sh][4 * kg]);
        const float4 a3 = *reinterpret_cast<const float4*>(&S.s[grp][half][3][sh][4 * kg]);
        const float x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
        const float x2[4] = {a2.x, a2.y, a2.z, a2.w}, x3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
          sc[i] = 4 * kg + i < nn ? __fmul_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), __fadd_rn(x2[i], x3[i])), Pol::kScale)
                                  : -INFINITY;
      }
      float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
      const float mta = __shfl_xor_sync(0xffffffffu, mt, 16);  // half 1: tile 2ρ's max
      // tile 2ρ's update (half 0 for its P; half 1 recomputes the state it leaves: the same operations)
      const float mt0 = half ? mta : mt;
      const float mn0 = fmaxf(m, mt0), ref0 = __fsub_rn(m, mt0) > 64.f ? mn0 : mt0;
      const float up0 = E::ex(__fsub_rn(rp, ref0)), dn0 = E::ex(__fsub_rn(ref0, mn0)), fac0 = E::ex(__fsub_rn(m, mn0));
      // this half's tile: its reference state is the incoming one (half 0) or tile 2ρ's (half 1)
      const float mi = half ? mn0 : m, rpi = half ? ref0 : rp;
      const float mn = fmaxf(mi, mt), ref = __fsub_rn(mi, mt) > 64.f ? mn : mt;
      float p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = E::ex(__fsub_rn(sc[i], ref));
      float sum = __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      const float suma = __shfl_xor_sync(0xffffffffu, sum, 16);  // half 1: tile 2ρ's sum
      const float l0 = __fadd_rn(__fmul_rn(l, fac0), __fmul_rn(half ? suma : sum, dn0));  // after tile 2ρ
      float up = half ? E::ex(__fsub_rn(rpi, ref)) : up0;
      if (half && nb > 0) {  // after tile 2ρ + 1
        const float dn1 = E::ex(__fsub_rn(ref, mn)), fac1 = E::ex(__fsub_rn(mi, mn));
        l = __fadd_rn(__fmul_rn(l0, fac1), __fmul_rn(sum, dn1));
        m = mn, rp = ref;
      } else {
        l = l0, m = mn0, rp = ref0;
      }
      // both halves leave the round with the state after its last tile (half 1's when tile 2ρ + 1 has keys)
      const float ml = __shfl_xor_sync(0xffffffffu, m, 16), ll = __shfl_xor_sync(0xffffffffu, l, 16),
                  rl = __shfl_xor_sync(0xffffffffu, rp, 16);
      if (!half && nb > 0) m = ml, l = ll, rp = rl;
      if (!half || nb > 0) {
        *reinterpret_cast<uint2*>(&S.p[grp][half][sh][4 * kg]) = make_uint2(pack2(p[0], p[1]), pack2(p[2], p[3]));
        if (kg == 0) S.f[grp][half][sh] = up;
      }
    }
    if constexpr (TURNS) bar_sync(bt, 256);
    else bar_sync(bg, 128);
#pragma unroll
    for (int u = 0; u < 2; u++) {  // o = o·f + bf16(P)·V, tile 2ρ then tile 2ρ + 1
      if (u == 1 && nb == 0) break;
      const float f0 = S.f[grp][u][g], f1 = S.f[grp][u][g + 8];
#pragma unroll
      for (int j = 0; j < NJ; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[4];
      ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][u][lane & 15][(lane >> 4) * 8]);
      const bf16* vr = &S.k[b][KT * u + (lane & 15)][VO + VW * wg + (lane >> 4) * 8];
      uint32_t v[3][4];
      ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
      ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
#pragma unroll
      for (int jj = 0; jj < NJJ; jj++) {
        if (jj + 2 < NJJ) {
          uint32_t* vn = v[(jj + 2) % 3];
          ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (jj + 2));
        }
        const uint32_t* vc = v[jj % 3];
        mma_bf16(o[2 * jj], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
        mma_bf16(o[2 * jj + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
      }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(&S.empty[b]);
    if constexpr (TURNS) bar_arrive(bo, 256);
  }

  if (lane < 16 && kg == 0) S.fin[grp][sh] = Pol::pf_head(P, r, grp, sh, m, l, rp);
  bar_sync(bg, 128);
  const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
#pragma unroll
  for (int j = 0; j < NJ; j++) {
    const int d = VW * wg + 8 * j + 2 * t;
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float c = hf ? c1 : c0;
      Pol::pf_out2(P, r, grp, g + 8 * hf, d, __fmul_rn(o[j][2 * hf], c), __fmul_rn(o[j][2 * hf + 1], c));
    }
  }
}

}  // namespace latent
}  // namespace PLUS_NS

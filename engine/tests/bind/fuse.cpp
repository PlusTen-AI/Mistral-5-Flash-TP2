// Test binding of tests/test_fuse.py (P4900 moe_route_plan, P4901 moe_router_pair, and the verify step's small kernels'
// cost in a CUDA graph): launch-only calls on caller-owned tensors (no allocation, no memset, the current stream — so a
// Python loop of them can be captured into one graph), the MoE routing / plan (kernels/moe), the router's halves
// (kernels/linear: lin_make, one Lin, the P114 pair, the copies into RL), the DSA chain (kernels/dsa), the latent norm,
// relu2c (kernels/glue) and a no-op kernel (tests/bind/fuse_k.cu).
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/dsa/dsa.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace PLUS_NS {
void moe_test_route_ref(const float* lg, const float* bias, int M, int* ids, float* w, cudaStream_t s);
void fuse_test_noop(bool pdl, cudaStream_t s);
}  // namespace PLUS_NS

namespace {
namespace n = PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* hp(int64_t h) { return reinterpret_cast<T*>(h); }
const n::bf16* bp(const torch::Tensor& t) { return reinterpret_cast<const n::bf16*>(t.data_ptr()); }
n::bf16* bw(const torch::Tensor& t) { return reinterpret_cast<n::bf16*>(t.data_ptr()); }
const float* fp(const torch::Tensor& t) { return t.data_ptr<float>(); }
float* fw(const torch::Tensor& t) { return t.data_ptr<float>(); }
int* ip(const torch::Tensor& t) { return t.data_ptr<int>(); }

// ---- no-op ----------------------------------------------------------------------------------------------------------
void noop(bool pdl) { n::fuse_test_noop(pdl, st()); }

// ---- kernels/linear (the router's halves) -----------------------------------------------------------------------------
std::vector<n::Lin> g_lin;
// w uint8 cpu [rows, k·2] (bf16 bytes); split 0: the shape's; pack12 linear.h kPack12*
int lin_make(torch::Tensor w, int k, int split, int pack12) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2 && w.size(1) == 2 * k);
  w = w.contiguous();
  g_lin.push_back(n::lin_make(n::WMat::BF16, int(w.size(0)), k, w.data_ptr<uint8_t>(), nullptr, split, pack12));
  return int(g_lin.size()) - 1;
}
std::vector<int64_t> lin_info(int h) {
  const n::Lin& L = g_lin.at(h);
  return {L.n, L.k, L.split, L.npad, L.w ? 1 : 0, L.pk ? 1 : 0};
}
void lin_set_dec12(int h, bool on) { g_lin.at(h).dec12 = on; }
void lin_f32(int h, torch::Tensor x, torch::Tensor y, int M) { n::lin_forward_f32(g_lin.at(h), bp(x), fw(y), M, st()); }
void lin_pair(int a, int b, torch::Tensor x, torch::Tensor ya, torch::Tensor yb, int M) {
  n::lin_forward_f32_pair(g_lin.at(a), g_lin.at(b), bp(x), fw(ya), fw(yb), M, st());
}
void lin_free_all() {
  for (auto& L : g_lin) n::lin_free(L);
  g_lin.clear();
}
// cudaMemcpy2DAsync device → device (bytes): the step's copy of a router half into RL (model/layer.cc)
void copy2d(torch::Tensor dst, int64_t dpitch, torch::Tensor src, int64_t spitch, int64_t width, int64_t rows) {
  C10_CUDA_CHECK(cudaMemcpy2DAsync(dst.data_ptr(), dpitch, src.data_ptr(), spitch, width, rows, cudaMemcpyDeviceToDevice,
                                   st()));
}

// ---- kernels/moe --------------------------------------------------------------------------------------------------------
int64_t experts_new(torch::Tensor k1, torch::Tensor k2, torch::Tensor nh) {
  TORCH_CHECK(k1.numel() == 512 && k2.numel() == 512 && nh.numel() == 512);
  return reinterpret_cast<int64_t>(n::moe_alloc(k1.data_ptr<int>(), k2.data_ptr<int>(), nh.data_ptr<int>()));
}
void experts_free(int64_t h) { n::moe_free(hp<n::MoeExperts>(h)); }
// expert e's rank slices (CUDA int16): t1 [96, n/16, 8·k2_w1], t2 [n/16, 96, 8·k2_w2] → its packed groups
void expert_put(int64_t h, int e, torch::Tensor t1, torch::Tensor t2) {
  n::moe_pack_expert(hp<n::MoeExperts>(h), e, t1.data_ptr<int16_t>(), t2.data_ptr<int16_t>(), st());
}
// fp16 (CPU or CUDA): suh1 / svh2 [512, 1536], svh1 / suh2 every expert's n back to back
void experts_vectors(int64_t h, torch::Tensor suh1, torch::Tensor svh1, torch::Tensor suh2, torch::Tensor svh2) {
  cudaStreamSynchronize(st());
  auto hv = [](const torch::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr()); };
  n::moe_set_vectors(hp<n::MoeExperts>(h), hv(suh1), hv(svh1), hv(suh2), hv(svh2));
}
int64_t scratch_new(int rows) { return reinterpret_cast<int64_t>(n::moe_scratch(rows)); }
void scratch_free(int64_t h) { n::moe_scratch_free(hp<n::MoeScratch>(h)); }
void stages(int mask) { n::moe_test_stages(mask); }
void route(torch::Tensor lg, int ld, torch::Tensor bias, int M, torch::Tensor ids, torch::Tensor w) {
  n::moe_route(fp(lg), ld, fp(bias), M, ip(ids), fw(w), st());
}
void route_ref(torch::Tensor lg, torch::Tensor bias, int M, torch::Tensor ids, torch::Tensor w) {
  n::moe_test_route_ref(fp(lg), fp(bias), M, ip(ids), fw(w), st());
}
void route_h(torch::Tensor lo, torch::Tensor hi, int ldh, torch::Tensor bias, int M, torch::Tensor ids, torch::Tensor w) {
  n::moe_route_h(fp(lo), fp(hi), ldh, fp(bias), M, ip(ids), fw(w), st());
}
// hi: an empty tensor → logits whole in lo
void route_plan(torch::Tensor lo, torch::Tensor hi, int ld, torch::Tensor bias, int M, torch::Tensor ids,
                torch::Tensor w, int64_t hs) {
  n::moe_route_plan(fp(lo), hi.numel() ? fp(hi) : nullptr, ld, fp(bias), M, ip(ids), fw(w), hp<n::MoeScratch>(hs), st());
}
// moe_experts (dec kind, bf16 out) as the step calls it — with stages(1): the plan alone
void experts(int64_t he, int64_t hs, torch::Tensor z, torch::Tensor ids, torch::Tensor w, int M, torch::Tensor part,
             bool planned) {
  n::moe_experts(hp<n::MoeExperts>(he), hp<n::MoeScratch>(hs), bp(z), int(z.size(1)), ip(ids), fp(w), M, true, bw(part),
                 int(part.size(1)), st(), planned);
}
// the scratch's plan after a call over M rows: info [4] (cpu), members [10 M], items [info[0], 4] (copies)
std::vector<torch::Tensor> plan_view(int64_t hs, int M) {
  const n::MoeView v = n::moe_view(hp<n::MoeScratch>(hs));
  auto oi = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto blob = [&](const void* p, std::vector<int64_t> shape) {
    return torch::from_blob(const_cast<void*>(p), shape, oi).clone();
  };
  auto info = blob(v.info, {4}).cpu();
  return {info, blob(v.members, {int64_t(M) * n::kMoeTopK}), blob(v.items, {info[0].item<int>(), 4})};
}
void latent_norm(torch::Tensor r, torch::Tensor w, torch::Tensor out, int M) {
  n::moe_latent_norm(bp(r), int(r.size(1)), bp(w), M, bw(out), int(out.size(1)), st());
}

// ---- kernels/glue -------------------------------------------------------------------------------------------------------
void relu2c(torch::Tensor x, torch::Tensor y, int ncol, int M) {
  n::relu2c(bp(x), x.stride(0), bw(y), y.stride(0), M, ncol, st());
}

// ---- kernels/dsa (decode / verify kind) --------------------------------------------------------------------------------
n::DsaKv kv_of(torch::Tensor kv, long slot_rows, int rank, int nrank) {
  n::DsaKv c;
  c.kv = kv.data_ptr<uint8_t>(), c.slot_rows = slot_rows, c.rank = rank, c.nrank = nrank;
  return c;
}
n::DsaKeys keys_of(torch::Tensor keys, long slot_blocks, int rank, int nrank) {
  n::DsaKeys c;
  c.keys = keys.data_ptr<uint8_t>(), c.slot_blocks = slot_blocks, c.rank = rank, c.nrank = nrank;
  return c;
}
void qnorm(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor y, int M) {
  n::dsa_qnorm(bp(x), x.stride(0), {bp(w), bp(b)}, M, bw(y), y.stride(0), st());
}
void kv_store(torch::Tensor k, torch::Tensor v, torch::Tensor slot, torch::Tensor pos, torch::Tensor kv, long slot_rows,
              int rank, int nrank, int M) {
  n::dsa_kv_store(bp(k), k.stride(0), bp(v), v.stride(0), ip(slot), ip(pos), M, kv_of(kv, slot_rows, rank, nrank), st());
}
void kstore(torch::Tensor ik, torch::Tensor w, torch::Tensor b, torch::Tensor slot, torch::Tensor pos, torch::Tensor keys,
            long slot_blocks, int rank, int nrank, int M) {
  n::idx_kstore(bp(ik), ik.stride(0), {bp(w), bp(b)}, ip(slot), ip(pos), M, keys_of(keys, slot_blocks, rank, nrank), st());
}
void query(torch::Tensor iq, torch::Tensor w, torch::Tensor q8, torch::Tensor wq, int M) {
  n::idx_query(bp(iq), iq.stride(0), bp(w), w.stride(0), M, q8.data_ptr<uint8_t>(), fw(wq), st());
}
long sel_ws_bytes(int rows, int max_pos, int nrank) { return long(n::idx_ws_bytes(rows, max_pos, nrank, false)); }
void sel_lists(torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int M, int max_pos, torch::Tensor keys,
            long slot_blocks, int rank, int nrank, torch::Tensor ws, torch::Tensor cand) {
  n::idx_select(q8.data_ptr<uint8_t>(), fp(wq), (const n::DsaSeq*)seqs.data_ptr(), int(seqs.size(0)), M, max_pos, false,
                keys_of(keys, slot_blocks, rank, nrank), (n::DsaCand*)cand.data_ptr(), ws.data_ptr(),
                size_t(ws.numel()), st());
}
void merge(torch::Tensor cand, int nrank, torch::Tensor seqs, int M, torch::Tensor idx, torch::Tensor cnt) {
  n::idx_merge((const n::DsaCand*)cand.data_ptr(), nrank, (const n::DsaSeq*)seqs.data_ptr(), int(seqs.size(0)), M, ip(idx),
               ip(cnt), st());
}
long attn_ws_bytes() { return long(n::dsa_ws_bytes()); }
// the position split's partial (fp32) + lse of this rank's tokens
void attn(torch::Tensor q, torch::Tensor idx, torch::Tensor cnt, torch::Tensor slot, torch::Tensor kv, long slot_rows,
          int rank, int nrank, torch::Tensor ws, torch::Tensor part, torch::Tensor lse, int M) {
  n::DsaOut out;
  out.part = part.data_ptr(), out.part_bf16 = false, out.ldp = part.stride(0);
  out.lse = fw(lse), out.ldl = lse.stride(0);
  n::dsa_attn(bp(q), q.stride(0), ip(idx), ip(cnt), ip(slot), M, kv_of(kv, slot_rows, rank, nrank), out, ws.data_ptr(),
              false, st());
}
void merge_parts(torch::Tensor p0, torch::Tensor l0, torch::Tensor p1, torch::Tensor l1, torch::Tensor o, int M) {
  n::dsa_merge(p0.data_ptr(), fp(l0), p1.data_ptr(), fp(l1), p0.stride(0), l0.stride(0), false, M, 0, n::kDsaHeads, bw(o),
               o.stride(0), st());
}
void patch_set(const std::string& name, bool on) { n::patch::set(name, on); }
bool patch_on(const std::string& name) { return n::patch::on(name); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("noop", &noop);
  m.def("lin_make", &lin_make);
  m.def("lin_info", &lin_info);
  m.def("lin_set_dec12", &lin_set_dec12);
  m.def("lin_f32", &lin_f32);
  m.def("lin_pair", &lin_pair);
  m.def("lin_free_all", &lin_free_all);
  m.def("copy2d", &copy2d);
  m.def("experts_new", &experts_new);
  m.def("experts_free", &experts_free);
  m.def("expert_put", &expert_put);
  m.def("experts_vectors", &experts_vectors);
  m.def("scratch_new", &scratch_new);
  m.def("scratch_free", &scratch_free);
  m.def("stages", &stages);
  m.def("route", &route);
  m.def("route_ref", &route_ref);
  m.def("route_h", &route_h);
  m.def("route_plan", &route_plan);
  m.def("experts", &experts);
  m.def("plan_view", &plan_view);
  m.def("latent_norm", &latent_norm);
  m.def("relu2c", &relu2c);
  m.def("qnorm", &qnorm);
  m.def("kv_store", &kv_store);
  m.def("kstore", &kstore);
  m.def("query", &query);
  m.def("sel_ws_bytes", &sel_ws_bytes);
  m.def("select", &sel_lists);
  m.def("merge", &merge);
  m.def("attn_ws_bytes", &attn_ws_bytes);
  m.def("attn", &attn);
  m.def("merge_parts", &merge_parts);
  m.def("patch_set", &patch_set);
  m.def("patch_on", &patch_on);
}

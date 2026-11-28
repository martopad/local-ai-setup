// M3.1 GPU encoders: prefill (batch) + decode (single token) layer loops that
// wire the Q8_0/F32 GEMM kernels + dense-GQA attention + router + Q3_K/Q4_K
// expert GEMMs + swigluoai into the forward pass. Layer-range aware (lo..hi)
// so the 2-box pipeline can run layers 0-29 on m5ai01 and 30-59 on m5ai02.
//
// Correctness target: a short-context load-test, where MSA's top-16+local
// block selection selects ALL blocks, so dense-GQA == MSA. MSA indexer is a
// later long-context extension.
//
// NOTE (bring-up): the m3_rope kernel applies per-head RMSNorm (with optional
// q_norm/k_norm weight) AND partial RoPE in one pass, so the encoder does NOT
// separately RMSNorm q/k. Verify against the host runner at pool bring-up.

#include "m3_rocm_kernels.hip.hpp"
#include "m3_gpu_runtime.hip.hpp"
#include "m3_graph.hip.hpp"
#include "../model_data.hpp"

#include <format>

using gufo::models::minimax_m3::MinimaxM3Config;
using gufo::models::minimax_m3::gpu::M3Graph;
using gufo::models::minimax_m3::gpu::GetTensor;
using gufo::models::minimax_m3::gpu::Tensor;

namespace gufo::models::minimax_m3::gpu {

// ---- Small helper kernels (new for the encoder) ----

// swigluoai: g = clamp(gate, -L, L); out = sigmoid(alpha * g) * up
__global__ static void m3_swigluoai_kernel(const float* gate, const float* up,
                                           float* out, uint32_t n,
                                           float alpha, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = gate[i];
  if (g > limit) g = limit;
  if (g < -limit) g = -limit;
  out[i] = (1.0f / (1.0f + expf(-alpha * g))) * up[i];
}

// out[n, d] = embd[d * vocab + tok]   (token_embd dims [emb, vocab], emb innermost)
__global__ static void m3_embed_tokens_kernel(float* out, const int32_t* tokens,
                                              const float* embd, uint32_t n,
                                              uint32_t emb, uint32_t vocab) {
  const uint32_t t = blockIdx.x;
  if (t >= n) return;
  const int32_t tok = tokens[t];
  if (tok < 0 || tok >= (int32_t)vocab) {
    for (uint32_t d = 0; d < emb; d++) out[t * emb + d] = 0.0f;
    return;
  }
  const float* e = embd + tok;
  for (uint32_t d = threadIdx.x; d < emb; d += blockDim.x)
    out[t * emb + d] = e[(size_t)d * vocab];
}

// dst[i] += src[i]
__global__ static void m3_add_hc_kernel(float* dst, const float* src, uint64_t n) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

// out[t, d] = sum_slot wts[t,slot] * exp_down[(t*top_k+slot)*emb + d]
__global__ static void m3_moe_down_mix_kernel(float* out, const float* exp_down,
                                              const float* wts, uint32_t n,
                                              uint32_t top_k, uint32_t emb) {
  const uint32_t t = blockIdx.x;
  if (t >= n) return;
  const uint32_t d = threadIdx.x;
  if (d >= emb) return;
  float acc = 0.0f;
  for (uint32_t s = 0; s < top_k; s++)
    acc += wts[t * top_k + s] * exp_down[(size_t)(t * top_k + s) * emb + d];
  out[t * emb + d] = acc;
}

// store k/v rows of this batch into the K/V cache at [kv_pos .. kv_pos+n)
__global__ static void m3_store_kv_kernel(float* k_cache, float* v_cache,
                                          const float* k, const float* v,
                                          uint32_t n, uint32_t kv_pos,
                                          uint32_t kv_head, uint32_t head_dim) {
  const uint32_t t = blockIdx.x;
  if (t >= n) return;
  const size_t dstr = (size_t)kv_head * head_dim;
  const float* ks = k + (size_t)t * dstr;
  const float* vs = v + (size_t)t * dstr;
  float* kd = k_cache + (size_t)(kv_pos + t) * dstr;
  float* vd = v_cache + (size_t)(kv_pos + t) * dstr;
  for (uint32_t i = threadIdx.x; i < dstr; i += blockDim.x) {
    kd[i] = ks[i];
    vd[i] = vs[i];
  }
}

inline void launch_swigluoai(float* out, const float* gate, const float* up,
                             uint32_t n, float alpha, float limit) {
  m3_swigluoai_kernel<<<(n + 255) / 256, 256>>>(out, gate, up, n, alpha, limit);
}
inline void launch_embed(float* out, const int32_t* tokens, const float* embd,
                         uint32_t n, uint32_t emb, uint32_t vocab) {
  m3_embed_tokens_kernel<<<n, 256>>>(out, tokens, embd, n, emb, vocab);
}
inline void launch_add_hc(float* dst, const float* src, uint64_t n) {
  m3_add_hc_kernel<<<(n + 255) / 256, 256>>>(dst, src, n);
}
inline void launch_moe_down_mix(float* out, const float* exp, const float* wts,
                                uint32_t n, uint32_t top_k, uint32_t emb) {
  m3_moe_down_mix_kernel<<<n, 256>>>(out, exp, wts, n, top_k, emb);
}

// ---- helpers ----
static float* dptr(Tensor& t) { return static_cast<float*>(t.ptr); }
static const char* cptr(const Tensor& t) { return static_cast<const char*>(t.ptr); }
static const float* fptr(const Tensor& t) { return static_cast<const float*>(t.ptr); }

// One layer. `layer_in` is the residual stream [n, emb]; on return the residual
// is in g->b_hc.
static bool m3_run_layer(M3Graph* g, const MinimaxM3Config& cfg,
                         const float* layer_in, uint32_t il, uint32_t n,
                         uint32_t kv_pos, const uint8_t* expert_quant) {
  const uint32_t emb = g->emb, hd = g->head_dim, nh = g->n_head, kvh = g->kv_head;
  const uint32_t nh_hd = nh * hd, kvh_hd = kvh * hd;
  const uint32_t ff = g->ff, mid = ff / 4u;
  const uint32_t ne = g->n_expert, topk = g->top_k;
  const bool is_moe = il >= cfg.leading_dense_block_count;

  // ---- Attention: qkv (Q8_0) -> [rope-rmsnorm+norm] -> store KV -> GQA -> out (Q8_0)
  launch_gemm_q80(dptr(g->b_q), layer_in,
                  cptr(GetTensor(std::format("blk.{il}.attn_q.weight", il))), n, emb, nh_hd);
  launch_gemm_q80(dptr(g->b_kq), layer_in,
                  cptr(GetTensor(std::format("blk.{il}.attn_k.weight", il))), n, emb, kvh_hd);
  launch_gemm_q80(dptr(g->b_v), layer_in,
                  cptr(GetTensor(std::format("blk.{il}.attn_v.weight", il))), n, emb, kvh_hd);
  // rope kernel applies per-head RMSNorm + q/k norm + partial RoPE (one block/row).
  m3_rope_kernel<<<n * nh, 256>>>(dptr(g->b_q), n, nh, hd, cfg.rope_dim, kv_pos, 0, 0,
                                  (float)cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                                  1e-6f, fptr(GetTensor(std::format("blk.{il}.attn_q_norm.weight", il))));
  m3_rope_kernel<<<n * kvh, 256>>>(dptr(g->b_kq), n, kvh, hd, cfg.rope_dim, kv_pos, 0, 0,
                                   (float)cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                                   1e-6f, fptr(GetTensor(std::format("blk.{il}.attn_k_norm.weight", il))));
  m3_store_kv_kernel<<<n, 256>>>(static_cast<float*>(g->k_cache[il].ptr),
                                 static_cast<float*>(g->v_cache[il].ptr),
                                 dptr(g->b_kq), dptr(g->b_v), n, kv_pos, kvh, hd);
  launch_attention_prefill(dptr(g->b_attn), dptr(g->b_q), dptr(g->b_kq), dptr(g->b_v),
                           n, kv_pos + n, nh, kvh, hd, kv_pos);
  launch_gemm_q80(dptr(g->b_hc_next), dptr(g->b_attn),
                  cptr(GetTensor(std::format("blk.{il}.attn_output.weight", il))), n, nh_hd, emb);
  launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
  const float* resid = dptr(g->b_hc);

  // ---- FFN ----
  if (!is_moe) {
    launch_gemm_q80(dptr(g->b_gate), resid,
                    cptr(GetTensor(std::format("blk.{il}.ffn_gate.weight", il))), n, emb, ff);
    launch_gemm_q80(dptr(g->b_up), resid,
                    cptr(GetTensor(std::format("blk.{il}.ffn_up.weight", il))), n, emb, ff);
    launch_swigluoai(dptr(g->b_mid), dptr(g->b_gate), dptr(g->b_up), n * ff, 1.702f, 7.0f);
    launch_gemm_q80(dptr(g->b_hc_next), dptr(g->b_mid),
                    cptr(GetTensor(std::format("blk.{il}.ffn_down.weight", il))), n, ff, emb);
    launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
    return true;
  }

  // MoE: router (F32) -> top-k -> routed experts (Q3_K/Q4_K) + shared expert (Q8_0)
  launch_gemm_f32(dptr(g->b_router), resid,
                  fptr(GetTensor(std::format("blk.{il}.ffn_gate_inp.weight", il))), n, emb, ne);
  launch_router(static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts), dptr(g->b_router), n, ne, topk);

  const char* gbase = cptr(GetTensor(std::format("blk.{il}.ffn_gate_exps.weight", il)));
  const char* ubase = cptr(GetTensor(std::format("blk.{il}.ffn_up_exps.weight", il)));
  const char* dbase = cptr(GetTensor(std::format("blk.{il}.ffn_down_exps.weight", il)));
  const uint8_t eq = expert_quant ? expert_quant[il] : 11;  // Q3_K default
  const uint64_t qbytes = (eq == 12) ? 144u : 110u;  // Q4_K / Q3_K block
  const uint64_t g_row = (emb / 256u) * qbytes;
  const uint64_t d_row = (mid / 256u) * qbytes;
  if (eq == 12) {
    launch_moe_gate_up_q4k(dptr(g->b_gate), dptr(g->b_up), gbase, ubase, resid,
                           static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts),
                           n, topk, emb, mid, ne, g_row, g_row);
  } else {
    launch_moe_gate_up(dptr(g->b_gate), dptr(g->b_up), gbase, ubase, resid,
                       static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts),
                       n, topk, emb, mid, ne, g_row, g_row);
  }
  launch_swigluoai(dptr(g->b_mid), dptr(g->b_gate), dptr(g->b_up), n * topk * mid, 1.702f, 7.0f);
  if (eq == 12) {
    launch_moe_down_q4k(dptr(g->b_exp), dbase, dptr(g->b_mid),
                        static_cast<int32_t*>(g->b_sel.ptr), n, topk, mid, emb, d_row);
  } else {
    launch_moe_down(dptr(g->b_exp), dbase, dptr(g->b_mid),
                    static_cast<int32_t*>(g->b_sel.ptr), n, topk, mid, emb, d_row);
  }
  launch_moe_down_mix(dptr(g->b_hc_next), dptr(g->b_exp), dptr(g->b_wts), n, topk, emb);

  // shared expert (Q8_0), ungated, all tokens -> b_hc_next2
  launch_gemm_q80(dptr(g->b_sh), resid,
                  cptr(GetTensor(std::format("blk.{il}.ffn_gate_shexp.weight", il))), n, emb, mid);
  launch_gemm_q80(dptr(g->b_sh_mid), resid,
                  cptr(GetTensor(std::format("blk.{il}.ffn_up_shexp.weight", il))), n, emb, mid);
  launch_swigluoai(dptr(g->b_sh_mid), dptr(g->b_sh), dptr(g->b_sh_mid), n * mid, 1.702f, 7.0f);
  launch_gemm_q80(dptr(g->b_hc_next2), dptr(g->b_sh_mid),
                  cptr(GetTensor(std::format("blk.{il}.ffn_down_shexp.weight", il))), n, mid, emb);
  launch_add_hc(dptr(g->b_hc_next), dptr(g->b_hc_next2), (uint64_t)n * emb);
  launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
  return true;
}

// Public encoders (layer-range aware). Hidden in/out is g->b_hc.
bool M3EncodeLayers(M3Graph* g, const MinimaxM3Config& cfg,
                    uint32_t n, uint32_t kv_pos, uint32_t lo, uint32_t hi,
                    const uint8_t* expert_quant, float* out_logits_host) {
  // Input residual for this call is already in g->b_hc (set by embed or by the
  // pipeline handoff). Run layers [lo..hi]; if we own the output head (hi ==
  // last layer), compute logits and D2H them.
  for (uint32_t il = lo; il <= hi; il++) {
    if (!m3_run_layer(g, cfg, dptr(g->b_hc), il, n, kv_pos, expert_quant))
      return false;
  }
  if (out_logits_host != nullptr) {
    // output head (Q8_0 or F16) on the last hidden
    launch_gemm_q80(dptr(g->b_logits), dptr(g->b_hc),
                    cptr(GetTensor("output.weight")), n, g->emb, cfg.vocab);
    if (!TensorRead(g->b_logits, out_logits_host, (uint64_t)n * cfg.vocab * sizeof(float)))
      return false;
  }
  return true;
}

bool M3EmbedAndEncode(M3Graph* g, const MinimaxM3Config& cfg,
                      const int32_t* d_tokens, uint32_t n, uint32_t kv_pos,
                      uint32_t lo, uint32_t hi, const uint8_t* expert_quant,
                      float* out_logits_host) {
  launch_embed(dptr(g->b_hc), d_tokens, fptr(GetTensor("token_embd.weight")), n, g->emb, cfg.vocab);
  return M3EncodeLayers(g, cfg, n, kv_pos, lo, hi, expert_quant, out_logits_host);
}

}  // namespace gufo::models::minimax_m3::gpu

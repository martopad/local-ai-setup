#pragma once
// M3.1 per-session GPU graph arena: per-layer K/V cache + activation tensors.
// Mirrors the DS4 rocm_graph arena (simplified: M3 has plain GQA + an MSA
// indexer, no DS4 compressed caches). Allocated once per session; the layer
// loops launch kernels against these fixed buffers.
//
// For the first correctness test we use the dense-GQA attention fallback, so
// the K/V cache is a standard GQA ring: [ctx, kv_head, head_dim] x {K,V} per
// layer. ctx/batch are chosen at session-create time (modest for a probe).

#include "m3_gpu_runtime.hip.hpp"
#include "../model_data.hpp"

namespace gufo::models::minimax_m3::gpu {

struct M3Graph {
  uint32_t n_layer = 0, emb = 0, n_head = 0, kv_head = 0, head_dim = 0;
  uint32_t ff = 0, vocab = 0, n_expert = 0, top_k = 0;
  uint32_t ctx = 0, batch = 0;
  bool ok = false;

  std::vector<Tensor> k_cache;  // [n_layer]
  std::vector<Tensor> v_cache;  // [n_layer]

  // Prefill/decode activation arena.
  Tensor b_hc, b_hc_next, b_hc_next2;  // [batch, emb]
  Tensor b_x_attn, b_x_ffn;  // [batch, emb] normalized residual streams
  Tensor b_q, b_kq, b_v;        // [batch, n_head, head_dim], [batch, kv_head, head_dim]
  Tensor b_attn;                 // [batch, n_head, head_dim]
  Tensor b_router;               // [batch, n_expert]
  Tensor b_sel, b_wts;           // [batch, top_k]
  Tensor b_gate, b_up, b_mid;    // [batch*top_k, ff]
  Tensor b_exp, b_sh, b_sh_mid;  // [batch, emb]
  Tensor b_logits;               // [batch, vocab]

  Tensor Kv(int il, bool is_v) const { return is_v ? v_cache[il] : k_cache[il]; }
  Tensor KvRow(int il, bool is_v, uint32_t pos) const {
    // Per-position K or V row: [kv_head, head_dim] at position pos.
    const Tensor& t = Kv(il, is_v);
    return TensorView(t, (uint64_t)pos * kv_head * head_dim * sizeof(float),
                      (uint64_t)kv_head * head_dim * sizeof(float));
  }
};

inline bool AllocGraph(const MinimaxM3Config& cfg, uint32_t ctx,
                       uint32_t batch, M3Graph* g) {
  g->n_layer = cfg.block_count;
  g->emb = cfg.embedding;
  g->n_head = cfg.head_count;
  g->kv_head = cfg.kv_head_count;
  g->head_dim = cfg.key_length;
  g->ff = cfg.feed_forward_length;
  g->vocab = cfg.vocab;
  g->n_expert = cfg.expert_count;
  g->top_k = cfg.expert_used_count;
  g->ctx = ctx;
  g->batch = batch;

  const uint64_t f = sizeof(float);

  // Per-layer K/V: [ctx, kv_head, head_dim] floats, K and V.
  const uint64_t kv_bytes = (uint64_t)ctx * g->kv_head * g->head_dim * f;
  g->k_cache.resize(g->n_layer);
  g->v_cache.resize(g->n_layer);
  for (uint32_t il = 0; il < g->n_layer; il++) {
    g->k_cache[il] = AllocDeviceTensor(kv_bytes, "k_cache");
    g->v_cache[il] = AllocDeviceTensor(kv_bytes, "v_cache");
    if (!g->k_cache[il].ptr || !g->v_cache[il].ptr) return false;
  }

  const uint64_t b = batch;
  auto need = [&](Tensor& t, uint64_t bytes, const char* w) {
    t = AllocDeviceTensor(bytes, w);
    return t.ptr != nullptr;
  };

  if (!need(g->b_hc, b * g->emb * f, "b_hc") ||
      !need(g->b_hc_next, b * g->emb * f, "b_hc_next") ||
      !need(g->b_hc_next2, b * g->emb * f, "b_hc_next2") ||
      !need(g->b_x_attn, b * g->emb * f, "b_x_attn") ||
      !need(g->b_x_ffn, b * g->emb * f, "b_x_ffn")) return false;
  if (!need(g->b_q, b * g->n_head * g->head_dim * f, "b_q") ||
      !need(g->b_kq, b * g->kv_head * g->head_dim * f, "b_kq") ||
      !need(g->b_v, b * g->kv_head * g->head_dim * f, "b_v")) return false;
  if (!need(g->b_attn, b * g->n_head * g->head_dim * f, "b_attn")) return false;
  if (!need(g->b_router, b * g->n_expert * f, "b_router")) return false;
  if (!need(g->b_sel, b * g->top_k * sizeof(int32_t), "b_sel") ||
      !need(g->b_wts, b * g->top_k * f, "b_wts")) return false;
  const uint64_t rows = b * g->top_k;
  if (!need(g->b_gate, rows * g->ff * f, "b_gate") ||
      !need(g->b_up, rows * g->ff * f, "b_up") ||
      !need(g->b_mid, rows * g->ff * f, "b_mid")) return false;
  if (!need(g->b_exp, rows * g->emb * f, "b_exp") ||  // down-GEMM writes n*top_k*emb (pre-mix)
      !need(g->b_sh, b * g->emb * f, "b_sh") ||
      !need(g->b_sh_mid, b * g->ff * f, "b_sh_mid")) return false;
  if (!need(g->b_logits, b * g->vocab * f, "b_logits")) return false;

  g->ok = true;
  return true;
}

}  // namespace gufo::models::minimax_m3::gpu

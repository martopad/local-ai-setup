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

#include <cmath>
#include <vector>
#include <cstdio>
#include <format>
#include <chrono>

using gufo::models::minimax_m3::MinimaxM3Config;
using gufo::models::minimax_m3::gpu::M3Graph;
using gufo::models::minimax_m3::gpu::GetTensor;
using gufo::models::minimax_m3::gpu::Tensor;

namespace gufo::models::minimax_m3::gpu {

// ---- Small helper kernels (new for the encoder) ----

// swigluoai (M3.1-Flash ref: gate·sigmoid(α·gate)·(up+1)):
// gate=clamp(gate, max=limit); up=clamp(up,±limit);
__global__ static void m3_swigluoai_kernel(const float* gate, const float* up,
                                           float* out, uint32_t n,
                                           float alpha, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = fminf(gate[i], limit);
  const float u = fminf(fmaxf(up[i], -limit), limit);
  const float glu = g / (1.0f + expf(-alpha * g));
  out[i] = glu * (u + 1.0f);
}

// out[n, d] = dequant_q80(emb_q8[tok*emb + d])
// token_embd is Q8_0 in C3 (dims [emb, vocab], dim[0]=emb innermost => element
// (tok, d) lives at flat index tok*emb + d). Dequant on the fly: 34-byte blocks
// of (f16 d + 32 int8), mirroring m3_gemm_q80_kernel.
__global__ static void m3_embed_tokens_kernel(float* out, const int32_t* tokens,
                                              const uint8_t* emb_q8, uint32_t n,
                                              uint32_t emb, uint32_t vocab) {
  const uint32_t t = blockIdx.x;
  if (t >= n) return;
  const int32_t tok = tokens[t];
  float* outr = out + (size_t)t * emb;
  if (tok < 0 || tok >= (int32_t)vocab) {
    for (uint32_t d = threadIdx.x; d < emb; d += blockDim.x) outr[d] = 0.0f;
    return;
  }
  const uint64_t tokoff = (uint64_t)tok * emb;
  for (uint32_t d = threadIdx.x; d < emb; d += blockDim.x) {
    const uint64_t e = tokoff + d;
    const m3_block_q8_0* blk = (const m3_block_q8_0*)(emb_q8 + (e / 32u) * 34u);
    outr[d] = m3_fp16_to_float(blk->d) * static_cast<float>(blk->qs[e % 32u]);
  }
}

// dst[i] += src[i]
__global__ static void m3_add_hc_kernel(float* dst, const float* src, uint64_t n) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

// out[t, d] = sum_slot wts[t,slot] * exp_down[(t*top_k+slot)*emb + d]
// Grid-stride loop: emb=6144, block=256 → loop handles all dims.
__global__ static void m3_moe_down_mix_kernel(float* out, const float* exp_down,
                                              const float* wts, uint32_t n,
                                              uint32_t top_k, uint32_t emb) {
  const uint32_t t = blockIdx.x;
  if (t >= n) return;
  for (uint32_t d = threadIdx.x; d < emb; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < top_k; s++)
      acc += wts[t * top_k + s] * exp_down[(size_t)(t * top_k + s) * emb + d];
    out[t * emb + d] = acc;
  }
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
  m3_swigluoai_kernel<<<(n + 255) / 256, 256>>>(gate, up, out, n, alpha, limit);
}
inline void launch_embed(float* out, const int32_t* tokens, const uint8_t* emb_q8,
                         uint32_t n, uint32_t emb, uint32_t vocab) {
  m3_embed_tokens_kernel<<<n, 256>>>(out, tokens, emb_q8, n, emb, vocab);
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

  auto m3lp2 = [&](const char* nm, const Tensor& t, uint64_t cnt) {
    if (il != 3 && il != 0) return;
    std::vector<float> p(cnt);
    if (!TensorRead(t, p.data(), cnt * sizeof(float))) return;
    double sq = 0; uint64_t nn = 0; double mx = 0;
    for (uint64_t i = 0; i < cnt; i++) {
      float x = p[i];
      if (std::isnan(x) || std::isinf(x)) { nn++; continue; }
      double a = x < 0 ? -x : x; if (a > mx) mx = a; sq += x * x;
    }
    fprintf(stderr, "M3L3 %s rms=%.4g absmax=%.4g naninf=%llu/%llu\n",
            nm, sqrt(sq / (double)cnt), mx, (unsigned long long)nn,
            (unsigned long long)cnt);
  };

  // ---- Attention: qkv (Q8_0) -> [rope-rmsnorm+norm] -> store KV -> GQA -> out (Q8_0)
  launch_rmsnorm(dptr(g->b_x_attn), layer_in, fptr(GetTensor(std::format("blk.{}.attn_norm.weight", il).c_str())), emb, n, 1e-6f);
  m3lp2("normed_attn_in(b_x_attn)", g->b_x_attn, (uint64_t)n * emb);
  const float* attn_in = dptr(g->b_x_attn);
  launch_gemm_q80(dptr(g->b_q), attn_in,
                  cptr(GetTensor(std::format("blk.{}.attn_q.weight", il).c_str())), n, emb, nh_hd);
  launch_gemm_q80(dptr(g->b_kq), attn_in,
                  cptr(GetTensor(std::format("blk.{}.attn_k.weight", il).c_str())), n, emb, kvh_hd);
  launch_gemm_q80(dptr(g->b_v), attn_in,
                  cptr(GetTensor(std::format("blk.{}.attn_v.weight", il).c_str())), n, emb, kvh_hd);
  // rope kernel applies per-head RMSNorm + q/k norm + partial RoPE (one block/row).
  m3_rope_kernel<<<n * nh, 256>>>(dptr(g->b_q), n, nh, hd, cfg.rope_dim, kv_pos, 0, 0,
                                  (float)cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                                  1e-6f, fptr(GetTensor(std::format("blk.{}.attn_q_norm.weight", il).c_str())));
  m3_rope_kernel<<<n * kvh, 256>>>(dptr(g->b_kq), n, kvh, hd, cfg.rope_dim, kv_pos, 0, 0,
                                   (float)cfg.rope_freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                                   1e-6f, fptr(GetTensor(std::format("blk.{}.attn_k_norm.weight", il).c_str())));
  m3_store_kv_kernel<<<n, 256>>>(static_cast<float*>(g->k_cache[il].ptr),
                                 static_cast<float*>(g->v_cache[il].ptr),
                                 dptr(g->b_kq), dptr(g->b_v), n, kv_pos, kvh, hd);
  m3_attention_prefill_kernel<<<n, nh * 4>>>(dptr(g->b_attn), dptr(g->b_q),
                          static_cast<const float*>(g->k_cache[il].ptr),
                          static_cast<const float*>(g->v_cache[il].ptr),
                          n, kv_pos + n, nh, kvh, hd, kv_pos);

  if (il == 0) {
    auto mxprobe = [&](const char* nm, const Tensor& t, uint64_t cnt) {
      std::vector<float> p(cnt);
      if (!TensorRead(t, p.data(), cnt * sizeof(float))) return;
      double mx = 0, sq = 0; uint64_t nn = 0;
      for (uint64_t i = 0; i < cnt; i++) { float x = p[i];
        if (std::isnan(x) || std::isinf(x)) { nn++; continue; }
        double a = x < 0 ? -x : x; if (a > mx) mx = a; sq += (double)x * x; }
      fprintf(stderr, "M3ATTN %s n=%u rms=%.4g absmax=%.4g naninf=%llu/%llu\n",
              nm, n, sqrt(sq / (double)cnt), mx, (unsigned long long)nn, (unsigned long long)cnt);
    };
    mxprobe("b_q", g->b_q, (uint64_t)n * nh * hd);
    mxprobe("b_kq", g->b_kq, (uint64_t)n * kvh * hd);
    mxprobe("b_v", g->b_v, (uint64_t)n * kvh * hd);
    mxprobe("b_attn", g->b_attn, (uint64_t)n * nh * hd);
  }
  launch_gemm_q80(dptr(g->b_hc_next), dptr(g->b_attn),
                  cptr(GetTensor(std::format("blk.{}.attn_output.weight", il).c_str())), n, nh_hd, emb);
  if (il == 0) {
    std::vector<float> p(n * emb);
    if (TensorRead(g->b_hc_next, p.data(), n * emb * sizeof(float))) {
      double mx = 0; for (auto& v : p) { double a = fabs((double)v); if (a > mx) mx = a; }
      fprintf(stderr, "M3ATTN attn_hc_next n=%u absmax=%.4g\n", n, mx);
    }
  }
  launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
  const float* resid = dptr(g->b_hc);
  launch_rmsnorm(dptr(g->b_x_ffn), resid, fptr(GetTensor(std::format("blk.{}.ffn_norm.weight", il).c_str())), emb, n, 1e-6f);
  m3lp2("normed_ffn_in(b_x_ffn)", g->b_x_ffn, (uint64_t)n * emb);
  resid = dptr(g->b_x_ffn);

  // ---- FFN ----
  if (!is_moe) {
    launch_gemm_q80(dptr(g->b_gate), resid,
                    cptr(GetTensor(std::format("blk.{}.ffn_gate.weight", il).c_str())), n, emb, ff);
    launch_gemm_q80(dptr(g->b_up), resid,
                    cptr(GetTensor(std::format("blk.{}.ffn_up.weight", il).c_str())), n, emb, ff);
    launch_swigluoai(dptr(g->b_mid), dptr(g->b_gate), dptr(g->b_up), n * ff, 1.702f, 7.0f);
    if (il == 0) {
      std::vector<float> gp(n * ff);
      if (TensorRead(g->b_gate, gp.data(), n * ff * sizeof(float))) {
        double mx = 0; for (auto& v : gp) { double a = fabs((double)v); if (a > mx) mx = a; }
        fprintf(stderr, "M3DGATE il=%u n=%u absmax=%.4g\n", il, n, mx);
      }
      std::vector<float> up(n * ff);
      if (TensorRead(g->b_up, up.data(), n * ff * sizeof(float))) {
        double mx = 0; for (auto& v : up) { double a = fabs((double)v); if (a > mx) mx = a; }
        fprintf(stderr, "M3DUP il=%u n=%u absmax=%.4g\n", il, n, mx);
      }
      std::vector<float> md(n * ff);
      if (TensorRead(g->b_mid, md.data(), n * ff * sizeof(float))) {
        double mx = 0; for (auto& v : md) { double a = fabs((double)v); if (a > mx) mx = a; }
        fprintf(stderr, "M3DMID il=%u n=%u absmax=%.4g\n", il, n, mx);
      }
    }
    launch_gemm_q80(dptr(g->b_hc_next), dptr(g->b_mid),
                    cptr(GetTensor(std::format("blk.{}.ffn_down.weight", il).c_str())), n, ff, emb);
    if (il == 0) {
      std::vector<float> p(n * emb);
      if (TensorRead(g->b_hc_next, p.data(), n * emb * sizeof(float))) {
        double mx = 0; for (auto& v : p) { double a = fabs((double)v); if (a > mx) mx = a; }
        fprintf(stderr, "M3ATTN ffn_hc_next n=%u absmax=%.4g\n", n, mx);
      }
    }
    launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
    return true;
  }

  // MoE: router (F32) -> top-k -> routed experts (Q3_K/Q4_K) + shared expert (Q8_0)
  launch_gemm_f32(dptr(g->b_router), resid,
                  fptr(GetTensor(std::format("blk.{}.ffn_gate_inp.weight", il).c_str())), n, emb, ne);
  // Apply routing bias if present (per-expert scalar bias broadcast to [n, ne]).
  if (cfg.use_routing_bias) {
    Tensor bias_t = GetTensor(std::format("blk.{}.ffn_exp_probs_b.bias", il).c_str());
    if (bias_t.ptr) {
      std::vector<float> bias(ne);
      if (TensorRead(bias_t, bias.data(), ne * sizeof(float))) {
        float* rp = dptr(g->b_router);
        for (uint32_t ti = 0; ti < n; ti++)
          for (uint32_t e = 0; e < ne; e++)
            rp[ti * ne + e] += bias[e];
      }
    }
  }
  launch_router(static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts), dptr(g->b_router), n, ne, topk);

  // Normalize selected probs + apply routed_scaling_factor (2.0 per M3.1-Flash config).
  { float* wp = dptr(g->b_wts);
    for (uint32_t ti = 0; ti < n; ti++) {
      float sum = 0.0f;
      for (uint32_t k = 0; k < topk; k++) { float w = wp[ti * topk + k]; if (w > 0) sum += w; }
      for (uint32_t k = 0; k < topk; k++) {
        float w = wp[ti * topk + k];
        if (sum > 0) wp[ti * topk + k] = 2.0f * w / sum;
      }
    }
  }

  auto m3probe = [&](const char* nm, const Tensor& t, uint64_t cnt) {
    if (il != 3) return;
    std::vector<float> p(cnt);
    if (!TensorRead(t, p.data(), cnt * sizeof(float))) return;
    double mx = 0; uint64_t nn = 0;
    for (uint64_t i = 0; i < cnt; i++) {
      float x = p[i];
      if (std::isnan(x) || std::isinf(x)) nn++;
      else { double a = x < 0 ? -x : x; if (a > mx) mx = a; }
    }
    fprintf(stderr, "M3MOE3 %s cnt=%llu naninf=%llu absmax=%.4g\n",
            nm, (unsigned long long)cnt, (unsigned long long)nn, mx);
  };
  m3probe("router_logits", g->b_router, (uint64_t)n * ne);
  m3probe("router_wts", g->b_wts, (uint64_t)n * topk);

  const char* gbase = cptr(GetTensor(std::format("blk.{}.ffn_gate_exps.weight", il).c_str()));
  const char* ubase = cptr(GetTensor(std::format("blk.{}.ffn_up_exps.weight", il).c_str()));
  const char* dbase = cptr(GetTensor(std::format("blk.{}.ffn_down_exps.weight", il).c_str()));
  // Per-expert weight scales (C3: blk.N.ffn_{gate,up,down}_exps.scale, F32[128]).
  const float* gscl = fptr(GetTensor(std::format("blk.{}.ffn_gate_exps.scale", il).c_str()));
  const float* uscl = fptr(GetTensor(std::format("blk.{}.ffn_up_exps.scale", il).c_str()));
  const float* dscl = fptr(GetTensor(std::format("blk.{}.ffn_down_exps.scale", il).c_str()));
  const uint8_t eq = expert_quant ? expert_quant[il] : 11;  // Q3_K default
  const uint64_t qbytes = (eq == 12) ? 144u : 110u;  // Q4_K / Q3_K block
  const uint64_t g_row = (emb / 256u) * qbytes;
  const uint64_t d_row = (mid / 256u) * qbytes;
  if (eq == 12) {
    launch_moe_gate_up_q4k(dptr(g->b_gate), dptr(g->b_up), gbase, ubase, resid,
                           static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts),
                           gscl, uscl,
                           n, topk, emb, mid, ne, g_row, g_row);
  } else {
    launch_moe_gate_up(dptr(g->b_gate), dptr(g->b_up), gbase, ubase, resid,
                       static_cast<int32_t*>(g->b_sel.ptr), dptr(g->b_wts),
                       gscl, uscl,
                       n, topk, emb, mid, ne, g_row, g_row);
  }
  launch_swigluoai(dptr(g->b_mid), dptr(g->b_gate), dptr(g->b_up), n * topk * mid, 1.702f, 7.0f);
  m3probe("swigluoai_mid", g->b_mid, (uint64_t)n * topk * mid);
  if (eq == 12) {
    launch_moe_down_q4k(dptr(g->b_exp), dbase, dptr(g->b_mid),
                        static_cast<int32_t*>(g->b_sel.ptr), dscl, n, topk, mid, emb, d_row);
  } else {
    launch_moe_down(dptr(g->b_exp), dbase, dptr(g->b_mid),
                    static_cast<int32_t*>(g->b_sel.ptr), dscl, n, topk, mid, emb, d_row);
  }
  launch_moe_down_mix(dptr(g->b_hc_next), dptr(g->b_exp), dptr(g->b_wts), n, topk, emb);
  m3probe("moe_mix_next", g->b_hc_next, (uint64_t)n * emb);

  // shared expert (Q8_0), ungated, all tokens -> b_hc_next2
  launch_gemm_q80(dptr(g->b_sh), resid,
                  cptr(GetTensor(std::format("blk.{}.ffn_gate_shexp.weight", il).c_str())), n, emb, mid);
  launch_gemm_q80(dptr(g->b_sh_mid), resid,
                  cptr(GetTensor(std::format("blk.{}.ffn_up_shexp.weight", il).c_str())), n, emb, mid);
  launch_swigluoai(dptr(g->b_sh_mid), dptr(g->b_sh), dptr(g->b_sh_mid), n * mid, 1.702f, 7.0f);
  launch_gemm_q80(dptr(g->b_hc_next2), dptr(g->b_sh_mid),
                  cptr(GetTensor(std::format("blk.{}.ffn_down_shexp.weight", il).c_str())), n, mid, emb);
  launch_add_hc(dptr(g->b_hc_next), dptr(g->b_hc_next2), (uint64_t)n * emb);
  launch_add_hc(dptr(g->b_hc), dptr(g->b_hc_next), (uint64_t)n * emb);
  return true;
}

// Public encoders (layer-range aware). Hidden in/out is g->b_hc.
bool M3EncodeLayers(M3Graph* g, const MinimaxM3Config& cfg,
                    uint32_t n, uint32_t kv_pos, uint32_t lo, uint32_t hi,
                    const uint8_t* expert_quant, float* out_logits_host) {
  auto t0 = std::chrono::steady_clock::now();
  // Input residual for this call is already in g->b_hc (set by embed or by the
  // pipeline handoff). Run layers [lo..hi]; if we own the output head (hi ==
  // last layer), compute logits and D2H them.
  // M3DIAG-LAYER: per-layer residual finiteness (last-token row) to localize NaN.
  std::vector<float> m3lp; m3lp.resize((size_t)n * g->emb);
  auto m3lp_probe = [&](const char* label) {
    if (!TensorRead(g->b_hc, m3lp.data(), (uint64_t)n * g->emb * sizeof(float))) return;
    const float* r = &m3lp[(size_t)(n - 1) * g->emb];
    double mx = 0; uint64_t nnan = 0;
    for (uint32_t d = 0; d < g->emb; d++) {
      float x = r[d];
      if (std::isnan(x) || std::isinf(x)) nnan++;
      else { double a = x < 0 ? -x : x; if (a > mx) mx = a; }
    }
    fprintf(stderr, "M3LAYER %s nan=%llu/%u absmax=%.4g\n", label,
            (unsigned long long)nnan, g->emb, mx);
  };
  m3lp_probe("il=INPUT");
  for (uint32_t il = lo; il <= hi; il++) {
    if (!m3_run_layer(g, cfg, dptr(g->b_hc), il, n, kv_pos, expert_quant))
      return false;
    char lbl[32]; std::snprintf(lbl, sizeof(lbl), "il=%u", il);
    m3lp_probe(lbl);
  }
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
  fprintf(stderr, "M3ELAPSE layers %u-%u (%d layers) n_tok=%u %.1fms\n", lo, hi, hi - lo + 1, n, ms);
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
  {
    static bool diag_done = false;
    if (!diag_done) {
      diag_done = true;
      const Tensor& em = GetTensor("token_embd.weight");
      size_t freeb = 0, totb = 0; hipMemGetInfo(&freeb, &totb);
      fprintf(stderr, "M3DIAG embed registered=%d embd_ptr=%p bytes=%llu b_hc=%p d_tokens=%p "
              "n=%u emb=%u vocab=%u gt_free=%llu gt_total=%llu\n",
              (int)HasTensor("token_embd.weight"), (void*)em.ptr,
              (unsigned long long)em.bytes, (void*)dptr(g->b_hc),
              (void*)d_tokens, n, g->emb, cfg.vocab,
              (unsigned long long)freeb, (unsigned long long)totb);
    }
  }
  launch_embed(dptr(g->b_hc), d_tokens,
               static_cast<const uint8_t*>(GetTensor("token_embd.weight").ptr),
               n, g->emb, cfg.vocab);
  return M3EncodeLayers(g, cfg, n, kv_pos, lo, hi, expert_quant, out_logits_host);
}


// Output-head GEMM on a single hidden row (row indexes the batch dim of b_hc),
// D2H of the vocab logits. Used by the pipeline back-rank in SelectNext.
bool M3OutputHead(M3Graph* g, const MinimaxM3Config& cfg, uint32_t row,
                  float* host_logits) {
  float* src = dptr(g->b_hc) + (uint64_t)row * g->emb;
  // Final RMSNorm (output_norm) before the head GEMM.
  float* normed = dptr(g->b_hc_next);
  launch_rmsnorm(normed, src, fptr(GetTensor("output_norm.weight")), g->emb, 1, 1e-6f);
  launch_gemm_q80(dptr(g->b_logits), normed, cptr(GetTensor("output.weight")), 1, g->emb, cfg.vocab);
  return TensorRead(g->b_logits, host_logits, (uint64_t)cfg.vocab * sizeof(float));
}

}  // namespace gufo::models::minimax_m3::gpu

// MiniMax M3.1 ROCm backend - kernel launch infrastructure.
// Compiled as part of gufo_minimax_m3_hip target when ENGINE_ENABLE_HIP is set.
//
// Provides extern "C" launch wrappers that the runner calls; each launches the
// corresponding __global__ kernel defined in m3_rocm_kernels.hip.hpp.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "m3_rocm_kernels.hip.hpp"
#include "m3_gpu_runtime.hip.hpp"
#include "m3_graph.hip.hpp"

namespace {
constexpr uint32_t M3_BLOCK = 256;  // default block.x for row/token-parallel kernels
}  // namespace

extern "C" {

// ---- RMSNorm ----
int m3_launch_rmsnorm(void* out, const void* x, const void* weight,
                      uint32_t n, uint32_t rows, float eps) {
  if (!out || !x || n == 0 || rows == 0) return 0;
  dim3 grid(rows, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_rmsnorm_kernel<<<grid, block>>>(
      (float*)out, (const float*)x, (const float*)weight, n, rows, eps);
  return 1;
}

// ---- RoPE (YaRN) ----
int m3_launch_rope(void* x, uint32_t n_tok, uint32_t n_head,
                   uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
                   uint32_t n_ctx_orig, int inverse,
                   float freq_base, float freq_scale,
                   float ext_factor, float attn_factor,
                   float beta_fast, float beta_slow, float eps,
                   const void* norm_weight) {
  if (!x || n_tok == 0 || head_dim == 0 || n_rot == 0) return 0;
  dim3 grid(n_tok * n_head, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_rope_kernel<<<grid, block>>>(
      (float*)x, n_tok, n_head, head_dim, n_rot, pos0,
      n_ctx_orig, inverse, freq_base, freq_scale, ext_factor, attn_factor,
      beta_fast, beta_slow, eps, (const float*)norm_weight);
  return 1;
}

// ---- Attention (prefill) ----
int m3_launch_attention_prefill(void* out, const void* q,
                                const void* k, const void* v,
                                uint32_t n_tok, uint32_t n_ctx,
                                uint32_t head_count, uint32_t kv_head_count,
                                uint32_t head_dim, uint32_t pos0) {
  if (!out || !q || !k || !v || n_tok == 0 || head_dim == 0) return 0;
  // blockDim.x must equal head_count * M3_TPH (64*4 = 256) so the 4-lane
  // head groups tile the block exactly.
  dim3 grid(n_tok, 1, 1);
  dim3 block(head_count * M3_TPH, 1, 1);
  m3_attention_prefill_kernel<<<grid, block>>>(
      (float*)out, (const float*)q, (const float*)k, (const float*)v,
      n_tok, n_ctx, head_count, kv_head_count, head_dim, pos0);
  return 1;
}

// ---- Router (expert selection) ----
int m3_launch_router(int32_t* selected, float* weights, const float* logits,
                     uint32_t n_tok, uint32_t n_experts, uint32_t top_k) {
  if (!selected || !weights || !logits || n_tok == 0 || n_experts == 0) return 0;
  // One 32-thread warp per token (block-wide reduction, no cross-token race).
  dim3 grid(n_tok, 1, 1);
  dim3 block(32, 1, 1);
  m3_router_kernel<<<grid, block>>>(selected, weights, logits,
                                    n_tok, n_experts, top_k);
  return 1;
}

// ---- MoE Expert GEMM (gate + up) ----
int m3_launch_moe_gate_up(
    float* gate_out, float* up_out,
    const void* gate_data, const void* up_data,
    const float* x, const int32_t* selected, const float* wts,
    const float* gate_scale, const float* up_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t in_dim, uint32_t expert_mid_dim, uint32_t n_experts,
    uint64_t gate_row_bytes, uint64_t up_row_bytes) {
  if (!gate_out || !up_out || !x || !selected || !wts ||
      n_tokens == 0 || top_k == 0 || in_dim == 0 || expert_mid_dim == 0)
    return 0;
  const uint32_t total_rows = n_tokens * top_k * expert_mid_dim;
  dim3 grid((total_rows + M3_BLOCK - 1) / M3_BLOCK, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_expert_gemm_gate_up_kernel<<<grid, block>>>(
      gate_out, up_out, (const char*)gate_data, (const char*)up_data,
      x, selected, wts, gate_scale, up_scale, n_tokens, top_k,
      in_dim, expert_mid_dim, n_experts,
      gate_row_bytes, up_row_bytes);
  return 1;
}

// ---- MoE Expert GEMM (down) ----
int m3_launch_moe_down(
    float* out, const void* down_data,
    const float* mid, const int32_t* selected, const float* down_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t expert_mid_dim, uint32_t out_dim, uint64_t down_row_bytes) {
  if (!out || !mid || !selected || n_tokens == 0) return 0;
  const uint32_t total_rows = n_tokens * top_k * out_dim;
  dim3 grid((total_rows + M3_BLOCK - 1) / M3_BLOCK, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_expert_gemm_down_kernel<<<grid, block>>>(
      out, (const char*)down_data, mid, selected, down_scale, n_tokens, top_k,
      expert_mid_dim, out_dim, down_row_bytes);
  return 1;
}

// ---- Shared Expert (SwiGLU) ----
int m3_launch_shared_gate_up(
    float* gate_out, float* up_out,
    const void* gate_w, const void* up_w,
    const float* x, uint32_t n_tokens, uint32_t in_dim, uint32_t ff_dim) {
  if (!gate_out || !up_out || !x || n_tokens == 0 || in_dim == 0 || ff_dim == 0)
    return 0;
  const uint32_t total = n_tokens * ff_dim;
  dim3 grid((total + M3_BLOCK - 1) / M3_BLOCK, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_shared_expert_gate_up_kernel<<<grid, block>>>(
      gate_out, up_out, (const float*)gate_w, (const float*)up_w,
      x, n_tokens, in_dim, ff_dim);
  return 1;
}

int m3_launch_shared_swiglu(
    float* mid_out, const float* gate, const float* up,
    uint32_t n_tokens, uint32_t ff_dim) {
  if (!mid_out || !gate || !up || n_tokens == 0) return 0;
  const uint32_t total = n_tokens * ff_dim;
  dim3 grid((total + M3_BLOCK - 1) / M3_BLOCK, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_shared_expert_swiglu_kernel<<<grid, block>>>(mid_out, gate, up,
                                                   n_tokens, ff_dim);
  return 1;
}

int m3_launch_shared_down(
    float* out, const void* down_w, const float* mid,
    uint32_t n_tokens, uint32_t ff_dim, uint32_t in_dim) {
  if (!out || !mid || n_tokens == 0) return 0;
  const uint32_t total = n_tokens * in_dim;
  dim3 grid((total + M3_BLOCK - 1) / M3_BLOCK, 1, 1);
  dim3 block(M3_BLOCK, 1, 1);
  m3_shared_expert_down_kernel<<<grid, block>>>(
      out, (const float*)down_w, mid, nullptr, n_tokens, ff_dim, in_dim);
  return 1;
}

}  // extern "C"

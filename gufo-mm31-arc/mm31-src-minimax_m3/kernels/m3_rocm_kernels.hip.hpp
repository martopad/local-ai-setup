#pragma once

// MiniMax M3.1 ROCm kernels: normalization, RoPE, attention, MoE, shared expert.
// Based on DeepSeek-V4 Flash patterns, adapted for MiniMax-M3.1 architecture.

#if __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>
#endif

// ---- Configuration constants for M3.1 ----
static constexpr uint32_t M3_N_LAYERS     = 60;
static constexpr uint32_t M3_N_EMBD       = 6144;
static constexpr uint32_t M3_N_HEADS      = 64;
static constexpr uint32_t M3_N_KV_HEADS   = 4;
static constexpr uint32_t M3_HEAD_DIM     = 128;
static constexpr uint32_t M3_ROPE_DIM     = 64;
static constexpr uint32_t M3_FF_DIM       = 12288;
static constexpr uint32_t M3_N_EXPERTS    = 128;
static constexpr uint32_t M3_N_EXPERT_USED = 4;
static constexpr uint32_t M3_N_SHARED_EXP  = 1;
static constexpr uint32_t M3_LEADING_DENSE = 3;
static constexpr float   M3_RMS_EPS       = 1e-6f;
static constexpr float   M3_EXPERT_SCALE  = 2.0f;
static constexpr uint32_t  M3_N_CTX_MAX     = 131072;
static constexpr float   M3_ROPE_FREQ_BASE = 1e7f;
static constexpr uint32_t  M3_TPH = 4;              // threads per query head (split head_dim)
static constexpr uint32_t  M3_DPL = M3_HEAD_DIM / M3_TPH;  // head_dim slices per lane (32)

// ---- RMSNorm kernel ----
__global__ static void m3_rmsnorm_kernel(
    float* out, const float* x, const float* weight,
    uint32_t n, uint32_t rows, float eps) {
  const uint32_t row = blockIdx.x;
  if (row >= rows) return;

  float sum = 0.0f;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    float v = x[row * n + i];
    sum += v * v;
  }

  // Reduce sum across threads
  __shared__ float spartial[256];
  spartial[threadIdx.x] = sum;
  __syncthreads();

  for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      spartial[threadIdx.x] += spartial[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float scale = rsqrtf(spartial[0] / (float)n + eps);

  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    out[row * n + i] = x[row * n + i] * scale * weight[i];
  }
}

// ---- RoPE kernel (YaRN, partial rotary) ----
// Implements YaRN scaling:
//   theta_scaled = theta * scale_factor^(head_dim/(head_dim-2))
//   r = ramp * (theta/orig_ctx)^(dim/(2*head_dim)) + (1-ramp) * (theta/theta_scaled)^(dim/(2*head_dim))
//   theta_final = freq_scale * theta_extrap * (1-ramp_mix) + theta_extrap * ramp_mix
//   mscale = attn_factor * (1 + 0.1 * log(1/freq_scale))

__device__ static float rope_yarn_ramp_dev(float low, float high, int i0) {
  float y = ((float)(i0 / 2) - low) / fmaxf(0.001f, high - low);
  return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__global__ static void m3_rope_kernel(
    float* x, uint32_t n_tok, uint32_t n_head,
    uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
    uint32_t n_ctx_orig, int inverse,
    float freq_base, float freq_scale,
    float ext_factor, float attn_factor,
    float beta_fast, float beta_slow,
    float eps, const float* norm_weight) {

  const uint32_t row = blockIdx.x;
  if (row >= n_tok * n_head) return;

  const uint32_t t = row / n_head;
  const uint32_t h = row % n_head;
  const uint32_t tid = threadIdx.x;

  // Apply RMSNorm first
  float sum = 0.0f;
  for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
    sum += x[row * head_dim + i] * x[row * head_dim + i];
  }
  __shared__ float spartial[256];
  spartial[tid] = sum;
  __syncthreads();
  for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) spartial[tid] += spartial[tid + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(spartial[0] / (float)head_dim + eps);
  for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
    x[row * head_dim + i] *= scale;
  }
  if (norm_weight) {
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
      x[row * head_dim + i] *= norm_weight[i];
    }
  }
  __syncthreads();

  const uint32_t n_nope = head_dim - n_rot;

  // Compute YaRN correction ranges for the ramp
  float corr0 = 0.0f, corr1 = 0.0f;
  if (ext_factor != 0.0f) {
    const float denom = 2.0f * logf(freq_base);
    corr0 = floorf((float)n_rot * logf((float)n_ctx_orig / (beta_fast * 2.0f * 3.14159265f)) / denom);
    corr1 = ceilf((float)n_rot * logf((float)n_ctx_orig / (beta_slow * 2.0f * 3.14159265f)) / denom);
    corr0 = fmaxf(0.0f, corr0);
    corr1 = fminf((float)(n_rot - 1), corr1);
  }

  // M3.1: partial rotary rotates the FIRST n_rot dims (NeoX split-half convention).
  // The remaining n_nope dims pass through unchanged.
  float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
  for (uint32_t pair = tid; pair < n_rot / 2; pair += blockDim.x) {
    const uint32_t i0 = pair;                          // 0, 1, 2, ..., n_rot/2-1
    const uint32_t i1 = pair + n_rot / 2;             // n_rot/2, n_rot/2+1, ..., n_rot-1

    // Base theta extrapolation
    float theta_extrap = (float)(pos0 + t) * powf(theta_scale, (float)pair);

    // YaRN interpolation: mix between original and extrapolated theta
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;

    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
      float ramp_mix = rope_yarn_ramp_dev(corr0, corr1, (int)i0) * ext_factor;
      // YaRN: r * orig + (1-r) * scaled  where r = ramp_mix
      theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
      mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    float* rotary = x + row * head_dim;
    if (inverse) {
      float c = cosf(theta) * mscale;
      float s = -sinf(theta) * mscale;
      float x0 = rotary[i0];
      float x1 = rotary[i1];
      rotary[i0] = x0 * c - x1 * s;
      rotary[i1] = x1 * c + x0 * s;
    } else {
      float c = cosf(theta) * mscale;
      float s = sinf(theta) * mscale;
      float x0 = rotary[i0];
      float x1 = rotary[i1];
      rotary[i0] = x0 * c - x1 * s;
      rotary[i1] = x1 * c + x0 * s;
    }
  }
}

// ---- Multi-head attention kernel (GQA, prefill) ----
__global__ static void m3_attention_prefill_kernel(
    float* out,            // [n_tok, head_count*head_dim]
    const float* q,       // [n_tok, head_count, head_dim]
    const float* k,       // [n_ctx, kv_head_count, head_dim]
    const float* v,       // [n_ctx, kv_head_count, head_dim]
    uint32_t n_tok, uint32_t n_ctx,
    uint32_t head_count, uint32_t kv_head_count, uint32_t head_dim,
    uint32_t pos0) {
  // One block per token; blockDim.x must be head_count*M3_TPH. Each group of
  // M3_TPH threads owns one query head and splits head_dim across the group.
  // Online (single-pass) softmax over the context, GQA via head->kv-head map.
  // Causal: query token t at absolute position pos0+t attends to context 0..pos0+t.
  const uint32_t t = blockIdx.x;
  if (t >= n_tok) return;
  const uint32_t last_ctx = pos0 + t;  // causal bound for this query
  const uint32_t tid = threadIdx.x;
  const uint32_t h = tid / M3_TPH;      // query head
  const uint32_t lane = tid % M3_TPH;   // which slice of head_dim
  if (h >= head_count) return;

  const uint32_t kv_group = head_count / kv_head_count;
  const uint32_t kh = h / kv_group;                       // GQA kv head
  const uint32_t dpl = head_dim / M3_TPH;
  const float scale = 1.0f / sqrtf((float)head_dim);

  const float* qh = q + (size_t)(t * head_count + h) * head_dim + lane * dpl;
  float qv[M3_DPL];
  #pragma unroll
  for (uint32_t d = 0; d < M3_DPL; d++) qv[d] = qh[d];

  const size_t kstride = (size_t)kv_head_count * head_dim;
  const float* kp = k + kh * head_dim + lane * dpl;
  const float* vp = v + kh * head_dim + lane * dpl;

  float m = -1e30f, S = 1.0f;
  float O[M3_DPL];
  #pragma unroll
  for (uint32_t d = 0; d < M3_DPL; d++) O[d] = 0.0f;

  __shared__ float red[M3_N_HEADS * M3_TPH];
  for (uint32_t ctx = 0; ctx <= last_ctx && ctx < n_ctx; ctx++) {
    const float* kctx = kp + (size_t)ctx * kstride;
    float part = 0.0f;
    #pragma unroll
    for (uint32_t d = 0; d < M3_DPL; d++) part += qv[d] * kctx[d];
    red[(h * M3_TPH) + lane] = part;
    __syncthreads();
    float score = 0.0f;
    #pragma unroll
    for (uint32_t l = 0; l < M3_TPH; l++) score += red[(h * M3_TPH) + l];
    score *= scale;
    const float m_new = fmaxf(m, score);
    const float rescale = expf(m - m_new);
    const float p = expf(score - m_new);
    S = S * rescale + p;
    m = m_new;
    const float* vctx = vp + (size_t)ctx * kstride;
    #pragma unroll
    for (uint32_t d = 0; d < M3_DPL; d++) O[d] = O[d] * rescale + p * vctx[d];
    __syncthreads();  // all threads finish reading red before next ctx overwrites
  }
  const float inv = 1.0f / S;
  float* oh = out + (size_t)(t * head_count + h) * head_dim + lane * dpl;
  #pragma unroll
  for (uint32_t d = 0; d < M3_DPL; d++) oh[d] = O[d] * inv;
}
// ---- Router kernel (softmax gating, top-k) ----
__device__ static float m3_softplus(float x) {
  return x > 20.0f ? x : logf(1.0f + expf(x));
}

__global__ static void m3_router_kernel(
    int32_t* selected,   // [n_tok, top_k]
    float* weights,       // [n_tok, top_k]
    const float* logits,  // [n_tok, n_experts]
    uint32_t n_tok, uint32_t n_experts, uint32_t top_k) {

  const uint32_t t = blockIdx.x * blockDim.y + threadIdx.y;
  if (t >= n_tok) return;

  const uint32_t lane = threadIdx.x;

  // For each token, compute expert scores and select top-k
  // Use a block-level approach: each block handles one token
  __shared__ float scores[M3_N_EXPERTS];
  __shared__ int32_t idxs[M3_N_EXPERTS];

  // Load scores for this token (block-wide parallel). M3.1 uses sigmoid
  // gating with NO extra scale (host runner: w = 1/(1+exp(-score))).
  for (uint32_t e = lane; e < n_experts; e += blockDim.x) {
    scores[e] = logits[t * n_experts + e];
    idxs[e] = (int32_t)e;
  }
  __syncthreads();

  // Top-k selection using selection sort (top_k=4, feasible for small k)
  for (uint32_t k = 0; k < top_k; k++) {
    float best_score = -1e30f;
    int32_t best_idx = -1;

    for (uint32_t e = lane; e < n_experts; e += blockDim.x) {
      if (scores[e] > best_score && idxs[e] >= 0) {
        best_score = scores[e];
        best_idx = idxs[e];
      }
    }

    // Warp-level reduce to find best
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
      float other_score = __shfl_down_sync(0xFFFFFFFFull, best_score, mask);
      int32_t other_idx = __shfl_down_sync(0xFFFFFFFFull, best_idx, mask);
      if (other_score > best_score) {
        best_score = other_score;
        best_idx = other_idx;
      }
    }

    if (lane == 0) {
      selected[t * top_k + k] = best_idx;
      weights[t * top_k + k] = 1.0f / (1.0f + expf(-best_score));  // sigmoid gate
      if (best_idx >= 0) idxs[best_idx] = -1; // mask selected expert
    }
    __syncthreads();
  }
}

// ---- Expert GEMM: dequantize Q3_K on-device + rocWMMA GEMM ----
// Handles UD-Q3_K_XL expert tensors by dequantizing blocks on-the-fly
// and using rocWMMA for the matrix multiply.

// Q3_K block layout (256 elements per block, 110 bytes)
// ---- Correct Q3_K dequant (device mirror of gufo core ggml_dequant.cpp) ----
// Q3_K block = 256 elements / 110 bytes: hmask[32] + qs[64] + scales[12] + d(u16).
struct m3_block_q3_k {
  std::uint8_t hmask[32];
  std::uint8_t qs[64];
  std::uint8_t scales[12];
  std::uint16_t d;
};
static_assert(sizeof(m3_block_q3_k) == 110, "m3_block_q3_K must be 110 bytes");

__device__ __forceinline__ static float m3_fp16_to_float(std::uint16_t h) {
  const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  if (exp == 0) {
    if (mant == 0) {
      float z = 0.0f;
      return (h & 0x8000u) ? -z : z;
    }
    const float f = (static_cast<float>(mant) / 1024.0f) * ldexpf(1.0f, -14);
    return (h & 0x8000u) ? -f : f;
  }
  if (exp == 31) {
    std::uint32_t val = sign | 0x7F800000u | (mant << 13);
    float f;
    *reinterpret_cast<std::uint32_t*>(&f) = val;
    return f;
  }
  std::uint32_t val = sign | (((exp + 127 - 15) << 23) | (mant << 13));
  float f;
  *reinterpret_cast<std::uint32_t*>(&f) = val;
  return f;
}

// One of the 16 per-sub-block scales for a Q3_K block (mirrors UnpackQ3Scales).
__device__ __forceinline__ static int m3_q3_scale(const std::uint8_t* packed,
                                                  std::uint32_t index) {
  const auto low =
      index < 8 ? (packed[index] & 0x0Fu) : ((packed[index - 8] >> 4) & 0x0Fu);
  const auto high =
      (packed[8 + (index % 4)] >> (2u * (index / 4))) & 0x03u;
  return static_cast<int>(low | (high << 4u)) - 32;
}

// Dequantize element `index` (0..255) of a Q3_K block (mirrors Q3Value).
__device__ __forceinline__ static float m3_q3_value(const m3_block_q3_k* blk,
                                                    std::uint32_t index) {
  const std::uint32_t half = index / 128;
  const std::uint32_t within_half = index % 128;
  const std::uint32_t scale_pair = within_half / 32;
  const std::uint32_t lane = within_half % 32;
  const std::uint32_t quant_index = (half * 32) + lane;
  const std::uint32_t shift = 2u * scale_pair;
  const std::uint32_t high_mask = 1u << ((half * 4) + scale_pair);
  const int low = static_cast<int>((blk->qs[quant_index] >> shift) & 0x03u);
  const int quant =
      low - (static_cast<int>(blk->hmask[lane] & high_mask) ? 0 : 4);
  const std::uint32_t scale_index =
      (half * 8) + (scale_pair * 2) + (lane / 16);
  return m3_fp16_to_float(blk->d) *
         static_cast<float>(m3_q3_scale(blk->scales, scale_index)) *
         static_cast<float>(quant);
}

// Expert gate+up GEMM: for each (token, topk-slot), one thread computes one
// expert_mid_dim row: out[row] = sum_{k} x[tok,k] * W[expert, row, k].
// W is Q3_K over the k axis (in_dim elements = in_dim/256 blocks of 110 B).
__global__ static void m3_expert_gemm_gate_up_kernel(
    float* gate_out,
    float* up_out,
    const char* gate_base,  // [n_experts, expert_mid_dim, in_dim] Q3_K
    const char* up_base,    // [n_experts, expert_mid_dim, in_dim] Q3_K
    const float* x,        // [n_tokens, in_dim] F32
    const int32_t* selected,  // [n_tokens, top_k]
    const float* wts,        // [n_tokens, top_k]
    const float* gate_scale, const float* up_scale,  // [n_experts] per-expert weight scale
    uint32_t n_tokens, uint32_t top_k,
    uint32_t in_dim, uint32_t expert_mid_dim,
    uint32_t n_experts,
    uint64_t gate_row_bytes, uint64_t up_row_bytes) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_rows = n_tokens * top_k * expert_mid_dim;
  if (gid >= total_rows) return;

  const uint32_t tok = gid / (top_k * expert_mid_dim);
  const uint32_t slot = (gid / expert_mid_dim) % top_k;
  const uint32_t row = gid % expert_mid_dim;

  const int32_t expert_idx = selected[tok * top_k + slot];
  if (expert_idx < 0 || expert_idx >= (int32_t)n_experts) {
    gate_out[gid] = 0.0f;
    up_out[gid] = 0.0f;
    return;
  }
  const uint32_t expert = (uint32_t)expert_idx;

  const float* xr = x + tok * in_dim;
  const char* gr =
      gate_base + expert * (uint64_t)expert_mid_dim * gate_row_bytes +
      row * gate_row_bytes;
  const char* ur =
      up_base + expert * (uint64_t)expert_mid_dim * up_row_bytes +
      row * up_row_bytes;

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  const uint32_t nb = in_dim / 256u;  // Q3_K: 256 elements per 110-byte block

  for (uint32_t b = 0; b < nb; b++) {
    const m3_block_q3_k* gblk = (const m3_block_q3_k*)(gr + b * 110u);
    const m3_block_q3_k* ublk = (const m3_block_q3_k*)(ur + b * 110u);
    #pragma unroll 4
    for (uint32_t i = 0; i < 256u; i++) {
      const float xv = xr[b * 256u + i];
      gate_acc += m3_q3_value(gblk, i) * xv;
      up_acc += m3_q3_value(ublk, i) * xv;
    }
  }

  gate_out[gid] = gate_acc * gate_scale[expert];
  up_out[gid] = up_acc * up_scale[expert];
}

// Expert down GEMM: out[row] = sum_{j} mid[tok,slot,j] * W[expert, row, j],
// W is Q3_K over the j axis (expert_mid_dim elements = expert_mid_dim/256 blocks).
__global__ static void m3_expert_gemm_down_kernel(
    float* out,
    const char* down_base,  // [n_experts, out_dim, expert_mid_dim] Q3_K
    const float* mid,       // [n_tokens * top_k, expert_mid_dim] F32
    const int32_t* selected,
    const float* down_scale,  // [n_experts] per-expert weight scale
    uint32_t n_tokens, uint32_t top_k,
    uint32_t expert_mid_dim, uint32_t out_dim,
    uint64_t down_row_bytes) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_rows = n_tokens * top_k * out_dim;
  if (gid >= total_rows) return;

  const uint32_t tok = gid / (top_k * out_dim);
  const uint32_t slot = (gid / out_dim) % top_k;
  const uint32_t row = gid % out_dim;

  const int32_t expert_idx = selected[tok * top_k + slot];
  if (expert_idx < 0 || expert_idx >= (int32_t)M3_N_EXPERTS) {
    out[gid] = 0.0f;
    return;
  }
  const uint32_t expert = (uint32_t)expert_idx;

  const char* dr = down_base + expert * (uint64_t)out_dim * down_row_bytes +
                  row * down_row_bytes;
  const float* mr = mid + (tok * top_k + slot) * expert_mid_dim;

  float acc = 0.0f;
  const uint32_t nb = expert_mid_dim / 256u;

  for (uint32_t b = 0; b < nb; b++) {
    const m3_block_q3_k* dblk = (const m3_block_q3_k*)(dr + b * 110u);
    #pragma unroll 4
    for (uint32_t i = 0; i < 256u; i++) {
      acc += m3_q3_value(dblk, i) * mr[b * 256u + i];
    }
  }

  out[gid] = acc * down_scale[expert];
}

// ---- Correct Q4_K dequant (device mirror of gufo core ggml_dequant.cpp) ----
// Q4_K block = 256 elements / 144 bytes: d(u16) + dmin(u16) + scales[12] + qs[128].
struct m3_block_q4_k {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(m3_block_q4_k) == 144, "m3_block_q4_K must be 144 bytes");

__device__ __forceinline__ static void m3_q4_scale_min(
    std::uint32_t index, const std::uint8_t* packed, std::uint8_t& scale,
    std::uint8_t& minimum) {
  if (index < 4) {
    scale = packed[index] & 0x3Fu;
    minimum = packed[index + 4] & 0x3Fu;
  } else {
    scale = static_cast<std::uint8_t>(
        (packed[index + 4] & 0x0Fu) | ((packed[index - 4] >> 6) << 4));
    minimum = static_cast<std::uint8_t>(
        (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4));
  }
}

__device__ __forceinline__ static float m3_q4_value(const m3_block_q4_k* blk,
                                                    std::uint32_t index) {
  const std::uint32_t group = index / 32;
  const std::uint32_t pair = group / 2;
  const bool high_nibble = (group & 1u) != 0;
  const std::uint32_t lane = index % 32;
  const std::uint8_t packed = blk->qs[(pair * 32) + lane];
  const std::uint8_t quant = high_nibble ? (packed >> 4) : (packed & 0x0Fu);
  std::uint8_t scale = 0, minimum = 0;
  m3_q4_scale_min(group, blk->scales, scale, minimum);
  return m3_fp16_to_float(blk->d) * static_cast<float>(scale) *
             static_cast<float>(quant) -
         m3_fp16_to_float(blk->dmin) * static_cast<float>(minimum);
}

// Q4_K expert gate+up GEMM (mirror of the Q3_K version, m3_q4_value dequant).
__global__ static void m3_expert_gemm_gate_up_kernel_q4k(
    float* gate_out,
    float* up_out,
    const char* gate_base,
    const char* up_base,
    const float* x,
    const int32_t* selected,
    const float* wts,
    const float* gate_scale, const float* up_scale,  // [n_experts] per-expert weight scale
    uint32_t n_tokens, uint32_t top_k,
    uint32_t in_dim, uint32_t expert_mid_dim,
    uint32_t n_experts,
    uint64_t gate_row_bytes, uint64_t up_row_bytes) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_rows = n_tokens * top_k * expert_mid_dim;
  if (gid >= total_rows) return;

  const uint32_t tok = gid / (top_k * expert_mid_dim);
  const uint32_t slot = (gid / expert_mid_dim) % top_k;
  const uint32_t row = gid % expert_mid_dim;

  const int32_t expert_idx = selected[tok * top_k + slot];
  if (expert_idx < 0 || expert_idx >= (int32_t)n_experts) {
    gate_out[gid] = 0.0f;
    up_out[gid] = 0.0f;
    return;
  }
  const uint32_t expert = (uint32_t)expert_idx;

  const float* xr = x + tok * in_dim;
  const char* gr =
      gate_base + expert * (uint64_t)expert_mid_dim * gate_row_bytes +
      row * gate_row_bytes;
  const char* ur =
      up_base + expert * (uint64_t)expert_mid_dim * up_row_bytes +
      row * up_row_bytes;

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  const uint32_t nb = in_dim / 256u;  // Q4_K: 256 elems / 144-byte block

  for (uint32_t b = 0; b < nb; b++) {
    const m3_block_q4_k* gblk = (const m3_block_q4_k*)(gr + b * 144u);
    const m3_block_q4_k* ublk = (const m3_block_q4_k*)(ur + b * 144u);
    #pragma unroll 4
    for (uint32_t i = 0; i < 256u; i++) {
      const float xv = xr[b * 256u + i];
      gate_acc += m3_q4_value(gblk, i) * xv;
      up_acc += m3_q4_value(ublk, i) * xv;
    }
  }

  gate_out[gid] = gate_acc * gate_scale[expert];
  up_out[gid] = up_acc * up_scale[expert];
}

// Q4_K expert down GEMM.
__global__ static void m3_expert_gemm_down_kernel_q4k(
    float* out,
    const char* down_base,
    const float* mid,
    const int32_t* selected,
    const float* down_scale,  // [n_experts] per-expert weight scale
    uint32_t n_tokens, uint32_t top_k,
    uint32_t expert_mid_dim, uint32_t out_dim,
    uint64_t down_row_bytes) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_rows = n_tokens * top_k * out_dim;
  if (gid >= total_rows) return;

  const uint32_t tok = gid / (top_k * out_dim);
  const uint32_t slot = (gid / out_dim) % top_k;
  const uint32_t row = gid % out_dim;

  const int32_t expert_idx = selected[tok * top_k + slot];
  if (expert_idx < 0 || expert_idx >= (int32_t)M3_N_EXPERTS) {
    out[gid] = 0.0f;
    return;
  }
  const uint32_t expert = (uint32_t)expert_idx;

  const char* dr = down_base + expert * (uint64_t)out_dim * down_row_bytes +
                  row * down_row_bytes;
  const float* mr = mid + (tok * top_k + slot) * expert_mid_dim;

  float acc = 0.0f;
  const uint32_t nb = expert_mid_dim / 256u;

  for (uint32_t b = 0; b < nb; b++) {
    const m3_block_q4_k* dblk = (const m3_block_q4_k*)(dr + b * 144u);
    #pragma unroll 4
    for (uint32_t i = 0; i < 256u; i++) {
      acc += m3_q4_value(dblk, i) * mr[b * 256u + i];
    }
  }

  out[gid] = acc * down_scale[expert];
}

// ---- Shared expert kernel (SwiGLU: mid = sigmoid(gate*x) * (up*x), out = down*mid) ----
// Applies to ALL tokens (not just MoE tokens).

__global__ static void m3_shared_expert_gate_up_kernel(
    float* gate_out,
    float* up_out,
    const float* gate_w,   // [in_dim, ff_dim] F16
    const float* up_w,     // [in_dim, ff_dim] F16
    const float* x,        // [n_tokens, in_dim] F16
    uint32_t n_tokens, uint32_t in_dim, uint32_t ff_dim) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = n_tokens * ff_dim;
  if (gid >= total) return;

  const uint32_t tok = gid / ff_dim;
  const uint32_t row = gid % ff_dim;

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  const float* xr = x + tok * in_dim;

  for (uint32_t i = 0; i < in_dim; i++) {
    gate_acc += gate_w[row * in_dim + i] * xr[i];
    up_acc += up_w[row * in_dim + i] * xr[i];
  }

  gate_out[gid] = gate_acc;
  up_out[gid] = up_acc;
}

__global__ static void m3_shared_expert_swiglu_kernel(
    float* mid_out,       // [n_tokens, ff_dim] F32
    const float* gate,    // [n_tokens, ff_dim] F32
    const float* up,      // [n_tokens, ff_dim] F32
    uint32_t n_tokens, uint32_t ff_dim) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = n_tokens * ff_dim;
  if (gid >= total) return;

  float g = gate[gid];
  float u = up[gid];
  // SwiGLU: sigmoid(g) * u  (gate already has sigmoid applied if needed)
  float gate_s = 1.0f / (1.0f + expf(-g));
  mid_out[gid] = gate_s * u;
}

__global__ static void m3_shared_expert_down_kernel(
    float* out,           // [n_tokens, in_dim] F32
    const float* down_w,  // [ff_dim, in_dim] F16
    const float* mid,     // [n_tokens, ff_dim] F32
    const float* x,       // [n_tokens, in_dim] F16 (for residual)
    uint32_t n_tokens, uint32_t ff_dim, uint32_t in_dim) {

  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = n_tokens * in_dim;
  if (gid >= total) return;

  const uint32_t tok = gid / in_dim;
  const uint32_t row = gid % in_dim;

  float acc = 0.0f;
  const float* mr = mid + tok * ff_dim;

  for (uint32_t i = 0; i < ff_dim; i++) {
    acc += down_w[row * ff_dim + i] * mr[i];
  }

  out[gid] = acc;  // Caller adds residual
}

// ---- Generic GEMM kernels (Q8_0 weights + F32 weights) ----
// out[n,m] = sum_k x[n,k] * W[m,k];  W dims [K, M] (GGUF dim0=K innermost).
// Q8_0 weight rows: K/32 blocks of 34 bytes each (f16 d + 32 int8).
struct m3_block_q8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(m3_block_q8_0) == 34, "m3_block_q8_0 must be 34 bytes");

__global__ static void m3_gemm_q80_kernel(
    float* out,
    const float* x,      // [n_rows, K] F32
    const char* W,       // [K, M] Q8_0 (dim0=K innermost)
    uint32_t n_rows, uint32_t K, uint32_t M) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = n_rows * M;
  if (gid >= total) return;
  const uint32_t n = gid / M;
  const uint32_t m = gid % M;
  const float* xr = x + (size_t)n * K;
  const char* wr = W + (size_t)m * ((K / 32u) * 34u);
  float acc = 0.0f;
  const uint32_t nb = K / 32u;
  for (uint32_t b = 0; b < nb; b++) {
    const m3_block_q8_0* blk = (const m3_block_q8_0*)(wr + b * 34u);
    const float d = m3_fp16_to_float(blk->d);
    #pragma unroll 8
    for (uint32_t i = 0; i < 32u; i++) {
      acc += xr[b * 32u + i] * (d * static_cast<float>(blk->qs[i]));
    }
  }
  out[gid] = acc;
}

__global__ static void m3_gemm_f32_kernel(
    float* out,
    const float* x,      // [n_rows, K] F32
    const float* W,      // [K, M] F32 (dim0=K innermost)
    uint32_t n_rows, uint32_t K, uint32_t M) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = n_rows * M;
  if (gid >= total) return;
  const uint32_t n = gid / M;
  const uint32_t m = gid % M;
  const float* xr = x + (size_t)n * K;
  const float* wr = W + (size_t)m * K;
  float acc = 0.0f;
  for (uint32_t k = 0; k < K; k++) {
    acc += xr[k] * wr[k];
  }
  out[gid] = acc;
}

// ---- Host-side kernel launch helpers ----

inline void launch_rmsnorm(
    float* out, const float* x, const float* weight,
    uint32_t n, uint32_t rows, float eps) {
  const uint32_t threads = 256;
  m3_rmsnorm_kernel<<<rows, threads>>>(out, x, weight, n, rows, eps);
}

inline void launch_rope(
    float* x, uint32_t n_tok, uint32_t n_head,
    uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
    uint32_t n_ctx_orig, int inverse,
    float freq_base, float freq_scale,
    float ext_factor, float attn_factor,
    float beta_fast, float beta_slow,
    float eps, const float* norm_weight) {
  const uint32_t threads = 256;
  const uint32_t blocks = n_tok * n_head;  // one block per token/head row
  m3_rope_kernel<<<blocks, threads>>>(
      x, n_tok, n_head, head_dim, n_rot, pos0, n_ctx_orig, inverse,
      freq_base, freq_scale, ext_factor, attn_factor,
      beta_fast, beta_slow, eps, norm_weight);
}

inline void launch_router(
    int32_t* selected, float* weights, const float* logits,
    uint32_t n_tok, uint32_t n_experts, uint32_t top_k) {
  const dim3 threads(32, 1);   // one 32-thread warp per token (block-wide reduction)
  const uint32_t blocks = n_tok;
  m3_router_kernel<<<blocks, threads>>>(selected, weights, logits, n_tok, n_experts, top_k);
}

// Launch expert gate+up computation for MoE tokens
inline void launch_moe_gate_up(
    float* gate_out, float* up_out,
    const char* gate_base, const char* up_base,
    const float* x, const int32_t* selected, const float* wts,
    const float* gate_scale, const float* up_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t in_dim, uint32_t expert_mid_dim, uint32_t n_experts,
    uint64_t gate_row_bytes, uint64_t up_row_bytes) {
  const uint32_t total_rows = n_tokens * top_k * expert_mid_dim;
  const uint32_t blocks = (total_rows + 255) / 256;
  m3_expert_gemm_gate_up_kernel<<<blocks, 256>>>(
      gate_out, up_out, gate_base, up_base, x, selected, wts, gate_scale, up_scale,
      n_tokens, top_k, in_dim, expert_mid_dim, n_experts,
      gate_row_bytes, up_row_bytes);
}

// Launch expert down projection
inline void launch_moe_down(
    float* out, const char* down_base, const float* mid,
    const int32_t* selected, const float* down_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t expert_mid_dim, uint32_t out_dim,
    uint64_t down_row_bytes) {
  const uint32_t total_rows = n_tokens * top_k * out_dim;
  const uint32_t blocks = (total_rows + 255) / 256;
  m3_expert_gemm_down_kernel<<<blocks, 256>>>(
      out, down_base, mid, selected, down_scale,
      n_tokens, top_k, expert_mid_dim, out_dim, down_row_bytes);
}

// Q4_K variants (mixed-quant: blk 3-9 use Q4_K experts).
inline void launch_moe_gate_up_q4k(
    float* gate_out, float* up_out,
    const char* gate_base, const char* up_base,
    const float* x, const int32_t* selected, const float* wts,
    const float* gate_scale, const float* up_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t in_dim, uint32_t expert_mid_dim, uint32_t n_experts,
    uint64_t gate_row_bytes, uint64_t up_row_bytes) {
  const uint32_t total_rows = n_tokens * top_k * expert_mid_dim;
  const uint32_t blocks = (total_rows + 255) / 256;
  m3_expert_gemm_gate_up_kernel_q4k<<<blocks, 256>>>(
      gate_out, up_out, gate_base, up_base, x, selected, wts, gate_scale, up_scale,
      n_tokens, top_k, in_dim, expert_mid_dim, n_experts,
      gate_row_bytes, up_row_bytes);
}

inline void launch_moe_down_q4k(
    float* out, const char* down_base, const float* mid,
    const int32_t* selected, const float* down_scale,
    uint32_t n_tokens, uint32_t top_k,
    uint32_t expert_mid_dim, uint32_t out_dim,
    uint64_t down_row_bytes) {
  const uint32_t total_rows = n_tokens * top_k * out_dim;
  const uint32_t blocks = (total_rows + 255) / 256;
  m3_expert_gemm_down_kernel_q4k<<<blocks, 256>>>(
      out, down_base, mid, selected, down_scale,
      n_tokens, top_k, expert_mid_dim, out_dim, down_row_bytes);
}

// Launch shared expert (all tokens): gate+up
inline void launch_shared_gate_up(
    float* gate_out, float* up_out,
    const float* gate_w, const float* up_w,
    const float* x, uint32_t n_tokens, uint32_t in_dim, uint32_t ff_dim) {
  const uint32_t total = n_tokens * ff_dim;
  const uint32_t blocks = (total + 255) / 256;
  m3_shared_expert_gate_up_kernel<<<blocks, 256>>>(
      gate_out, up_out, gate_w, up_w, x, n_tokens, in_dim, ff_dim);
}

// Launch shared expert SwiGLU
inline void launch_shared_swiglu(
    float* mid_out, const float* gate, const float* up,
    uint32_t n_tokens, uint32_t ff_dim) {
  const uint32_t total = n_tokens * ff_dim;
  const uint32_t blocks = (total + 255) / 256;
  m3_shared_expert_swiglu_kernel<<<blocks, 256>>>(
      mid_out, gate, up, n_tokens, ff_dim);
}

// Launch shared expert down
inline void launch_shared_down(
    float* out, const float* down_w, const float* mid,
    uint32_t n_tokens, uint32_t ff_dim, uint32_t in_dim) {
  const uint32_t total = n_tokens * in_dim;
  const uint32_t blocks = (total + 255) / 256;
  m3_shared_expert_down_kernel<<<blocks, 256>>>(
      out, down_w, mid, nullptr, n_tokens, ff_dim, in_dim);
}

// Note: M3.1 uses UD-Q3_K_XL quantized expert tensors. The kernels above
// implement on-device dequantization following the Q3_K block format.
// In practice, the expert tensors should be dequantized on the host before
// kernel launch for better performance (similar to how DS4 handles Q8_0).
// The rocWMMA-based approach would provide better throughput for the full
// GEMM but requires shared memory staging of both operands.

// Generic GEMM launchers.
inline void launch_gemm_q80(
    float* out, const float* x, const char* W,
    uint32_t n_rows, uint32_t K, uint32_t M) {
  const uint32_t total = n_rows * M;
  const uint32_t blocks = (total + 255) / 256;
  m3_gemm_q80_kernel<<<blocks, 256>>>(out, x, W, n_rows, K, M);
}

inline void launch_gemm_f32(
    float* out, const float* x, const float* W,
    uint32_t n_rows, uint32_t K, uint32_t M) {
  const uint32_t total = n_rows * M;
  const uint32_t blocks = (total + 255) / 256;
  m3_gemm_f32_kernel<<<blocks, 256>>>(out, x, W, n_rows, K, M);
}

#include "src/models/minimax_m3/runner.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/sampling.hpp"
#include "gufo/ext/text.hpp"

#include "src/core/quant/ggml_dequant.hpp"
using gufo::quant::DequantizeQ4_K;
using gufo::quant::DequantizeQ3_K;
using gufo::quant::DequantizeQ8_0;
using gufo::quant::DequantizeQ4_0;
#include "src/models/minimax_m3/probe.hpp"
#include "src/models/minimax_m3/model_data.hpp"
#include "src/models/minimax_m3/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
#endif

namespace gufo::models::minimax_m3 {

namespace {

// IEEE 754 half-precision to float conversion (standalone, no HIP dependency)
static inline float fp16_to_f32(std::uint16_t h) {
  std::uint32_t sign = (h >> 15) & 1;
  std::uint32_t exp  = (h >> 10) & 0x1f;
  std::uint32_t frac = h & 0x3ff;
  if (exp == 0) {
    if (frac == 0) return static_cast<float>((sign ? -1 : 1) * 0.0);
    exp = 1;
  } else if (exp == 0x1f) {
    return static_cast<float>((sign ? -1 : 1) * (frac ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity()));
  }
  exp = exp + (127 - 15);
  std::uint32_t result = (sign << 31) | (exp << 23) | (frac << 13);
  float f;
  std::memcpy(&f, &result, sizeof(f));
  return f;
}

// Per-quant-type block sizes (bytes per 32-element block)
static size_t quant_block_bytes(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ4_K: return 144;
    case core::GgmlType::kQ3_K: return 110;
    case core::GgmlType::kQ8_0: return 34;
    case core::GgmlType::kQ4_0: return 18;
    default: return 0;
  }
}

// Elements per quant block, per type (Q4_K = 256, the K-quants = 32).
static size_t quant_elem_per_block(core::GgmlType t) {
  switch (t) {
    case core::GgmlType::kQ4_K: return 256;
    case core::GgmlType::kQ3_K: return 32;
    case core::GgmlType::kQ8_0: return 32;
    case core::GgmlType::kQ4_0: return 32;
    default: return 32;
  }
}

// Byte offset within a quant tensor for a given element offset. A quant block of
// quant_elem_per_block elements occupies quant_block_bytes bytes, so the byte
// offset is (elem_offset / elems_per_block) * block_bytes. (elem_offset is always
// a whole multiple of the per-type block size for the tensors used here.)
static size_t dequant_byte_offset(core::GgmlType t, size_t elem_offset) {
  switch (t) {
    case core::GgmlType::kF32: return elem_offset * 4u;
    case core::GgmlType::kF16: return elem_offset * 2u;
    default: {
      size_t epb = quant_elem_per_block(t);
      size_t bb = quant_block_bytes(t);
      if (bb == 0) return elem_offset * 4u;  // unknown: treat as F32
      return (elem_offset / epb) * bb;
    }
  }
}

// Dequant `count` elements (a multiple of 32) starting at `src` into `dst`.
// src points at the raw quant bytes (already offset to the element range).
static void dequant_range(core::GgmlType t, const std::uint8_t* src, float* dst, size_t count) {
  if (count == 0 || !src || !dst) return;
  switch (t) {
    case core::GgmlType::kF32:
      memcpy(dst, src, count * sizeof(float));
      return;
    case core::GgmlType::kF16: {
      const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(src);
      for (size_t i = 0; i < count; i++) dst[i] = fp16_to_f32(p[i]);
      return;
    }
    case core::GgmlType::kQ4_K: DequantizeQ4_K(src, dst, count); return;
    case core::GgmlType::kQ3_K: DequantizeQ3_K(src, dst, count); return;
    case core::GgmlType::kQ8_0: DequantizeQ8_0(src, dst, count); return;
    case core::GgmlType::kQ4_0: DequantizeQ4_0(src, dst, count); return;
    default: break;
  }
}

static std::vector<float> dequant_tensor(const TensorMeta* meta) {
  if (!meta || !meta->data || !meta->sized) return {};
  size_t n = 1;
  for (size_t d = 0; d < meta->dimensions.size(); d++) n *= meta->dimensions[d];
  std::vector<float> result(n);
  dequant_range(meta->type, static_cast<const std::uint8_t*>(meta->data), result.data(), n);
  return result;
}
// GEMM: out[m x n] = a[m x k] x b[k x n]
static void gemm_f16(float* out, const float* a, const float* b, int m, int n, int k) {
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      float sum = 0.0f;
      for (int p = 0; p < k; p++) sum += a[i * k + p] * b[j * k + p];
      out[i * n + j] = sum;
    }
}

// SwiGLU: out = sigmoid(gate) * up
static void swiglu_forward(const float* gate, const float* up, float* out, int n, float alpha=1.702f, float limit=7.0f) {
  for (int i = 0; i < n; i++) {
    float g = gate[i];
    if (g > limit) g = limit;
    if (g < -limit) g = -limit;
    g = 1.0f / (1.0f + std::exp(-alpha * g));
    out[i] = g * up[i];
  }
}

// Partial rotary embedding
static void rope_partial(float* x, int n_tok, int head_dim, int n_rot, int pos0, float freq_base) {
  int n_nope = head_dim - n_rot;
  for (int t = 0; t < n_tok; t++) {
    for (int r = 0; r < n_rot / 2; r++) {
      float theta = freq_base * pow(1e-4f, static_cast<float>(r) / static_cast<float>(n_rot / 2));
      float c = cosf((pos0 + t) * theta);
      float s = sinf((pos0 + t) * theta);
      int i = r * 2;
      float* tail = x + t * head_dim + n_nope;
      float x0 = tail[i], x1 = tail[i + 1];
      tail[i] = x0 * c - x1 * s;
      tail[i + 1] = x0 * s + x1 * c;
    }
  }
}

// GQA attention (host)
static void attention_gqa_host(const float* q, const float* k, const float* v,
                               float* out, int n_tok, int n_ctx,
                               int head_count, int kv_head_count, int head_dim) {
  for (int t = 0; t < n_tok; t++) {
    float score_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    int kv_group_size = head_count / kv_head_count;
    std::vector<float> max_v(head_count, -1e30f);
    std::vector<float> sum_v(head_count, 1.0f);

    for (int ctx = 0; ctx < n_ctx; ctx++) {
      for (int h = 0; h < head_count; h++) {
        int kh = h / kv_group_size;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) {
          dot += q[t * head_count * head_dim + h * head_dim + d] *
                 k[ctx * kv_head_count * head_dim + kh * head_dim + d];
        }
        dot *= score_scale;
        float old_max = max_v[h];
        float new_max = fmaxf(old_max, dot);
        float re_scale = expf(old_max - new_max);
        sum_v[h] = sum_v[h] * re_scale + expf(dot - new_max);
        max_v[h] = new_max;
      }
    }

    for (int h = 0; h < head_count; h++) {
      for (int d = 0; d < head_dim; d++) {
        float acc = 0.0f;
        for (int ctx = 0; ctx < n_ctx; ctx++) {
          int kh = h / kv_group_size;
          float dot = 0.0f;
          for (int dd = 0; dd < head_dim; dd++) {
            dot += q[t * head_count * head_dim + h * head_dim + dd] *
                   k[ctx * kv_head_count * head_dim + kh * head_dim + dd];
          }
          dot *= score_scale;
          float prob = expf(dot - max_v[h]) / sum_v[h];
          acc += prob * v[ctx * kv_head_count * head_dim + kh * head_dim + d];
        }
        out[t * head_count * head_dim + h * head_dim + d] = acc;
      }
    }
  }
}

}  // namespace

MinimaxM3TextRunner::MinimaxM3TextRunner(
    std::shared_ptr<const core::GgufReader> reader, MinimaxM3Config config,
    MinimaxM3Inventory inventory, ext::TextRunnerResourceClaim claim,
    std::uint32_t max_context)
    : reader_(std::move(reader)), config_(std::move(config)),
      inventory_(std::move(inventory)), claim_(std::move(claim)),
      max_context_(max_context) {}

std::unique_ptr<ext::TextRunnerState> MinimaxM3TextRunner::CreateState()
    const {
  return std::make_unique<MinimaxM3RunnerState>();
}

void MinimaxM3TextRunner::SetupPipeline(const ext::TextRunnerOptions& options) {
  transport_ = options.tp_transport;
  if (!transport_) return;
  tcp_ = dynamic_cast<M3TcpTransport*>(transport_.get());
  rank_ = transport_->rank();
  world_ = transport_->world_size();
  if (world_ < 2) return;
  const uint32_t n_layer = config_.block_count;
  const uint32_t split = n_layer / 2;
  lo_ = (rank_ == 0) ? 0 : split;
  hi_ = (rank_ == 0) ? (split - 1) : (n_layer - 1);
  auto owns = [&](const std::string& name, uint32_t& il) -> bool {
    il = 0;
    if (name.rfind("blk.", 0) == 0) {
      uint32_t v = 0;
      std::sscanf(name.c_str() + 4, "%u", &v);
      il = v;
      return (rank_ == 0) ? (il < split) : (il >= split);
    }
    if (name == "token_embd.weight") return rank_ == 0;
    if (name == "output.weight" || name == "output_norm.weight") return rank_ == 1;
    return rank_ == 0;  // unknown top-level -> front
  };
  std::vector<uint8_t> eq(n_layer, 0);
  uint64_t my_bytes = 0;
  for (auto& kv : inventory_.tensor_meta) {
    const auto& name = kv.first; const auto& m = kv.second;
    uint32_t il;
    if (owns(name, il)) {
      my_bytes += m.size_bytes;
      if (name.find("ffn_gate_exps.weight") != std::string::npos)
        eq[il] = (uint8_t)m.type;
    }
  }
  auto regions = reader_->GetMappedRegions();
  session_ = gpu::M3SessionCreate(rank_, lo_, hi_, max_context_, config_, eq.data(),
                                  reader_->GetData(), reader_->GetSize(), my_bytes,
                                  regions.data(), (uint32_t)regions.size());
  for (auto& kv : inventory_.tensor_meta) {
    const auto& name = kv.first; const auto& m = kv.second;
    uint32_t il;
    if (owns(name, il) && m.data && m.size_bytes)
      gpu::M3SessionRegisterTensor(session_, name.c_str(), m.data, m.size_bytes, m.type);
  }
  // One-shot: dump the GgmlType of the tensors the encoder reads as F32.
  for (const char* nm : {"token_embd.weight", "output.weight",
                         "blk.0.attn_q.weight", "blk.0.ffn_gate_inp.weight"}) {
    const auto* m = FindTensorMeta(inventory_, nm);
    if (m)
      fprintf(stderr, "M3EMBTYPES %s type=%u bytes=%llu\n", nm,
              (unsigned)m->type, (unsigned long long)m->size_bytes);
    else
      fprintf(stderr, "M3EMBTYPES %s MISSING\n", nm);
  }
  // One-shot: dequant a piece of the layer-3 Q4_K expert gate on the host
  // (trusted core) and print magnitude, to check whether the C3 expert weights
  // Decisive Case-A/B check: dump every inventory tensor whose name contains
  // "scale" or "exps", to see whether per-expert scale tensors actually exist
  // (C3 docs: blk.N.ffn_{gate,up,down}_exps.scale, F32, 128 entries each).
  {
    int n_scale = 0, n_exps = 0;
    for (const auto& kv : inventory_.tensor_meta) {
      const auto& nm = kv.first; const auto& m = kv.second;
      if (nm.find("scale") != std::string::npos) {
        ++n_scale;
        // For layer-3 expert scales, print first values.
        double vals[4] = {0,0,0,0}; int nv = 0;
        if (m.data) {
          if (m.type == core::GgmlType::kF32 && m.size_bytes >= 4)
            for (int i = 0; i < 4 && i * 4 < (int)m.size_bytes; i++) { float f; std::memcpy(&f, m.data + i * 4, 4); vals[i] = f; nv = i + 1; }
          else if (m.type == core::GgmlType::kF16 && m.size_bytes >= 4)
            for (int i = 0; i < 4 && i * 2 < (int)m.size_bytes; i++) { uint16_t h; std::memcpy(&h, m.data + i * 2, 2); vals[i] = gufo::quant::Fp16ToFloat(h); nv = i + 1; }
        }
        const uint64_t nelems = (m.type == core::GgmlType::kF32) ? m.size_bytes / 4 : m.size_bytes / 2;
        fprintf(stderr, "M3SCALE type=%u bytes=%llu elems=%llu v0..3=[%.5g %.5g %.5g %.5g] name=%s\n",
                (unsigned)m.type, (unsigned long long)m.size_bytes, (unsigned long long)nelems,
                vals[0], vals[1], vals[2], vals[3], nm.c_str());
      }
      if (nm.find("exps") != std::string::npos) { ++n_exps; }
    }
    fprintf(stderr, "M3SCALE total scale-names=%d exps-names=%d\n", n_scale, n_exps);
  }
  // Wait for every queued weight upload to land on the device.
  if (!gpu::M3SessionFinishWeights(session_))
    fprintf(stderr, "M3 PIPELINE rank=%u weight upload FAILED\n", rank_);
  fprintf(stderr, "M3 PIPELINE rank=%u world=%u layers=[%u..%u] my_weights=%.1f GiB\n",
          rank_, world_, lo_, hi_, my_bytes / 1073741824.0);
}

std::uint32_t MinimaxM3TextRunner::VocabularySize() const { return config_.vocab; }

std::string MinimaxM3TextRunner::Decode(
    std::span<const ext::TextRunnerToken> tokens) const {
  if (tokenizer_) return tokenizer_->Decode(tokens);
  // Fallback: decode as single tokens
  std::string result;
  for (ext::TextRunnerToken t : tokens) {
    result += static_cast<char>(t);
  }
  return result;
}

[[noreturn]]
void MinimaxM3TextRunner::NotImplemented(std::string_view what) const {
  throw std::logic_error(std::string("minimax_m3 engine: ") + std::string(what));
}

ext::TextRunnerDescriptor MinimaxM3TextRunner::Descriptor() const {
  return {
      .model_id = "minimax3",
      .state_abi = "minimax-m3/v1",
      .max_context = max_context_,
      .capabilities = ext::TextRunnerCapabilities{.supports_vision = false},
  };
}

ext::TextRunnerResourceClaim MinimaxM3TextRunner::ResourceClaim() const {
  return claim_;
}

std::vector<ext::TextExecutionPlan> MinimaxM3TextRunner::SupportedPlans() const {
  return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
}

std::vector<ext::TextRunnerToken> MinimaxM3TextRunner::Tokenize(std::string_view text) const {
  auto tok = MinimaxM3Tokenizer::CreateFromGguf(*reader_);
  if (!tok) return {};
  return tok->Encode(text);
}

std::optional<std::vector<ext::TextRunnerToken>>
MinimaxM3TextRunner::RenderAndTokenize(const ext::ChatRequest& request) const {
  auto tok = MinimaxM3Tokenizer::CreateFromGguf(*reader_);
  if (!tok) return std::nullopt;
  std::vector<ext::TextRunnerToken> result;
  for (const auto& msg : request.messages) {
    auto toks = tok->Encode(msg.content);
    result.insert(result.end(), toks.begin(), toks.end());
  }
  return result;
}

ext::TextPrefillStep MinimaxM3TextRunner::Prefill(
    ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
    std::size_t, std::size_t max_input_tokens) const {
  fprintf(stderr, "PREFILL START n_tok=%zu\n", prompt.size());
  if (world_ >= 2 && session_ && tcp_) {
    const uint32_t n = (uint32_t)prompt.size();
    h_tokens_.assign(prompt.begin(), prompt.end());
    h_resid_.resize((size_t)n * config_.embedding);
    std::string err;
    if (rank_ == 0) {
      if (!gpu::M3SessionPrefillFront(session_, h_tokens_.data(), n, 0, h_resid_.data()))
        return ext::TextPrefillStep{.consumed_tokens = n, .decode_ready = false};
      if (!tcp_->SendBytes(h_resid_.data(), h_resid_.size() * 4, &err))
        return ext::TextPrefillStep{.consumed_tokens = n, .decode_ready = false};
    } else {
      if (!tcp_->RecvBytes(h_resid_.data(), (size_t)n * config_.embedding * 4, &err))
        return ext::TextPrefillStep{.consumed_tokens = n, .decode_ready = false};
      if (!gpu::M3SessionPrefillBack(session_, h_resid_.data(), n, 0))
        return ext::TextPrefillStep{.consumed_tokens = n, .decode_ready = false};
    }
    if (auto* mstate = dynamic_cast<MinimaxM3RunnerState*>(&state)) {
      mstate->kv_pos = n;
      mstate->last_ntok = n;
    }
    return ext::TextPrefillStep{.consumed_tokens = n, .decode_ready = true};
  }
  MinimaxM3RunnerState* mstate = dynamic_cast<MinimaxM3RunnerState*>(&state);
  if (!mstate) return {.consumed_tokens = 0, .decode_ready = false};

  const size_t n_tok = std::min<std::size_t>(prompt.size(), max_input_tokens);
  const std::uint32_t start_pos = mstate->kv_pos;
  const auto emb_dim = config_.embedding;
  const auto ff_dim = config_.feed_forward_length;
  const auto h_dim = config_.key_length;
  const auto head_cnt = config_.head_count;
  const auto kv_head_cnt = config_.kv_head_count;
  const auto n_layers = config_.block_count;
  const auto rope_dim = config_.rope_dim;
  const float rope_base = static_cast<float>(config_.rope_freq_base);

  if (mstate->kv_cache_k.empty()) {
    mstate->kv_cache_k.resize(n_layers * max_context_ * kv_head_cnt * h_dim, 0.0f);
    mstate->kv_cache_v.resize(n_layers * max_context_ * kv_head_cnt * h_dim, 0.0f);
    mstate->hidden.resize(max_context_ * emb_dim, 0.0f);
    mstate->ff_hidden.resize(max_context_ * ff_dim, 0.0f);
    mstate->ffn_hidden.resize(max_context_ * emb_dim, 0.0f);
    mstate->logits.resize(config_.vocab, 0.0f);
  }

  // Embedding lookup
  const TensorMeta* emb_meta = FindTensorMeta(inventory_, "token_embd.weight");
  std::vector<float> emb_data;
  if (emb_meta) {
    try {
      emb_data = dequant_tensor(emb_meta);
    } catch (const std::bad_alloc& e) {
      return {.consumed_tokens = 0, .decode_ready = false};
    }
  }

  const size_t vocab_size = emb_meta ? emb_meta->dimensions.size() > 1 ? emb_meta->dimensions[1] : emb_meta->dimensions[0] : 0;
  for (size_t t = 0; t < n_tok; t++) {
    const size_t tok_id = prompt[t];
    for (int d = 0; d < emb_dim; d++) {
      mstate->hidden[t * emb_dim + d] = emb_data.empty() ? 0.0f : emb_data[tok_id * emb_dim + d];
    }
  }

  // Dequantize & cache weights per-layer
  struct W { std::vector<float> data; };
  std::unordered_map<std::string, W> wmap;

  auto get_w = [&](const std::string& name) -> const std::vector<float>& {
    auto it = wmap.find(name);
    if (it == wmap.end()) {
      it = wmap.emplace(name, W{}).first;
    }
    if (it->second.data.empty()) {
      const TensorMeta* m = FindTensorMeta(inventory_, name);
      if (m) it->second.data = dequant_tensor(m);
      if (it->second.data.empty()) { static std::vector<float> empty; return empty; }
    }
    return it->second.data;
  };

  std::vector<float> q_proj, k_proj, v_proj, attn_out, attn_result, gate_out, up_out, down_out;

  for (uint32_t l = 0; l < n_layers; l++) {
    const bool dense = l < config_.leading_dense_block_count;
    const float* layer_in = mstate->hidden.data();

    // Q/K/V projections
    q_proj.resize(0); k_proj.resize(0); v_proj.resize(0);
    std::string ql = std::format("blk.{}.attn_q.weight", l);
    std::string kl = std::format("blk.{}.attn_k.weight", l);
    std::string vl = std::format("blk.{}.attn_v.weight", l);
    const TensorMeta* q_meta = FindTensorMeta(inventory_, ql);
    if (l == 0 && q_meta) {
      size_t total_elems = 1;
      for (size_t dd = 0; dd < q_meta->dimensions.size(); dd++) total_elems *= q_meta->dimensions[dd];
    }
    const auto& qw = get_w(ql);
    const auto& kw = get_w(kl);
    const auto& vw = get_w(vl);
    if (!qw.empty()) { q_proj.resize(n_tok * head_cnt * h_dim); gemm_f16(q_proj.data(), layer_in, qw.data(), static_cast<int>(n_tok), static_cast<int>(head_cnt * h_dim), static_cast<int>(emb_dim)); }
    if (!kw.empty()) { k_proj.resize(n_tok * kv_head_cnt * h_dim); gemm_f16(k_proj.data(), layer_in, kw.data(), static_cast<int>(n_tok), static_cast<int>(kv_head_cnt * h_dim), static_cast<int>(emb_dim)); }
    if (!vw.empty()) { v_proj.resize(n_tok * kv_head_cnt * h_dim); gemm_f16(v_proj.data(), layer_in, vw.data(), static_cast<int>(n_tok), static_cast<int>(kv_head_cnt * h_dim), static_cast<int>(emb_dim)); }

    // RoPE
    if (!q_proj.empty()) rope_partial(q_proj.data(), static_cast<int>(n_tok), static_cast<int>(h_dim), static_cast<int>(rope_dim), static_cast<int>(mstate->kv_pos), rope_base);
    if (!k_proj.empty()) rope_partial(k_proj.data(), static_cast<int>(n_tok), static_cast<int>(h_dim), static_cast<int>(rope_dim), static_cast<int>(mstate->kv_pos), rope_base);

    // Per-head Q/K RMS norm (before KV cache update)
    {
      const TensorMeta* qn_meta = FindTensorMeta(inventory_, std::format("blk.{}.attn_q_norm.weight", l));
      const TensorMeta* kn_meta = FindTensorMeta(inventory_, std::format("blk.{}.attn_k_norm.weight", l));
      if (qn_meta) {
        std::vector<float> qn_w = dequant_tensor(qn_meta);  // [h_dim] F32
        if (!qn_w.empty()) {
          for (int t2 = 0; t2 < n_tok; t2++) {
            for (int h = 0; h < head_cnt; h++) {
              float* qh = q_proj.data() + (t2 * head_cnt + h) * h_dim;
              float sq = 0.0f;
              for (int d = 0; d < h_dim; d++) sq += qh[d] * qh[d];
              float rms = std::sqrt(sq / h_dim + 1e-6f);
              for (int d = 0; d < h_dim; d++) {
                qh[d] *= (1.0f / rms) * qn_w[d];
              }
            }
          }
        }
      }
      if (kn_meta) {
        std::vector<float> kn_w = dequant_tensor(kn_meta);  // [h_dim] F32
        if (!kn_w.empty()) {
          for (int t2 = 0; t2 < n_tok; t2++) {
            for (int h = 0; h < kv_head_cnt; h++) {
              float* kh = k_proj.data() + (t2 * kv_head_cnt + h) * h_dim;
              float sq = 0.0f;
              for (int d = 0; d < h_dim; d++) sq += kh[d] * kh[d];
              float rms = std::sqrt(sq / h_dim + 1e-6f);
              for (int d = 0; d < h_dim; d++) {
                kh[d] *= (1.0f / rms) * kn_w[d];
              }
            }
          }
        }
      }
    }

    // KV cache update
    for (size_t t = 0; t < n_tok; t++) {
      int pos = static_cast<int>(mstate->kv_pos + t);
      for (int d = 0; d < h_dim; d++) {
        if (!k_proj.empty()) mstate->kv_cache_k[l * max_context_ * kv_head_cnt * h_dim + pos * kv_head_cnt * h_dim + d] = k_proj[t * kv_head_cnt * h_dim + d];
        if (!v_proj.empty()) mstate->kv_cache_v[l * max_context_ * kv_head_cnt * h_dim + pos * kv_head_cnt * h_dim + d] = v_proj[t * kv_head_cnt * h_dim + d];
      }
    }

    // GQA attention
    attn_out.resize(0);
    if (!q_proj.empty() && !k_proj.empty() && !v_proj.empty()) {
      attn_out.resize(n_tok * head_cnt * h_dim);
      attention_gqa_host(q_proj.data(), k_proj.data(), v_proj.data(), attn_out.data(), static_cast<int>(n_tok), static_cast<int>(mstate->kv_pos + n_tok), static_cast<int>(head_cnt), static_cast<int>(kv_head_cnt), static_cast<int>(h_dim));
    }

    // Output projection
    attn_result.resize(0);
    std::string ol = std::format("blk.{}.attn_output.weight", l);
    const auto& ow = get_w(ol);
    if (!ow.empty()) {
      attn_result.resize(n_tok * emb_dim);
      gemm_f16(attn_result.data(), attn_out.data(), ow.data(), static_cast<int>(n_tok), static_cast<int>(emb_dim), static_cast<int>(head_cnt * h_dim));
    }

    // Residual: hidden += attn_result
    for (size_t t = 0; t < n_tok; t++)
      for (int d = 0; d < emb_dim; d++)
        mstate->hidden[t * emb_dim + d] += t < attn_result.size() / emb_dim && d < emb_dim ? attn_result[t * emb_dim + d] : 0.0f;

    // FFN
    if (dense) {
      gate_out.resize(0); up_out.resize(0); down_out.resize(0);
      std::string gl = std::format("blk.{}.ffn_gate.weight", l);
      std::string ul = std::format("blk.{}.ffn_up.weight", l);
      std::string dl = std::format("blk.{}.ffn_down.weight", l);
      const auto& gw = get_w(gl);
      const auto& uw = get_w(ul);
      const auto& dw = get_w(dl);
      if (!gw.empty()) { gate_out.resize(n_tok * ff_dim); gemm_f16(gate_out.data(), layer_in, gw.data(), static_cast<int>(n_tok), static_cast<int>(ff_dim), static_cast<int>(emb_dim)); }
      if (!uw.empty()) { up_out.resize(n_tok * ff_dim); gemm_f16(up_out.data(), layer_in, uw.data(), static_cast<int>(n_tok), static_cast<int>(ff_dim), static_cast<int>(emb_dim)); }
      if (!gate_out.empty() && !up_out.empty()) swiglu_forward(gate_out.data(), up_out.data(), mstate->ff_hidden.data(), static_cast<int>(n_tok * ff_dim));
      if (!dw.empty()) { down_out.resize(n_tok * emb_dim); gemm_f16(down_out.data(), mstate->ff_hidden.data(), dw.data(), static_cast<int>(n_tok), static_cast<int>(emb_dim), static_cast<int>(ff_dim)); }
      for (size_t t = 0; t < n_tok; t++)
        for (int d = 0; d < emb_dim; d++)
          mstate->hidden[t * emb_dim + d] += t < down_out.size() / emb_dim && d < emb_dim ? down_out[t * emb_dim + d] : 0.0f;
    } else {
      // --- MoE layer: top-k routed experts + shared expert ---
      // Expert tensors are 3-D [K, M, n_experts] with dim[0]=K the fastest-varying
      // axis (GGUF convention). Expert e therefore occupies a contiguous block of
      // M*K elements starting at e*(M*K). gate/up: K=emb_dim, M=mid_dim.
      // down: K=mid_dim, M=emb_dim.
      const auto mid_dim = config_.feed_forward_length / 4u;   // 3072 (per-expert FFN)
      const auto n_experts = config_.expert_count;             // 128
      const auto top_k = config_.expert_used_count;           // 4
      const int K_gate = emb_dim;          // gate/up input dim  (6144)
      const int M_gate = static_cast<int>(mid_dim);  // gate/up output dim (3072)
      const int K_down = static_cast<int>(mid_dim);   // down input dim     (3072)
      const int M_down = emb_dim;          // down output dim    (6144)

      const size_t gate_block = static_cast<size_t>(M_gate) * K_gate;  // per-expert gate/up elems
      const size_t down_block = static_cast<size_t>(M_down) * K_down;  // per-expert down elems

      // Router: ffn_gate_inp [K_gate, n_experts] (dim0=K fastest, dim1=experts).
      const TensorMeta* router_meta = FindTensorMeta(inventory_, std::format("blk.{}.ffn_gate_inp.weight", l));
      if (!router_meta || !router_meta->sized) {
        mstate->kv_pos = static_cast<uint32_t>(n_tok);
        return ext::TextPrefillStep{.consumed_tokens = n_tok, .decode_ready = true};
      }
      std::vector<float> router = dequant_tensor(router_meta);
      if (router.empty()) {
        mstate->kv_pos = static_cast<uint32_t>(n_tok);
        return ext::TextPrefillStep{.consumed_tokens = n_tok, .decode_ready = true};
      }

      // Per-token router scores: score[t, e] = sum_d hidden[t, d] * router[e * K_gate + d]
      std::vector<float> routing_scores(n_tok * n_experts, 0.0f);
      for (size_t t2 = 0; t2 < n_tok; t2++) {
        for (std::uint32_t e = 0; e < n_experts; e++) {
          float s = 0.0f;
          for (int d = 0; d < emb_dim; d++) s += layer_in[t2 * emb_dim + d] * router[e * K_gate + d];
          routing_scores[t2 * n_experts + e] = s;
        }
      }

      // Top-k selection per token, sigmoid-gated.
      const int kn = std::min(static_cast<int>(top_k), static_cast<int>(n_experts));
      std::vector<std::vector<std::pair<float, int>>> sel(n_tok);
      for (size_t t2 = 0; t2 < n_tok; t2++) {
        std::vector<std::pair<float, int>> sc(n_experts);
        for (std::uint32_t e = 0; e < n_experts; e++) sc[e] = {routing_scores[t2 * n_experts + e], static_cast<int>(e)};
        std::partial_sort(sc.begin(), sc.begin() + kn, sc.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < kn; i++) {
          float w = 1.0f / (1.0f + std::exp(-sc[i].first));  // sigmoid gate
          sel[t2].emplace_back(w, sc[i].second);
        }
      }

      // Dequantize the union of selected experts' gate/up/down blocks (shared across tokens).
      std::unordered_set<int> used;
      for (size_t t2 = 0; t2 < n_tok; t2++)
        for (const auto& p : sel[t2]) used.insert(p.second);
      std::unordered_map<int, std::vector<float>> gcache, ucache, dcache;
      char nb[64], ub[64], db[64];
      snprintf(nb, sizeof(nb), "blk.%u.ffn_gate_exps.weight", l);
      snprintf(ub, sizeof(ub), "blk.%u.ffn_up_exps.weight", l);
      snprintf(db, sizeof(db), "blk.%u.ffn_down_exps.weight", l);
      const TensorMeta* gm = FindTensorMeta(inventory_, nb);
      const TensorMeta* um = FindTensorMeta(inventory_, ub);
      const TensorMeta* dm = FindTensorMeta(inventory_, db);
      if (gm && um && dm && gm->sized && um->sized && dm->sized) {
        for (int e : used) {
          const size_t eoff = static_cast<size_t>(e) * gate_block;
          const std::uint8_t* gsrc = static_cast<const std::uint8_t*>(gm->data);
          const std::uint8_t* usrc = static_cast<const std::uint8_t*>(um->data);
          const std::uint8_t* dsrc = static_cast<const std::uint8_t*>(dm->data);
          gcache[e].resize(gate_block);
          ucache[e].resize(gate_block);
          dcache[e].resize(down_block);
          dequant_range(gm->type, gsrc + dequant_byte_offset(gm->type, eoff), gcache[e].data(), gate_block);
          dequant_range(um->type, usrc + dequant_byte_offset(um->type, eoff), ucache[e].data(), gate_block);
          dequant_range(dm->type, dsrc + dequant_byte_offset(dm->type, static_cast<size_t>(e) * down_block),
                        dcache[e].data(), down_block);
        }
      }

      // Per-token MoE FFN: gate/up GEMM -> swigluoai -> down GEMM, gated mix.
      for (size_t t2 = 0; t2 < n_tok; t2++) {
        for (const auto& [w, e] : sel[t2]) {
          auto itg = gcache.find(e), itu = ucache.find(e), itd = dcache.find(e);
          if (itg == gcache.end() || itu == ucache.end() || itd == dcache.end()) continue;
          const float* ge = itg->second.data();
          const float* ue = itu->second.data();
          const float* de = itd->second.data();
          std::vector<float> gate_out(M_gate, 0.0f), up_out(M_gate, 0.0f);
          for (int d = 0; d < emb_dim; d++) {
            float x = layer_in[t2 * emb_dim + d];
            if (x == 0.0f) continue;
            for (int j = 0; j < M_gate; j++) {
              gate_out[j] += x * ge[j * K_gate + d];
              up_out[j]   += x * ue[j * K_gate + d];
            }
          }
          std::vector<float> act(M_gate);
          swiglu_forward(gate_out.data(), up_out.data(), act.data(), M_gate);
          for (int d2 = 0; d2 < M_down; d2++) {
            float s = 0.0f;
            for (int j = 0; j < K_down; j++) s += act[j] * de[d2 * K_down + j];
            mstate->hidden[t2 * emb_dim + d2] += w * s;
          }
        }
      }

      // Shared expert (all tokens): gate/up [K_gate, M_sm], down [K_sm, M_down].
      {
        char sb[64], sbu[64], sdb[64];
        snprintf(sb,  sizeof(sb),  "blk.%u.ffn_gate_shexp.weight", l);
        snprintf(sbu, sizeof(sbu), "blk.%u.ffn_up_shexp.weight", l);
        snprintf(sdb, sizeof(sdb), "blk.%u.ffn_down_shexp.weight", l);
        const TensorMeta* smg = FindTensorMeta(inventory_, sb);
        const TensorMeta* smu = FindTensorMeta(inventory_, sbu);
        const TensorMeta* smd = FindTensorMeta(inventory_, sdb);
        if (smg && smu && smd && smg->sized && smu->sized && smd->sized) {
          std::vector<float> shg = dequant_tensor(smg);
          std::vector<float> shu = dequant_tensor(smu);
          std::vector<float> shd = dequant_tensor(smd);
          if (!shg.empty() && !shu.empty() && !shd.empty()) {
            const int Sm = smg->dimensions.size() > 1 ? static_cast<int>(smg->dimensions[1]) : M_gate;
            const int Srd = smd->dimensions.size() > 1 ? static_cast<int>(smd->dimensions[1]) : M_down;
            for (size_t t2 = 0; t2 < n_tok; t2++) {
              std::vector<float> so(Sm, 0.0f), sp(Sm, 0.0f), sa(Sm, 0.0f);
              for (int d = 0; d < emb_dim; d++) {
                float x = layer_in[t2 * emb_dim + d];
                if (x == 0.0f) continue;
                for (int j = 0; j < Sm; j++) {
                  so[j] += x * shg[j * emb_dim + d];
                  sp[j] += x * shu[j * emb_dim + d];
                }
              }
              swiglu_forward(so.data(), sp.data(), sa.data(), Sm);
              for (int d2 = 0; d2 < Srd; d2++) {
                float s = 0.0f;
                for (int j = 0; j < Sm; j++) s += sa[j] * shd[d2 * Sm + j];
                mstate->hidden[t2 * emb_dim + d2] += s;
              }
            }
          }
        }
      }
    }

    // Finiteness probe: localize the layer where hidden goes non-finite.
    {
      const bool do_probe = (l < 4) || (l + 1 == n_layers);
      if (do_probe) {
        double mx = 0.0; bool fin = true;
        for (int d = 0; d < emb_dim; d++) {
          float hv = mstate->hidden[d];
          if (!std::isfinite(hv)) fin = false;
          double a = std::fabs((double)hv); if (a > mx) mx = a;
        }
        fprintf(stderr, "LAYER l=%u max|hid[0]|=%.4g finite=%d\n", l, mx, (int)fin);
        fflush(stderr);
      }
    }

  }

  mstate->kv_pos = start_pos + static_cast<std::uint32_t>(n_tok);
  mstate->last_ntok = static_cast<std::uint32_t>(n_tok);
  return ext::TextPrefillStep{.consumed_tokens = n_tok, .decode_ready = true};
}

ext::TextDecodeSelection MinimaxM3TextRunner::SelectNext(
    ext::TextRunnerState& state, sampling::SamplerState&) const {
  MinimaxM3RunnerState* mstate = dynamic_cast<MinimaxM3RunnerState*>(&state);
  if (!mstate) return {.stop = true, .token = 0, .piece = "", .logprobs = std::nullopt};

  if (mstate->invalidated_) return {.stop = true, .token = 0, .piece = "", .logprobs = std::nullopt};

  if (world_ >= 2 && session_ && tcp_) {
    const uint32_t last_row = mstate->last_ntok > 0 ? mstate->last_ntok - 1 : 0;
    uint32_t token = 0;
    std::string err;
    if (rank_ == 1) {
      if (!gpu::M3SessionSampleBack(session_, last_row, nullptr, &token))
        return {.stop = true, .token = 0, .piece = "", .logprobs = std::nullopt};
      fprintf(stderr, "M3TOKEN rank=1 sel row=%u tok=%u\n", last_row, token);
      if (!tcp_->SendBytes(&token, 4, &err))
        return {.stop = true, .token = 0, .piece = "", .logprobs = std::nullopt};
    } else {
      if (!tcp_->RecvBytes(&token, 4, &err))
        return {.stop = true, .token = 0, .piece = "", .logprobs = std::nullopt};
      fprintf(stderr, "M3TOKEN rank=0 recv row=%u tok=%u\n", last_row, token);
    }
    ext::TextRunnerToken tok = token;
    std::vector<ext::TextRunnerToken> one{tok};
    return {.stop = false, .token = token, .piece = Decode(one), .logprobs = std::nullopt};
  }

  const auto emb_dim = config_.embedding;
  const auto vocab_size = config_.vocab;
  int last_tok = static_cast<int>(mstate->last_ntok) - 1;
  if (last_tok < 0) last_tok = 0;
  const float* last_hidden = mstate->hidden.data() + last_tok * emb_dim;

  // Output projection
  const TensorMeta* m = FindTensorMeta(inventory_, "output.weight");
  std::vector<float> output_w;
  if (m && m->sized) output_w = dequant_tensor(m);

  if (!output_w.empty()) {
    for (int v = 0; v < static_cast<int>(vocab_size); v++) {
      float sum = 0.0f;
      for (int d = 0; d < emb_dim; d++) sum += last_hidden[d] * output_w[v * emb_dim + d];
      mstate->logits[v] = sum;
    }
  } else {
    std::fill(mstate->logits.begin(), mstate->logits.end(), 0.0f);
  }

  // Diagnostic: dump top-5 logit tokens (id, logit, decoded piece) for this step.
  {
    const int topn = vocab_size > 5 ? 5 : static_cast<int>(vocab_size);
    std::vector<std::pair<float, int>> order(vocab_size);
    for (int v = 0; v < static_cast<int>(vocab_size); v++) order[v] = {mstate->logits[v], v};
    std::partial_sort(order.begin(), order.begin() + topn, order.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string line = "STEP kv=" + std::to_string(static_cast<int>(mstate->kv_pos)) + " top5:";
    for (int i = 0; i < topn; i++) {
      const int id = order[i].second;
      ext::TextRunnerToken one = static_cast<ext::TextRunnerToken>(id);
      ext::TextRunnerToken arr[1] = {one};
      std::string piece = Decode(std::span<const ext::TextRunnerToken>(arr, 1));
      line += "  [id=" + std::to_string(id) + " z=" + std::to_string(static_cast<int>(order[i].first)) + "] '" + piece + "'";
    }
    fprintf(stderr, "%s\n", line.c_str());
    fflush(stderr);
  }

  int best_tok = 0;
  float best_logit = -1e30f;
  for (int v = 0; v < static_cast<int>(vocab_size); v++) {
    if (mstate->logits[v] > best_logit) { best_logit = mstate->logits[v]; best_tok = v; }
  }

  ext::TextRunnerToken btok = static_cast<ext::TextRunnerToken>(best_tok);
  ext::TextRunnerToken tok_arr[] = {btok}; std::vector<ext::TextRunnerToken> single(tok_arr, tok_arr + 1);
  ext::TextDecodeSelection sel;
  sel.stop = false;
  sel.token = btok;
  sel.piece = Decode(single);
  return sel;
}

void MinimaxM3TextRunner::Advance(ext::TextRunnerState& state, ext::TextRunnerToken token) const {
  MinimaxM3RunnerState* mstate = dynamic_cast<MinimaxM3RunnerState*>(&state);
  if (world_ >= 2 && session_ && tcp_) {
    const uint32_t kv = mstate->kv_pos;
    h_resid_.resize(config_.embedding);
    std::string err;
    fprintf(stderr, "M3ADV rank=%u kv=%u tok=%u\n", rank_, kv, (uint32_t)token);
    if (rank_ == 0) {
      if (gpu::M3SessionDecodeFront(session_, token, kv, h_resid_.data()))
        tcp_->SendBytes(h_resid_.data(), h_resid_.size() * 4, &err);
    } else {
      if (tcp_->RecvBytes(h_resid_.data(), config_.embedding * 4, &err))
        gpu::M3SessionDecodeBack(session_, h_resid_.data(), kv);
    }
    mstate->kv_pos = kv + 1;
    mstate->last_ntok = 1;
    mstate->seq_len++;
    return;
  }
  if (mstate) { mstate->seq_len++; }  // kv_pos is advanced by Prefill, not Advance
}

std::size_t MinimaxM3TextRunner::CheckpointPosition(const ext::TextRunnerState& state) const {
  const MinimaxM3RunnerState* mstate = dynamic_cast<const MinimaxM3RunnerState*>(&state);
  return mstate ? mstate->kv_pos : 0;
}

std::shared_ptr<ext::TextModelRunner> CreateMinimaxM3TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string le;
    auto ro = core::GgufReader::OpenFile(options.model_path, &le, {.allow_unsized_tensors = true});
    if (!ro) { if (error) *error = "Failed to open GGUF: " + le; return nullptr; }
    reader = std::shared_ptr<const core::GgufReader>(std::move(ro));
  }
  if (!ProbeMinimaxM3Gguf(*reader)) { if (error) *error = "not a MiniMax M3.1 GGUF"; return nullptr; }

  MinimaxM3Config config{};
  std::string ce;
  if (!LoadMinimaxM3Config(*reader, &config, &ce)) { if (error) *error = ce; return nullptr; }

  MinimaxM3Inventory inv{};
  WalkMinimaxM3TensorMeta(*reader, config, &inv);
  if (inv.missing_tensors != 0) { if (error) *error = std::format("missing {} tensor(s)", inv.missing_tensors); return nullptr; }

  auto runner = std::make_shared<MinimaxM3TextRunner>(std::move(reader), config, std::move(inv), ClaimFromInventory(config, inv), options.max_context);
  runner->SetupPipeline(options);
  return runner;
}

}  // namespace gufo::models::minimax_m3
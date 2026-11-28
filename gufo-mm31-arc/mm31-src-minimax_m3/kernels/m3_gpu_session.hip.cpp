// M3.1 2-box pipeline GPU-session definitions (provider tier, HIP).
// Implements the C-ABI declared in kernels/m3_gpu_session.hpp.
#include "src/models/minimax_m3/kernels/m3_gpu_session.hpp"

#include <hip/hip_runtime.h>

#include <cstring>
#include <cmath>
#include <algorithm>
#include <utility>
#include <vector>

#include "src/models/minimax_m3/kernels/m3_gpu_runtime.hip.hpp"
#include "src/models/minimax_m3/kernels/m3_graph.hip.hpp"
#include "src/models/minimax_m3/kernels/m3_gpu_encoder.hpp"

namespace gufo::models::minimax_m3::gpu {

struct M3Session {
  uint32_t rank{0}, lo{0}, hi{0}, ctx{0}, batch{0};
  MinimaxM3Config cfg{};
  std::vector<uint8_t> expert_quant;
  M3Graph g;
  int32_t* d_tokens{nullptr};
  float* h_resid{nullptr};  // scratch for D2H/H2D residual
  int ready{0};
};

M3Session* M3SessionCreate(uint32_t rank, uint32_t lo, uint32_t hi, uint32_t ctx,
                           const MinimaxM3Config& cfg, const uint8_t* expert_quant,
                           const void* model_base, uint64_t model_size,
                           uint64_t my_weight_bytes,
                           const core::GgufMappedRegion* regions, uint32_t n_regions) {
  auto* s = new M3Session();
  s->rank = rank; s->lo = lo; s->hi = hi; s->ctx = ctx;
  s->cfg = cfg;
  if (expert_quant) s->expert_quant.assign(expert_quant, expert_quant + cfg.block_count);
  ModelRegister(model_base, model_size, my_weight_bytes, regions, n_regions);
  // The graph arena is allocated lazily once the prompt batch size is known
  // (AllocGraph below is called from M3SessionPrepare).
  (void)s;
  return s;
}

void M3SessionDestroy(M3Session* s) {
  if (!s) return;
  hipFree(s->d_tokens);
  delete s;
}

bool M3SessionFinishWeights(M3Session* s) {
  (void)s;
  return FinishWeights();
}

bool M3SessionRegisterTensor(M3Session* s, const char* name, const void* host,
                             uint64_t bytes, core::GgmlType type) {
  (void)type;
  RegisterTensor(name, host, bytes);
  return HasTensor(name);
}

// Internal: ensure the graph arena + device token buffer exist for `batch`.
static bool Prepare(M3Session* s, uint32_t batch) {
  if (s->ready && s->batch >= batch) return true;
  s->batch = batch;
  if (!AllocGraph(s->cfg, s->ctx, batch, &s->g)) return false;
  hipFree(s->d_tokens);
  Tensor dtok = AllocDeviceTensor(batch * sizeof(int32_t), "d_tokens");
  if (!dtok.ptr) return false;
  s->d_tokens = static_cast<int32_t*>(dtok.ptr);
  if (s->h_resid) delete[] s->h_resid;
  s->h_resid = new float[batch * s->cfg.embedding];
  s->ready = 1;
  return true;
}

bool M3SessionPrefillFront(M3Session* s, const int32_t* h_tokens, uint32_t n,
                           uint32_t kv_pos, float* h_residual_out) {
  if (!Prepare(s, n)) return false;
  // H2D tokens.
  Tensor tok{s->d_tokens, n * sizeof(int32_t)};
  if (!TensorWrite(tok, h_tokens, n * sizeof(int32_t))) return false;
  // embed + encode [lo..hi]; residual left in g->b_hc.
  const uint8_t* eq = s->expert_quant.empty() ? nullptr : s->expert_quant.data();
  if (!M3EmbedAndEncode(&s->g, s->cfg, s->d_tokens, n, kv_pos, s->lo, s->hi, eq, nullptr))
    return false;
  // D2H the residual stream (n x emb).
  if (!TensorRead(s->g.b_hc, h_residual_out, (uint64_t)n * s->cfg.embedding * sizeof(float)))
    return false;
  return true;
}

bool M3SessionPrefillBack(M3Session* s, const float* h_residual_in, uint32_t n,
                          uint32_t kv_pos) {
  if (!Prepare(s, n)) return false;
  // H2D residual into g->b_hc, then encode [lo..hi] (fills back KV).
  if (!TensorWrite(s->g.b_hc, h_residual_in, (uint64_t)n * s->cfg.embedding * sizeof(float)))
    return false;
  const uint8_t* eq = s->expert_quant.empty() ? nullptr : s->expert_quant.data();
  return M3EncodeLayers(&s->g, s->cfg, n, kv_pos, s->lo, s->hi, eq, nullptr);
}

bool M3SessionSampleBack(M3Session* s, uint32_t last_row, float* h_logits_out,
                         uint32_t* token_out) {
  if (!s->ready) {
    fprintf(stderr, "M3SAMPLE_SKIP ready=0 batch=%u\n", s->batch);
    return false;
  }
  const uint64_t vocab = s->cfg.vocab;
  float* logits = h_logits_out;
  std::vector<float> scratch;
  if (!logits) { scratch.resize(vocab); logits = scratch.data(); }
  if (!M3OutputHead(&s->g, s->cfg, last_row, logits)) return false;
  {
    static int ls_count = 0;
    ls_count++;
    const uint64_t V = s->cfg.vocab;
    double mn = 1e30, mx = -1e30, sum = 0; uint64_t nnz = 0, nfinite = 0;
    for (uint64_t v = 0; v < V; v++) {
      float x = logits[v];
      if (std::isnan(x) || std::isinf(x)) { nnz++; continue; }
      nfinite++; sum += x; if (x < mn) mn = x; if (x > mx) mx = x;
    }
    // top-5 by value (finite)
    std::vector<std::pair<float,uint32_t>> tv;
    for (uint64_t v = 0; v < V; v++) { float x = logits[v];
      if (!std::isnan(x) && !std::isinf(x)) tv.push_back({x,(uint32_t)v}); }
    if (!tv.empty()) {
      auto mid = tv.begin() + (std::min)(tv.size(), (size_t)5);
      std::partial_sort(tv.begin(), mid, tv.end(),
                        [](auto&a,auto&b){return a.first>b.first;});
    }
    fprintf(stderr, "M3LOGITS step=%d row=%u finite=%llu naninf=%llu min=%.3f max=%.3f mean=%.4f top=[",
            ls_count, last_row, (unsigned long long)nfinite, (unsigned long long)nnz,
            (double)mn,(double)mx,(double)(nfinite?sum/nfinite:0));
    for (int i=0;i<5 && i<(int)tv.size();i++)
      fprintf(stderr, "%s%.3f(v=%u)%s", i?",":"", tv[i].first, tv[i].second,
              (i==4||i+1>=(int)tv.size())?"":";");
    fprintf(stderr, "]\n");
  }
  if (token_out) {
    uint32_t best = 0;
    float bv = logits[0];
    for (uint64_t v = 1; v < vocab; v++)
      if (logits[v] > bv) { bv = logits[v]; best = (uint32_t)v; }
    *token_out = best;
  }
  return true;
}

bool M3SessionDecodeFront(M3Session* s, uint32_t token, uint32_t kv_pos,
                          float* h_residual_out) {
  if (!Prepare(s, 1)) return false;
  Tensor tok{s->d_tokens, sizeof(int32_t)};
  if (!TensorWrite(tok, &token, sizeof(int32_t))) return false;
  const uint8_t* eq = s->expert_quant.empty() ? nullptr : s->expert_quant.data();
  if (!M3EmbedAndEncode(&s->g, s->cfg, s->d_tokens, 1, kv_pos, s->lo, s->hi, eq, nullptr))
    return false;
  if (!TensorRead(s->g.b_hc, h_residual_out, s->cfg.embedding * sizeof(float))) return false;
  return true;
}

bool M3SessionDecodeBack(M3Session* s, const float* h_residual_in, uint32_t kv_pos) {
  if (!Prepare(s, 1)) return false;
  if (!TensorWrite(s->g.b_hc, h_residual_in, s->cfg.embedding * sizeof(float)))
    return false;
  const uint8_t* eq = s->expert_quant.empty() ? nullptr : s->expert_quant.data();
  return M3EncodeLayers(&s->g, s->cfg, 1, kv_pos, s->lo, s->hi, eq, nullptr);
}

}  // namespace gufo::models::minimax_m3::gpu

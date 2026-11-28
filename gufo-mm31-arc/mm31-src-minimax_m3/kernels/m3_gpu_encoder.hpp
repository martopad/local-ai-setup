#pragma once
// Declarations for the M3.1 GPU encoder layer loops (defined in
// kernels/m3_gpu_encoder.hip.cpp, provider tier).
#include <cstdint>
#include "src/models/minimax_m3/model_data.hpp"

namespace gufo::models::minimax_m3::gpu {
struct M3Graph;
bool M3EncodeLayers(M3Graph* g, const MinimaxM3Config& cfg, uint32_t n,
                    uint32_t kv_pos, uint32_t lo, uint32_t hi,
                    const uint8_t* expert_quant, float* out_logits_host);
bool M3EmbedAndEncode(M3Graph* g, const MinimaxM3Config& cfg,
                      const int32_t* d_tokens, uint32_t n, uint32_t kv_pos,
                      uint32_t lo, uint32_t hi, const uint8_t* expert_quant,
                      float* out_logits_host);
bool M3OutputHead(M3Graph* g, const MinimaxM3Config& cfg, uint32_t row,
                  float* host_logits);
}  // namespace gufo::models::minimax_m3::gpu

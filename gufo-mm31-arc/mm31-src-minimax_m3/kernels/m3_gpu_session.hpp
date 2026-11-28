#pragma once
// M3.1 2-box pipeline GPU-session C-ABI. Declared hip-free (includable from the
// host runner); defined in kernels/m3_gpu_session.hip.cpp (provider tier).
//
// Pipeline partitioning (world=2):
//   rank 0 (front): token embedding + layers [lo0..hi0] (0..29)
//   rank 1 (back):  layers [lo1..hi1] (30..59) + output head
// Handoff (done by the host runner over the transport, NOT here):
//   Prefill : front -> back  residual (n x emb)
//   Decode  : front -> back  residual (1 x emb); back -> front  sampled token id
// The session only does the GPU side (embed/encode/output-head + D2H/H2D); the
// runner performs the SendBytes/RecvBytes between these calls.
#include <cstdint>
#include "src/models/minimax_m3/model_data.hpp"
#include "src/core/gguf_reader.hpp"

namespace gufo::models::minimax_m3::gpu {

struct M3Session;

// Create a per-rank session. model_base/size = the host-mapped GGUF region;
// my_weight_bytes = total bytes of the tensors this rank will register
// (drives device-vs-managed placement). expert_quant = per-layer byte table
// (size n_layer) naming each expert tensor's GgmlType (kQ4_K / kQ3_K).
M3Session* M3SessionCreate(uint32_t rank, uint32_t lo, uint32_t hi, uint32_t ctx,
                           const MinimaxM3Config& cfg, const uint8_t* expert_quant,
                           const void* model_base, uint64_t model_size,
                           uint64_t my_weight_bytes,
                           const core::GgufMappedRegion* regions,
                           uint32_t n_regions);
void M3SessionDestroy(M3Session* s);

// Wait for every queued weight upload to land on the device. Call once after
// all M3SessionRegisterTensor calls for this rank, before the first encode.
bool M3SessionFinishWeights(M3Session* s);

// Register one of this rank's weight tensors (host pointer into the mmap).
bool M3SessionRegisterTensor(M3Session* s, const char* name, const void* host,
                             uint64_t bytes, core::GgmlType type);

// Prefill: front embeds + encodes its half and D2H's the residual stream; back
// H2D's it + encodes its half. No sampling here.
bool M3SessionPrefillFront(M3Session* s, const int32_t* h_tokens, uint32_t n,
                           uint32_t kv_pos, float* h_residual_out);
bool M3SessionPrefillBack(M3Session* s, const float* h_residual_in, uint32_t n,
                          uint32_t kv_pos);

// Sample: back runs the output head on the last residual row, D2H's the vocab
// logits, greedy-picks the token. h_logits_out may be null (then only the id).
bool M3SessionSampleBack(M3Session* s, uint32_t last_row, float* h_logits_out,
                         uint32_t* token_out);

// Decode one token: front embeds + encodes its half + D2H residual; back H2D +
// encodes its half (fills its KV). Sampling happens in the next SampleBack.
bool M3SessionDecodeFront(M3Session* s, uint32_t token, uint32_t kv_pos,
                          float* h_residual_out);
bool M3SessionDecodeBack(M3Session* s, const float* h_residual_in, uint32_t kv_pos);

}  // namespace gufo::models::minimax_m3::gpu

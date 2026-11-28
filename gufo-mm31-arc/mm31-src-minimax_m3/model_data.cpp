#include "src/models/minimax_m3/model_data.hpp"

#include <format>
#include <string>

namespace gufo::models::minimax_m3 {

bool LoadMinimaxM3Config(const core::GgufReader& reader, MinimaxM3Config* out,
                         std::string* error) {
  auto read_u32 = [&](const char* key, std::uint32_t* dst) -> bool {
    const auto value = reader.GetMetadataUint32(key);
    if (!value.has_value()) {
      if (error) *error = std::format("minimax-m3 metadata key missing: {}", key);
      return false;
    }
    *dst = *value;
    return true;
  };

  std::uint32_t value = 0;
  if (!read_u32("minimax-m3.block_count", &value)) return false;
  out->block_count = value;
  if (!read_u32("minimax-m3.embedding_length", &value)) return false;
  out->embedding = value;
  if (!read_u32("minimax-m3.expert_count", &value)) return false;
  out->expert_count = value;
  if (!read_u32("minimax-m3.expert_used_count", &value)) return false;
  out->expert_used_count = value;
  if (!read_u32("minimax-m3.expert_shared_count", &value)) return false;
  out->expert_shared_count = value;
  if (!read_u32("minimax-m3.leading_dense_block_count", &value)) return false;
  out->leading_dense_block_count = value;
  if (!read_u32("minimax-m3.context_length", &value)) return false;
  out->context_length = value;
  if (!read_u32("minimax-m3.attention.head_count", &value)) return false;
  out->head_count = value;
  if (!read_u32("minimax-m3.attention.head_count_kv", &value)) return false;
  out->kv_head_count = value;
  if (!read_u32("minimax-m3.attention.key_length", &value)) return false;
  out->key_length = value;
  if (!read_u32("minimax-m3.rope.dimension_count", &value)) return false;
  out->rope_dim = value;
  out->rope_freq_base =
      reader.GetMetadataFloat32("minimax-m3.rope.freq_base").value_or(1e7);
  out->indexer_head_count = reader.GetMetadataUint32("minimax-m3.attention.indexer.head_count").value_or(0);
  out->indexer_key_length = reader.GetMetadataUint32("minimax-m3.attention.indexer.key_length").value_or(0);
  out->indexer_top_k = reader.GetMetadataUint32("minimax-m3.attention.indexer.top_k").value_or(0);
  out->indexer_block_size = reader.GetMetadataUint32("minimax-m3.attention.indexer.block_size").value_or(0);
  out->indexer_local_blocks = reader.GetMetadataUint32("minimax-m3.attention.indexer.local_blocks").value_or(0);

  if (read_u32("minimax-m3.feed_forward_length", &value)) {
    out->feed_forward_length = value;
  } else {
    out->feed_forward_length = 12288;
  }

  // M3.1-Flash MoE routing metadata (from official config).
  out->routed_scaling_factor = reader.GetMetadataFloat32("minimax-m3.moe.routed_scaling_factor").value_or(2.0f);
  const auto rub_str = reader.GetMetadataString("minimax-m3.moe.use_routing_bias");
  out->use_routing_bias = rub_str.has_value() && rub_str.value() == "true";

  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  out->vocab = tokens.empty() ? 200064 : static_cast<std::uint32_t>(tokens.size());

  return true;
}

static void RecordSlot(const core::GgufReader& reader, const std::string& name,
                       MinimaxM3Inventory* inv) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr) {
    inv->missing_tensors++;
    return;
  }
  inv->matched_tensors++;
  inv->resident_bytes += tensor->size_bytes;
  if (!tensor->sized) {
    inv->unsized_tensors++;
  }
}

void WalkMinimaxM3Inventory(
                            const core::GgufReader& reader,
                            const MinimaxM3Config& cfg,
                            MinimaxM3Inventory* out) {
  out->matched_tensors = 0;
  out->missing_tensors = 0;
  out->resident_bytes = 0;
  out->unsized_tensors = 0;
  out->tensor_meta.clear();

  for (std::uint32_t i = 0; i < cfg.block_count; i++) {
    const auto layer = std::format("blk.{}", i);
    const bool dense = i < cfg.leading_dense_block_count;

    const char* common_slots[] = {
        ".attn_q.weight", ".attn_k.weight",
        ".attn_v.weight", ".attn_output.weight",
        ".attn_q_norm.weight", ".attn_k_norm.weight",
        ".attn_norm.weight", ".ffn_norm.weight",
    };
    for (const char* suffix : common_slots) {
      RecordSlot(reader, std::format("{}{}", layer, suffix), out);
    }

    if (dense) {
      RecordSlot(reader, std::format("{}.ffn_down.weight", layer), out);
      RecordSlot(reader, std::format("{}.ffn_gate.weight", layer), out);
      RecordSlot(reader, std::format("{}.ffn_up.weight", layer), out);
      continue;
    }

    const char* expert_slots[] = {
        ".ffn_down_exps.weight", ".ffn_down_exps.scale",
        ".ffn_down_exps.input_scale",
        ".ffn_gate_exps.weight", ".ffn_gate_exps.scale",
        ".ffn_gate_exps.input_scale",
        ".ffn_up_exps.weight", ".ffn_up_exps.scale",
        ".ffn_up_exps.input_scale",
        ".ffn_down_shexp.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_gate_inp.weight",
    };
    for (const char* s : expert_slots) {
      auto name = std::format("{}{}", layer, s);
      RecordSlot(reader, name, out);
    }
  }

  RecordSlot(reader, "token_embd.weight", out);
  RecordSlot(reader, "output.weight", out);
  RecordSlot(reader, "output_norm.weight", out);

  for (const auto& t : reader.GetTensors()) {
    TensorMeta meta;
    meta.name = std::string(t.name);
    meta.type = t.type;
    meta.dimensions = t.dimensions;
    meta.size_bytes = t.size_bytes;
    meta.offset = t.offset;
    meta.sized = t.sized;
    meta.data = t.data;
    out->tensor_meta[meta.name] = meta;
  }
}

ext::TextRunnerResourceClaim ClaimFromInventory(const MinimaxM3Config& cfg,
                                                const MinimaxM3Inventory& inv) {
  ext::TextRunnerResourceClaim claim;
  if (inv.unsized_tensors == 0) {
    claim.resident_weights_bytes = inv.resident_bytes;
  } else {
    claim.resident_weights_bytes = std::nullopt;
  }
  const std::uint64_t kv_bytes_per_token =
      2u * cfg.kv_head_count * cfg.key_length * sizeof(std::uint16_t);
  const std::uint64_t indexer_window_tokens =
      (static_cast<std::uint64_t>(cfg.leading_dense_block_count) +
       cfg.indexer_local_blocks) *
      cfg.indexer_block_size;
  const std::uint64_t indexer_bytes_per_layer =
      2u * cfg.indexer_head_count * cfg.indexer_key_length *
      sizeof(std::uint16_t) * indexer_window_tokens;
  claim.state_capacity_bytes =
      cfg.block_count *
      (static_cast<std::uint64_t>(cfg.context_length) * kv_bytes_per_token +
       indexer_bytes_per_layer);
  return claim;
}

const TensorMeta* FindTensorMeta(const MinimaxM3Inventory& inv,
                                 std::string_view name) noexcept {
  auto it = inv.tensor_meta.find(std::string(name));
  return it == inv.tensor_meta.end() ? nullptr : &it->second;
}

}  // namespace gufo::models::minimax_m3

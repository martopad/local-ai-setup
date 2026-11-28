#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>

namespace gufo::models::minimax_m3 {

struct MinimaxM3Config {
  std::uint32_t block_count{0};
  std::uint32_t embedding{0};
  std::uint32_t expert_count{0};
  std::uint32_t expert_used_count{0};
  std::uint32_t expert_shared_count{0};
  std::uint32_t leading_dense_block_count{0};
  std::uint32_t context_length{0};
  std::uint32_t head_count{0};
  std::uint32_t kv_head_count{0};
  std::uint32_t key_length{0};
  std::uint32_t rope_dim{0};
  double rope_freq_base{1e7};
  std::uint32_t indexer_head_count{0};
  std::uint32_t indexer_key_length{0};
  std::uint32_t indexer_top_k{0};
  std::uint32_t indexer_block_size{0};
  std::uint32_t indexer_local_blocks{0};
  std::uint32_t vocab{0};
  std::uint32_t feed_forward_length{0};
  float routed_scaling_factor{2.0f};
  bool use_routing_bias{false};

  bool operator==(const MinimaxM3Config&) const = default;
};

bool LoadMinimaxM3Config(const core::GgufReader& reader, MinimaxM3Config* out,
                         std::string* error);

struct TensorMeta {
  std::string name;
  core::GgmlType type{core::GgmlType::kF16};
  std::vector<std::uint64_t> dimensions;
  std::uint64_t size_bytes{0};
  std::uint64_t offset{0};
  bool sized{true};
  const void* data{nullptr};
};

struct MinimaxM3Inventory {
  std::uint32_t matched_tensors{0};
  std::uint32_t missing_tensors{0};
  std::uint64_t resident_bytes{0};
  std::uint32_t unsized_tensors{0};
  std::map<std::string, TensorMeta> tensor_meta;
};

void WalkMinimaxM3Inventory(const core::GgufReader& reader,
                            const MinimaxM3Config& cfg,
                            MinimaxM3Inventory* out);

inline void WalkMinimaxM3TensorMeta(const core::GgufReader& reader,
                                    const MinimaxM3Config& cfg,
                                    MinimaxM3Inventory* out) {
  WalkMinimaxM3Inventory(reader, cfg, out);
}

ext::TextRunnerResourceClaim ClaimFromInventory(const MinimaxM3Config& cfg,
                                                const MinimaxM3Inventory& inv);

const TensorMeta* FindTensorMeta(const MinimaxM3Inventory& inv,
                                 std::string_view name) noexcept;

}  // namespace gufo::models::minimax_m3

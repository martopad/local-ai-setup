#pragma once

// Host-side runner for the MiniMax M3.1 extension.
// Carries the GGUF-derived descriptor and tensor-inventory metadata.

#include <cstdint>
#include <memory>
#include <string>

#include "gufo/ext/text.hpp"

#include "src/models/minimax_m3/model_data.hpp"
#include "src/models/minimax_m3/kernels/m3_gpu_session.hpp"
#include "src/models/minimax_m3/m3_tcp_transport.hpp"

namespace gufo::models::minimax_m3 {



struct MinimaxM3RunnerState : public ext::TextRunnerState {
  std::vector<float> kv_cache_k;
  std::vector<float> kv_cache_v;
  std::vector<float> hidden;
  std::vector<float> ff_hidden;
  std::vector<float> ffn_hidden;
  std::vector<float> logits;
  uint32_t kv_pos{0};
  uint32_t seq_len{0};
  uint32_t last_ntok{0};
  bool invalidated_{false};

  void Invalidate() noexcept override {
    invalidated_ = true;
    kv_pos = 0;
    seq_len = 0;
  }
};

class MinimaxM3TextRunner final : public ext::TextModelRunner {
 public:
  MinimaxM3TextRunner(std::shared_ptr<const core::GgufReader> reader,
                      MinimaxM3Config config, MinimaxM3Inventory inventory,
                      ext::TextRunnerResourceClaim claim,
                      std::uint32_t max_context);

  [[nodiscard]] ext::TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] ext::TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<ext::TextExecutionPlan> SupportedPlans()
      const override;

  [[nodiscard]] std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<ext::TextRunnerToken>>
  RenderAndTokenize(const ext::ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const override;
  [[nodiscard]] std::uint32_t VocabularySize() const override;
  /// Set up the 2-box pipeline (rank-aware load + transport); no-op when not TP.
  void SetupPipeline(const ext::TextRunnerOptions& options);

  [[nodiscard]] ext::TextPrefillStep Prefill(
      ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override;
  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override;
  [[nodiscard]] std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override;

  [[nodiscard]] std::unique_ptr<ext::TextRunnerState> CreateState()
      const override;

 private:
  [[noreturn]] void NotImplemented(std::string_view what) const;

  std::shared_ptr<const core::GgufReader> reader_;
  MinimaxM3Config config_{};
  MinimaxM3Inventory inventory_{};
  ext::TextRunnerResourceClaim claim_{};
  std::uint32_t max_context_{0};

  // 2-box pipeline (gufo serve --tp-world-size 2). rank0 = front (embed + layers [0..lo_split)),
  // rank1 = back (layers [lo_split..n_layer) + output head). Handoff over the transport.
  std::shared_ptr<ext::TextTpTransport> transport_;
  M3TcpTransport* tcp_{nullptr};
  gpu::M3Session* session_{nullptr};
  std::uint32_t rank_{0}, world_{1}, lo_{0}, hi_{0};
  mutable std::vector<float> h_resid_;
  mutable std::vector<std::int32_t> h_tokens_;

  // Cached tokenizer (lazily initialized from GGUF)
  mutable std::unique_ptr<class MinimaxM3Tokenizer> tokenizer_;
};

/// Factory: opens the reader, probes the architecture, loads config and
/// walks the tensor inventory.  Returns nullptr and fills `error` on failure.
std::shared_ptr<ext::TextModelRunner> CreateMinimaxM3TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::minimax_m3

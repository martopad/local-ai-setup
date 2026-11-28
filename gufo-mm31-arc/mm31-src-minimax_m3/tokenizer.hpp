#pragma once

// MiniMax-M3.1 tokenizer: BPE-style with SentencePiece compatibility.
// Reads vocabulary from tokenizer.ggml.tokens (string array tensor in GGUF).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gufo/ext/text.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::minimax_m3 {

class MinimaxM3Tokenizer {
 public:
  /// Create tokenizer from GGUF reader. Reads tokenizer.ggml.tokens and
  /// special token IDs from metadata.
  [[nodiscard]] static std::unique_ptr<MinimaxM3Tokenizer> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Create tokenizer from pre-parsed tokens (for tests/fixtures).
  [[nodiscard]] static std::unique_ptr<MinimaxM3Tokenizer> CreateFromTokens(
      std::vector<std::string> tokens, std::string* error_msg = nullptr);

  /// Encode text \xE2\x86\x92 token IDs. If add_bos/add_eos is true, prepends/appends
  /// the special tokens regardless of what's in the GGUF metadata.
  [[nodiscard]] std::vector<ext::TextRunnerToken> Encode(
      std::string_view text, bool add_bos = false,
      bool add_eos = false) const;

  /// Decode token IDs \xE2\x86\x92 text.
  [[nodiscard]] std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const;

  /// Decode a single token.
  [[nodiscard]] std::string DecodeToken(ext::TextRunnerToken id) const;

  [[nodiscard]] std::uint32_t VocabSize() const {
    return static_cast<std::uint32_t>(vocab_.size());
  }
  [[nodiscard]] std::uint32_t BosTokenId() const { return bos_token_id_; }
  [[nodiscard]] std::uint32_t EosTokenId() const { return eos_token_id_; }

 public:
  explicit MinimaxM3Tokenizer(std::vector<std::string> tokens);

 private:

  void BuildVocab(const std::vector<std::string>& tokens);
  std::vector<ext::TextRunnerToken> EncodeWithTokens(
      std::string_view text) const;

  std::vector<std::string> vocab_;
  std::unordered_map<std::string, std::uint32_t> token_to_id_;
  std::uint32_t bos_token_id_{0};
  std::uint32_t eos_token_id_{0};
  std::uint32_t pad_token_id_{0};
  bool add_bos_{false};
  bool add_eos_{false};
  std::string model_type_{"bpe"};
};

}  // namespace gufo::models::minimax_m3

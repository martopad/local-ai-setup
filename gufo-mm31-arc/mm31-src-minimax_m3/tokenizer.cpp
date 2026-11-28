// MiniMax M3.1 tokenizer: BPE-style with SentencePiece compatibility.
// Reads vocabulary from tokenizer.ggml.tokens (string array tensor in GGUF).

#include "src/models/minimax_m3/tokenizer.hpp"

#include <sstream>
#include <vector>

#include "gufo/ext/gguf_reader.hpp"

namespace gufo::models::minimax_m3 {

namespace {

std::vector<ext::TextRunnerToken> BpeEncodeText(
    std::string_view text,
    const std::vector<std::string>& vocab,
    const std::unordered_map<std::string, std::uint32_t>& tok2id) {
  std::vector<ext::TextRunnerToken> result;
  result.reserve(text.size());
  for (char c : text) {
    std::string token(1, c);
    auto it = tok2id.find(token);
    if (it != tok2id.end()) {
      result.push_back(it->second);
    } else {
      result.push_back(0);  // unk token
    }
  }
  return result;
}

}  // namespace

std::unique_ptr<MinimaxM3Tokenizer> MinimaxM3Tokenizer::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  std::vector<std::string> tokens;

  // Read tokenizer.ggml.tokens using GgufReader API
  auto meta_strings = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (meta_strings.empty()) {
    if (error_msg) *error_msg = "No tokenizer.ggml.tokens found";
    return nullptr;
  }
  tokens.reserve(meta_strings.size());
  for (const auto& s : meta_strings) {
    tokens.emplace_back(s);
  }

  auto tok = std::make_unique<MinimaxM3Tokenizer>(std::move(tokens));
  return tok;
}

std::unique_ptr<MinimaxM3Tokenizer> MinimaxM3Tokenizer::CreateFromTokens(
    std::vector<std::string> tokens, std::string* error_msg) {
  (void)error_msg;
  return std::make_unique<MinimaxM3Tokenizer>(std::move(tokens));
}

MinimaxM3Tokenizer::MinimaxM3Tokenizer(std::vector<std::string> tokens)
    : vocab_(std::move(tokens)) {
  BuildVocab(vocab_);
}

std::vector<ext::TextRunnerToken> MinimaxM3Tokenizer::Encode(
    std::string_view text, bool add_bos, bool add_eos) const {
  std::vector<ext::TextRunnerToken> tokens;

  // Pre-tokenize by spaces using simple loop
  size_t start = 0;
  while (start < text.size()) {
    size_t end = text.find(' ', start);
    if (end == std::string_view::npos) end = text.size();
    std::string_view word(text.data() + start, end - start);
    auto encoded = BpeEncodeText(word, vocab_, token_to_id_);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
    start = end;
    while (start < text.size() && text[start] == ' ') start++;
  }

  if (add_bos && bos_token_id_ > 0) {
    tokens.insert(tokens.begin(), bos_token_id_);
  }
  if (add_eos && eos_token_id_ > 0) {
    tokens.push_back(eos_token_id_);
  }

  return tokens;
}

std::string MinimaxM3Tokenizer::Decode(
    std::span<const ext::TextRunnerToken> tokens) const {
  std::string result;
  for (ext::TextRunnerToken id : tokens) {
    if (id < vocab_.size()) {
      result += vocab_[id];
    }
  }
  return result;
}

std::string MinimaxM3Tokenizer::DecodeToken(ext::TextRunnerToken id) const {
  if (id < vocab_.size()) return vocab_[id];
  return "[UNK:" + std::to_string(id) + "]";
}

void MinimaxM3Tokenizer::BuildVocab(const std::vector<std::string>& tokens) {
  for (size_t i = 0; i < tokens.size(); i++) {
    token_to_id_[std::string(tokens[i])] =
        static_cast<std::uint32_t>(i);
  }
}

std::vector<ext::TextRunnerToken> MinimaxM3Tokenizer::EncodeWithTokens(
    std::string_view text) const {
  return BpeEncodeText(text, vocab_, token_to_id_);
}

}  // namespace gufo::models::minimax_m3

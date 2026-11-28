// MiniMax M3.1 driver implementation.
// Implements the prompt, benchmark, and chat CLI drivers.

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/minimax_m3/runner.hpp"

namespace gufo::models::minimax_m3 {

namespace {

static std::vector<double> Softmax(std::span<const float> logits) {
  float max_val = -1e30f;
  for (float v : logits) max_val = std::fmaxf(max_val, v);
  double sum = 0.0;
  std::vector<double> probs(logits.size());
  for (size_t i = 0; i < logits.size(); i++) {
    probs[i] = std::exp(static_cast<double>(logits[i] - max_val));
    sum += probs[i];
  }
  for (auto& p : probs) p /= sum;
  return probs;
}

}  // namespace

int RunMinimaxM3Benchmark(
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start) {
  (void)opt;
  (void)reader;
  (void)model_load_start;
  std::cerr << "Error: minimax_m3 v0 skeleton: the HIP engine body is not implemented yet (bench driver)\n";
  return 1;
}

int RunMinimaxM3Prompt(const ext::TextPromptOptions& opt,
                       const core::GgufReader& reader,
                       std::chrono::steady_clock::time_point model_load_start) {
  (void)model_load_start;

  std::string error;
  ext::TextRunnerOptions runner_opts{};
  runner_opts.reader = std::shared_ptr<const core::GgufReader>(
      static_cast<const core::GgufReader*>(&reader),
      [](const core::GgufReader*) {});
  runner_opts.max_context = static_cast<std::uint32_t>(opt.max_tokens);
  auto runner = CreateMinimaxM3TextRunner(runner_opts, &error);
  if (!runner) {
    std::cerr << "Error: " << error << "\n";
    return 1;
  }

  // Tokenize the prompt
  auto prompt_tokens = runner->Tokenize(opt.prompt_text);
  if (prompt_tokens.empty()) {
    std::cerr << "Error: empty tokenization\n";
    return 1;
  }

  // Print tokenization info
  std::cout << "Tokens: " << prompt_tokens.size() << "\n";
  for (size_t i = 0; i < std::min(prompt_tokens.size(), size_t(30)); i++) {
    std::cout << "  [" << i << "] " << prompt_tokens[i]
              << " -> \"" << runner->Decode(std::span{&prompt_tokens[i], 1}) << "\"\n";
  }
  if (prompt_tokens.size() > 30) {
    std::cout << "  ... (" << (prompt_tokens.size() - 30) << " more tokens)\n";
  }

  // Full inference loop
  std::size_t max_gen = std::min<std::size_t>(opt.max_tokens, 50u);
  MinimaxM3RunnerState state{};

  // Prefill step
  auto prefill = runner->Prefill(state, prompt_tokens, 0, prompt_tokens.size());
  if (!prefill.decode_ready) {
    std::cerr << "Error: prefill did not finish decoding\n";
    return 1;
  }

  std::cout << "\nGeneration: ";
  std::cout.flush();

  std::vector<ext::TextRunnerToken> generated(prompt_tokens);
  for (size_t i = 0; i < max_gen; i++) {
    sampling::SamplerState sampler;
    opt.sampling.temperature;

    auto selection = runner->SelectNext(state, sampler);
    if (selection.stop) {
      std::cout << "\n[EOS]\n";
      break;
    }

    generated.push_back(selection.token);
    std::cout << selection.piece;
    std::cout.flush();

    runner->Advance(state, selection.token);
  }

  std::cout << "\nTotal: " << generated.size() << " tokens ("
            << prompt_tokens.size() << " prompt + "
            << (generated.size() - prompt_tokens.size()) << " generated)\n";

  return 0;
}

int RunMinimaxM3Chat(const ext::TextPromptOptions& opt,
                     const core::GgufReader& reader,
                     std::chrono::steady_clock::time_point model_load_start) {
  (void)model_load_start;

  std::string error;
  ext::TextRunnerOptions runner_opts{};
  runner_opts.reader = std::shared_ptr<const core::GgufReader>(
      static_cast<const core::GgufReader*>(&reader),
      [](const core::GgufReader*) {});
  runner_opts.max_context = static_cast<std::uint32_t>(opt.max_tokens);
  auto runner = CreateMinimaxM3TextRunner(runner_opts, &error);
  if (!runner) {
    std::cerr << "Error: " << error << "\n";
    return 1;
  }

  // Chat mode
  ext::ChatRequest chat_req;
  chat_req.messages.emplace_back(ext::ChatRole::kUser, opt.prompt_text);

  auto rendered = runner->RenderAndTokenize(chat_req);
  if (!rendered || rendered->empty()) {
    std::cerr << "Error: chat tokenization failed\n";
    return 1;
  }

  std::cout << "Chat tokens: " << rendered->size() << "\n";
  std::cout << "Rendered prompt: " << runner->Decode(std::span{*rendered}) << "\n";

  MinimaxM3RunnerState state{};
  auto prefill = runner->Prefill(state, *rendered, 0, rendered->size());
  if (!prefill.decode_ready) {
    std::cerr << "Error: chat prefill did not finish decoding\n";
    return 1;
  }

  std::cout << "\nResponse: ";
  std::vector<ext::TextRunnerToken> generated = *rendered;
  for (size_t i = 0; i < opt.max_tokens; i++) {
    sampling::SamplerState sampler;
    opt.sampling.temperature;

    auto selection = runner->SelectNext(state, sampler);
    if (selection.stop) { std::cout << "[EOS]"; break; }

    generated.push_back(selection.token);
    std::cout << selection.piece;
    std::cout.flush();

    runner->Advance(state, selection.token);
  }
  std::cout << "\n[Done]\n";

  return 0;
}

}  // namespace gufo::models::minimax_m3

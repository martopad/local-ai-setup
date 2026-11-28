#include <gufo/ext/generated/minimax_m3_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/minimax_m3/probe.hpp"
#include "src/models/minimax_m3/runner.hpp"
#include "src/models/minimax_m3/m3_tcp_transport.hpp"

namespace gufo::models::minimax_m3 {

#if defined(ENGINE_ENABLE_HIP)
int RunMinimaxM3Benchmark(
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start);

int RunMinimaxM3Prompt(const ext::TextPromptOptions& opt,
                       const core::GgufReader& reader,
                       std::chrono::steady_clock::time_point model_load_start);

int RunMinimaxM3Chat(const ext::TextPromptOptions& opt,
                     const core::GgufReader& reader,
                     std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace gufo::models::minimax_m3

void minimax_m3_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_minimax_m3::kProvider_minimax3);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "minimax3",
      .probe = &gufo::models::minimax_m3::ProbeMinimaxM3,
      .probe_gguf = &gufo::models::minimax_m3::ProbeMinimaxM3Gguf,
      .create = &gufo::models::minimax_m3::CreateMinimaxM3TextRunner,
      .bench_driver = &gufo::models::minimax_m3::RunMinimaxM3Benchmark,
      .prompt_driver = &gufo::models::minimax_m3::RunMinimaxM3Prompt,
      .chat_driver = &gufo::models::minimax_m3::RunMinimaxM3Chat,
      // The C3 shards store experts in UD-Q3_K_XL, a storage type core
      // cannot size; this provider owns those tensors.
      .create_tp_transport =
          +[](const gufo::ext::TextTpTransportOptions& o, std::string* err)
          -> std::shared_ptr<gufo::ext::TextTpTransport> {
            return gufo::models::minimax_m3::M3TcpTransport::Create(o, err);
          },
      .accepts_unsized_tensors = true,
      .speculative_defaults = {
          {.backend = "dflash2", .max_draft_tokens = 7, .min_draft_tokens = 1},
      },
  });
#endif
}

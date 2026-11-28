#include "src/models/minimax_m3/probe.hpp"

#include <filesystem>
#include <string>

namespace gufo::models::minimax_m3 {

bool ProbeMinimaxM3Gguf(const core::GgufReader& reader) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  return architecture == "minimax-m3";
}

bool ProbeMinimaxM3(std::string_view model_root) {
  try {
    std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) {
      return false;
    }
    if (std::filesystem::is_regular_file(p)) {
      std::string err;
      auto reader = core::GgufReader::OpenFile(p.string(), &err);
      if (!reader)
        return false;
      return ProbeMinimaxM3Gguf(*reader);
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::minimax_m3

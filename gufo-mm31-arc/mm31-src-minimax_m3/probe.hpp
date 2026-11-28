#pragma once

// Host-side GGUF probe for the MiniMax M3.1 architecture.
// GPU-free and deterministic; safe to call against partial/head files.

#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::minimax_m3 {

/// True when the GGUF reports general.architecture == "minimax-m3".
/// The M3.1 C3 shards use a GGUF VERSION 3 file (see /root/mm31-c3-head.bin);
/// gufo's GgufReader already accepts that header format.
bool ProbeMinimaxM3Gguf(const core::GgufReader& reader);

/// Path form of the same probe: true when `model_root` opens as a GGUF with
/// architecture "minimax-m3". Anything that fails to open or parse is false.
bool ProbeMinimaxM3(std::string_view model_root);

}  // namespace gufo::models::minimax_m3

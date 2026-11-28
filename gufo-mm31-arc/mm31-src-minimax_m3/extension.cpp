#include <gufo/ext/registry.hpp>

namespace gufo::models::minimax_m3 {

}  // namespace gufo::models::minimax_m3

// The extension entry. Provider registration lives in provider.cpp
// (minimax_m3_provider_register); there is no host-side tool dialect or
// other entry work yet, so this is a no-op, as in qwen38_flash_next.
void minimax_m3_register(gufo::ext::Registry& registry) { (void)registry; }

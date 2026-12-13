#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/kokkos/engine/graph.hpp"

namespace kamerton::kokkos::engine {

/** Captures the complete finite gradient inventory in canonical TensorPack. */
[[nodiscard]] std::vector<std::byte>
dump_gradients(const GradientRegistry &gradients);

/** Authenticates and uploads a complete snapshot for the already admitted
 * source generation. Producer-report admission must precede this call.
 */
[[nodiscard]] GradientRegistry load_gradients(const InitializedEngine &engine,
                                              std::span<const std::byte> bytes,
                                              std::string_view expected_sha256,
                                              std::string batch_identity);

} // namespace kamerton::kokkos::engine

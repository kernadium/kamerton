#pragma once

#include "../graph/graph_request.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"

namespace kamerton::kokkos::runner::detail {

/** Actual resident graph result. No public result/verdict envelope. */
struct PrivateGraphStep final {
  engine::GraphBackwardResult backward;
  std::vector<tensorpack::TensorRecord> activation_cache;
};

struct GraphSelftestObservations final {
  std::vector<tensorpack::TensorRecord> activation_cache;
  std::vector<tensorpack::TensorRecord> backward;
  std::vector<std::byte> gradients;
};

[[nodiscard]] PrivateGraphStep execute_private_graph(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine &owner, const artifacts::ArtifactPayload &input,
    const artifacts::ArtifactPayload &target, bool observe_cache = false);

[[nodiscard]] GraphSelftestObservations
execute_graph_selftest(std::span<const std::byte> fixture_bytes,
                       const contracts::protocol::ArtifactReference &selected,
                       std::span<const artifacts::ArtifactPayload> dependencies,
                       const contracts::protocol::detail::JsonValue &execution);

} // namespace kamerton::kokkos::runner::detail

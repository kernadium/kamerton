#pragma once

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/graph_selftest_input.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::runner::detail {

/** Private actual observations; existing native TensorPack records, not a
 * selected public selftest artifact/result envelope or tolerance verdict. */
struct GraphSelftestObservations final {
  std::vector<tensorpack::TensorRecord> activation_cache;
  std::vector<tensorpack::TensorRecord> backward;
  std::vector<tensorpack::TensorRecord> gradients;
};

/** Same production graph for private fixture orchestration over an already
 * authenticated engine owner; no expected data and no public producer claims.
 */
[[nodiscard]] GraphSelftestObservations
observe_private_graph(const configuration::AdmittedConfiguration &configuration,
                      engine::InitializedEngine const &owner,
                      const ::kamerton::artifacts::ArtifactPayload &input,
                      const ::kamerton::artifacts::ArtifactPayload &target,
                      bool observe_cache = true);

/** Exact selected template, manifest and four source payloads. Expected
 * answers cannot enter this executor. The admitted GPU route uses its actual
 * ordinary graph; a backend-free image refuses instead of evaluating it. */
[[nodiscard]] GraphSelftestObservations execute_graph_selftest(
    std::span<const std::byte> fixture_bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &selected,
    std::span<const ::kamerton::artifacts::ArtifactPayload> dependencies,
    const ::kamerton::contracts::protocol::detail::JsonValue &execution);

} // namespace kamerton::hip::runner::detail

#pragma once

#include <optional>
#include <string>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

namespace kamerton::hip::runner {

/** Native ordinary-init result, retained privately until atomic publication. */
struct InitializationArtifacts final {
  engine::EngineStateDump parameters;
  configuration::AuthenticatedInitializationRecord initialization_record;
  std::optional<optimizer::OptimizerStateDump> optimizer_state;
};

/** Materializes ordinary non-golden initialization in acyclic authority order.
 * Paths are the intended ordinary
 * ::kamerton::contracts::protocol::ArtifactReference paths, not read inputs.
 */
[[nodiscard]] InitializationArtifacts create_initialization_artifacts(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::string parameter_path, std::optional<std::string> optimizer_state_path,
    const std::optional<engine::capacity::MaterializationLimit> &limit =
        engine::capacity::query_host_materialization_limit());

} // namespace kamerton::hip::runner

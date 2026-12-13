#pragma once

#include <optional>
#include <string>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"

namespace kamerton::kokkos::runner {

/** Ordinary init outputs, assembled privately before publication. */
struct InitializationArtifacts final {
  engine::EngineStateDump parameters;
  ::kamerton::configuration::AuthenticatedInitializationRecord
      initialization_record;
  std::optional<optimizer::OptimizerCheckpointDump> optimizer_state;
};

[[nodiscard]] InitializationArtifacts create_initialization_artifacts(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::string parameter_path,
    std::optional<std::string> optimizer_state_tensorpack_path);

} // namespace kamerton::kokkos::runner

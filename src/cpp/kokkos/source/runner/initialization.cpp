#include "kamerton/kokkos/runner/initialization.hpp"

#include <optional>
#include <utility>

#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/runner/initialization_orchestration.hpp"

namespace kamerton::kokkos::runner {

InitializationArtifacts create_initialization_artifacts(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::string parameter_path,
    std::optional<std::string> optimizer_state_tensorpack_path) {
  const auto &optimizer = configuration.optimizer_configuration();
  if (configuration.workload_configuration().has_value() ||
      optimizer.has_value() != optimizer_state_tensorpack_path.has_value()) {
    throw engine::EngineError(
        engine::EngineErrorCode::graph_operation_refused,
        "init requires null workload and exactly the optimizer branch outputs");
  }
  return ::kamerton::runner::initialize_artifacts<InitializationArtifacts>(
      configuration, initialization,
      {
          .parameter_path = std::move(parameter_path),
          .optimizer_state_path = std::move(optimizer_state_tensorpack_path),
      },
      engine::initialize, engine::dump_state,
      [&](const engine::InitializedEngine &owner,
          const auto &make_training_record) {
        const auto state =
            optimizer::create_state(configuration.model_configuration(),
                                    *optimizer, owner.parameter_registry());
        // The initial record binds the raw state TensorPack, not the
        // descriptor. Only after that record exists can its hash root the
        // ledger and descriptor.
        const auto tensorpack = optimizer::dump_state(
            configuration, owner.parameter_registry(), state);
        auto lineage = make_training_record(tensorpack.artifact().byte_count(),
                                            tensorpack.artifact().sha256());
        const auto ledger =
            optimizer::NeuronResetLedgerState::root(lineage.sha256());
        auto checkpoint = optimizer::dump_checkpoint(
            configuration, owner.parameter_registry(), state, ledger);
        ::kamerton::runner::require_stable_initial_state_bytes(
            tensorpack.bytes(), checkpoint.state_tensorpack_bytes, [] {
              return std::logic_error(
                  "initial state changed while binding its lineage");
            });
        return std::pair(std::move(lineage), std::move(checkpoint));
      });
}

} // namespace kamerton::kokkos::runner

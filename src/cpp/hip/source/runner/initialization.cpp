#include "kamerton/hip/runner/initialization.hpp"

#include <utility>

#include "../optimizer/persistence/persistence_internal.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/materialization_capacity.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/runner/initialization_orchestration.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::hip::runner {
namespace {

void require_initialization_capacity(
    const configuration::AdmittedConfiguration &configuration,
    const std::optional<engine::capacity::MaterializationLimit> &limit) {
  if (!limit.has_value()) {
    return;
  }
  namespace wire = ::kamerton::tensorpack::serialization;
  try {
    const auto &model = configuration.model_configuration();
    const auto plan = configuration::plan_parameter_shapes(model);
    const auto payload = engine::capacity::known_parameter_payload_bytes(model);
    auto bytes = wire::checked_add(
        engine::capacity::known_parameter_materialization_bytes(model),
        payload);
    if (const auto &optimizer_configuration =
            configuration.optimizer_configuration();
        optimizer_configuration.has_value()) {
      const auto state = optimizer::detail::state_resource_budget(
          model, *optimizer_configuration);
      // At ordinary dump peak: native moments, retained first encoded state,
      // second dump's TensorRecords and its encoded bytes coexist. The
      // parameter registry and its encoded artifact remain retained as well.
      bytes = wire::checked_add(
          bytes, wire::checked_multiply(state.maximum_total_payload_bytes, 4U));
      bytes = wire::checked_add(
          bytes, wire::checked_multiply(
                     plan.size(), sizeof(optimizer::OptimizerParameterState)));
      bytes = wire::checked_add(
          bytes, wire::checked_multiply(state.maximum_tensor_count,
                                        sizeof(tensorpack::TensorRecord)));
    }
    engine::capacity::require_known_materialization(bytes, limit,
                                                    "ordinary initialization");
  } catch (const tensorpack::TensorPackFormatError &error) {
    throw engine::EngineError(engine::EngineErrorCode::resource_budget_overflow,
                              error.what());
  }
}

} // namespace

InitializationArtifacts create_initialization_artifacts(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::string parameter_path, std::optional<std::string> optimizer_state_path,
    const std::optional<engine::capacity::MaterializationLimit> &limit) {
  if (configuration.workload_configuration().has_value()) {
    throw configuration::ConfigurationError(
        "init requires null workload_configuration");
  }
  const bool training = configuration.optimizer_configuration().has_value();
  if (training != optimizer_state_path.has_value()) {
    throw configuration::ConfigurationError(
        "init output paths disagree with optimizer presence");
  }
  require_initialization_capacity(configuration, limit);
  return ::kamerton::runner::initialize_artifacts<InitializationArtifacts>(
      configuration, initialization,
      {
          .parameter_path = std::move(parameter_path),
          .optimizer_state_path = std::move(optimizer_state_path),
      },
      engine::initialize,
      static_cast<engine::EngineStateDump (*)(
          const engine::InitializedEngine &)>(&engine::dump_state),
      [&](const engine::InitializedEngine &initialized,
          const auto &make_training_record) {
        auto state = optimizer::create_state(configuration,
                                             initialized.parameter_registry());
        const auto state_bytes = optimizer::dump_state_tensorpack(
            configuration, initialized.parameter_registry(), state);
        auto record =
            make_training_record(static_cast<std::uint64_t>(state_bytes.size()),
                                 cryptography::sha256_hex(state_bytes));
        const optimizer::OptimizerStateAndLedger joined(
            std::move(state),
            optimizer::NeuronResetGenerationLedger::root(record.sha256()));
        auto dump = optimizer::dump_state(
            configuration, initialized.parameter_registry(), joined);
        ::kamerton::runner::require_stable_initial_state_bytes(
            state_bytes, dump.payloads().state_tensorpack_bytes(), [] {
              return optimizer::OptimizerError(
                  optimizer::OptimizerErrorCode::artifact_mismatch,
                  "initial optimizer TensorPack changed during lineage "
                  "binding");
            });
        return std::pair(std::move(record), std::move(dump));
      });
}

} // namespace kamerton::hip::runner

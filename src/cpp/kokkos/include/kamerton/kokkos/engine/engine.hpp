#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>

#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/graph.hpp"
#include "kamerton/kokkos/engine/state.hpp"

namespace kamerton::kokkos::engine {

namespace detail {
class RunnerEngineAccess;
}

/** One owner of a validated model and resident parameter generation. */
class InitializedEngine final
    : public ::kamerton::configuration::MoveOnlyOwnerBase,
      public ::kamerton::configuration::EngineConfigurationOwnerMixin<
          InitializedEngine, ParameterRegistry, ParameterGenerationIdentity,
          configuration::ExecutionConfiguration> {
public:
  [[nodiscard]] const configuration::WorkloadConfiguration &
  workload_configuration() const &;
  [[nodiscard]] const configuration::WorkloadConfiguration &
  workload_configuration() const && = delete;
  [[nodiscard]] const configuration::AuthenticatedInitializationInput &
  initialization_input() const &;
  [[nodiscard]] const configuration::AuthenticatedInitializationInput &
  initialization_input() const && = delete;

private:
  friend class ::kamerton::configuration::EngineConfigurationOwnerMixin<
      InitializedEngine, ParameterRegistry, ParameterGenerationIdentity,
      configuration::ExecutionConfiguration>;
  friend class ResidentPredictionOwner;
  friend class detail::RunnerEngineAccess;
  friend std::vector<tensorpack::TensorRecord>
  dump_activation_cache(const InitializedEngine &engine,
                        const GraphForwardResult &forward_result);
  friend GraphForwardResult
  load_activation_cache(InitializedEngine &engine,
                        const tensorpack::TensorPack &pack,
                        const ParameterGenerationIdentity &generation,
                        std::string batch_identity);
  friend InitializedEngine initialize(
      const configuration::AdmittedConfiguration &configuration,
      const configuration::AuthenticatedInitializationInput &initialization);
  friend InitializedEngine
  load_parameters(const configuration::AdmittedConfiguration &configuration,
                  std::span<const std::byte> bytes,
                  std::string_view expected_sha256,
                  std::optional<configuration::AuthenticatedInitializationInput>
                      initialization);
  friend GraphForwardResult forward(InitializedEngine &engine,
                                    const backend::DeviceTensorView &input,
                                    std::string batch_identity);
  friend GraphBackwardResult backward(InitializedEngine &engine,
                                      const GraphForwardResult &forward_result,
                                      const GraphTarget &target,
                                      std::string_view batch_identity);
  friend void load_state(InitializedEngine &engine,
                         std::span<const std::byte> bytes,
                         const EngineStateArtifact &artifact);

  InitializedEngine(
      ParameterRegistry parameter_registry,
      const configuration::AdmittedConfiguration &configuration,
      std::optional<configuration::AuthenticatedInitializationInput>
          initialization);

  [[nodiscard]] backend::DeviceProductWorkspace &product_workspace();

  ParameterRegistry parameter_registry_;
  configuration::ModelConfiguration model_configuration_;
  configuration::ExecutionConfiguration execution_configuration_;
  std::optional<configuration::WorkloadConfiguration> workload_configuration_;
  bool optimizer_configured_;
  std::optional<configuration::AuthenticatedInitializationInput>
      initialization_input_;
  std::shared_ptr<detail::ForwardAuthority> forward_authority_;
  std::optional<backend::DeviceProductWorkspace> product_workspace_;
};

/** Initialize one complete device-resident GRAPH-001 parameter generation. */
[[nodiscard]] InitializedEngine initialize(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization);

/** Loads exact parameter bytes without executing initialization arithmetic.
 * Absence of a separately authenticated seed cannot authorize reset.
 */
[[nodiscard]] InitializedEngine
load_parameters(const configuration::AdmittedConfiguration &configuration,
                std::span<const std::byte> bytes,
                std::string_view expected_sha256,
                std::optional<configuration::AuthenticatedInitializationInput>
                    initialization = std::nullopt);

} // namespace kamerton::kokkos::engine

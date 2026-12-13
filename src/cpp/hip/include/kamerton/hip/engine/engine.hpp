#pragma once

#include <memory>
#include <span>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/hip/engine/capabilities.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/engine/gradient_registry.hpp"
#include "kamerton/hip/engine/graph.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/engine/state.hpp"

namespace kamerton::hip::engine {

/** One owner of an authenticated configuration and complete parameter state. */
class InitializedEngine final
    : public ::kamerton::configuration::EngineConfigurationOwnerMixin<
          InitializedEngine, ParameterRegistry, ParameterGenerationIdentity,
          configuration::ExecutionConfiguration> {
public:
  InitializedEngine(const InitializedEngine &) = delete;
  InitializedEngine &operator=(const InitializedEngine &) = delete;
  InitializedEngine(InitializedEngine &&) noexcept = default;
  InitializedEngine &operator=(InitializedEngine &&other) noexcept;
  ~InitializedEngine() = default;

  [[nodiscard]] const configuration::WorkloadConfiguration &
  workload_configuration() const &;
  [[nodiscard]] const configuration::WorkloadConfiguration &
  workload_configuration() const && = delete;

private:
  friend class ::kamerton::configuration::EngineConfigurationOwnerMixin<
      InitializedEngine, ParameterRegistry, ParameterGenerationIdentity,
      configuration::ExecutionConfiguration>;
  friend class ResidentPredictionOwner;
  friend void adopt_parameters(InitializedEngine &engine,
                               ParameterRegistry parameters);
  friend InitializedEngine initialize(
      const configuration::AdmittedConfiguration &configuration,
      const configuration::AuthenticatedInitializationInput &initialization);
  friend void load_state(InitializedEngine &engine,
                         std::span<const std::byte> bytes,
                         const EngineStateArtifact &artifact);
  friend InitializedEngine
  load_parameters(const configuration::AdmittedConfiguration &configuration,
                  std::span<const std::byte> bytes,
                  std::string_view expected_sha256);

  InitializedEngine(
      ParameterRegistry parameter_registry,
      configuration::ModelConfiguration model_configuration,
      std::optional<configuration::WorkloadConfiguration>
          workload_configuration,
      configuration::ExecutionConfiguration execution_configuration);

  ParameterRegistry parameter_registry_;
  // Shared lifetime-safe freshness only: no borrowed pointer to this engine.
  // Every successful adoption advances it, even if an external producer
  // repeats a generation label. Predictions never mutate the source token.
  struct ParameterRevision final {
    std::uint64_t value = 0U;
    bool retired = false;
  };
  std::shared_ptr<ParameterRevision> parameter_revision_ =
      std::make_shared<ParameterRevision>();
  configuration::ModelConfiguration model_configuration_;
  std::optional<configuration::WorkloadConfiguration> workload_configuration_;
  configuration::ExecutionConfiguration execution_configuration_;
};

/** Atomically initializes all parameter tensors from admitted configuration. */
[[nodiscard]] InitializedEngine initialize(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization);

/** Bare graph parameter authentication; generation is the recomputed byte
 * fingerprint, never an inferred later training generation. No seed is used.
 */
[[nodiscard]] InitializedEngine
load_parameters(const configuration::AdmittedConfiguration &configuration,
                std::span<const std::byte> bytes,
                std::string_view expected_sha256);

/** Finite model-derived bound before reading an external parameter artifact. */
[[nodiscard]] std::uint64_t
maximum_parameter_state_bytes(const configuration::ModelConfiguration &model);

} // namespace kamerton::hip::engine

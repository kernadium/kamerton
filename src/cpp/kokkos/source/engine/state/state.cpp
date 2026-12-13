#include "kamerton/kokkos/engine/state.hpp"
#include "../engine_internal.hpp"
#include "../execution_profile.hpp"

#include <type_traits>
#include <utility>

#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "state_internal.hpp"

namespace kamerton::kokkos::engine {
namespace shared_tensorpack = ::kamerton::kokkos::tensorpack;
using namespace detail::state_internal;
EngineStateArtifact::EngineStateArtifact(
    std::uint64_t byte_count, std::string sha256,
    ParameterGenerationIdentity parameter_generation,
    std::string parameter_fingerprint,
    configuration::ModelConfiguration model_configuration)
    : EngineStateArtifactBase(byte_count, std::move(sha256),
                              std::move(parameter_generation),
                              std::move(parameter_fingerprint),
                              "engine-state digests must be lowercase SHA-256"),
      model_configuration_(model_configuration) {}

EngineStateDump dump_state(const InitializedEngine &engine) {
  return detail::engine_allocation_boundary("Kokkos engine-state dump", [&] {
    const configuration::ParameterShapePlan plan =
        configuration::plan_parameter_shapes(engine.model_configuration());
    const shared_tensorpack::ResourceBudget budget = resource_budget(plan);
    std::vector<detail::HostParameter> parameters =
        capture_parameters(plan, engine.parameter_registry());
    const ParameterGenerationIdentity parameter_fingerprint =
        detail::fingerprint_host_parameters(parameters);
    const std::vector<shared_tensorpack::TensorRecord> records =
        records_from_parameters(parameters);
    std::vector<std::byte> bytes = encode_state(records, budget);
    const std::uint64_t byte_count = static_cast<std::uint64_t>(bytes.size());
    EngineStateArtifact artifact(
        byte_count, shared_tensorpack::hash_tensor_pack(bytes),
        ParameterGenerationIdentity(
            engine.parameter_generation_identity().value()),
        parameter_fingerprint.value(), engine.model_configuration());
    return EngineStateDump(std::move(bytes), std::move(artifact));
  });
}

void load_state(InitializedEngine &engine, std::span<const std::byte> bytes,
                const EngineStateArtifact &artifact) {
  if (bytes.size() != artifact.byte_count()) {
    throw EngineError(EngineErrorCode::artifact_byte_count_mismatch,
                      "engine-state bytes disagree with artifact byte count");
  }
  if (engine.model_configuration() != artifact.model_configuration()) {
    throw EngineError(
        EngineErrorCode::state_configuration_mismatch,
        "engine-state configuration differs from the live engine");
  }
  detail::engine_allocation_boundary("Kokkos engine-state load", [&] {
    const configuration::ParameterShapePlan plan =
        configuration::plan_parameter_shapes(engine.model_configuration());
    require_registry_inventory(plan, engine.parameter_registry());
    const shared_tensorpack::TensorPack pack =
        authenticate_state(bytes, artifact.sha256(), resource_budget(plan));
    std::vector<detail::HostParameter> parameters =
        parameters_from_records(plan, pack);
    const ParameterGenerationIdentity parameter_fingerprint =
        detail::fingerprint_host_parameters(parameters);
    if (parameter_fingerprint.value() != artifact.parameter_fingerprint()) {
      throw EngineError(
          EngineErrorCode::parameter_fingerprint_mismatch,
          "engine-state values disagree with artifact parameter fingerprint");
    }
    ParameterRegistry candidate = detail::materialize_parameter_registry(
        std::move(parameters),
        ParameterGenerationIdentity(
            artifact.parameter_generation_identity().value()));
    require_registry_inventory(plan, candidate);
    if (candidate.generation_identity() !=
        artifact.parameter_generation_identity()) {
      throw EngineError(EngineErrorCode::parameter_generation_mismatch,
                        "resident candidate generation changed during upload");
    }
    static_assert(std::is_nothrow_move_assignable_v<ParameterRegistry>);
    engine.parameter_registry_ = std::move(candidate);
    engine.forward_authority_.reset();
  });
}

InitializedEngine
load_parameters(const configuration::AdmittedConfiguration &configuration,
                std::span<const std::byte> bytes,
                std::string_view expected_sha256,
                std::optional<configuration::AuthenticatedInitializationInput>
                    initialization) {
  detail::require_graph_execution(configuration.execution_configuration());
  return detail::engine_allocation_boundary("Kokkos parameter load", [&] {
    const auto plan = configuration::plan_parameter_shapes(
        configuration.model_configuration());
    const auto pack =
        authenticate_state(bytes, expected_sha256, resource_budget(plan));
    auto parameters = parameters_from_records(plan, pack);
    auto generation = detail::fingerprint_host_parameters(parameters);
    auto registry = detail::materialize_parameter_registry(
        std::move(parameters), std::move(generation));
    require_registry_inventory(plan, registry);
    return InitializedEngine(std::move(registry), configuration,
                             std::move(initialization));
  });
}

} // namespace kamerton::kokkos::engine

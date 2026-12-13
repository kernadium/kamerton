#include "kamerton/hip/optimizer/reset.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../device/device_reset.hpp"
#include "../optimizer_internal.hpp"
#include "../persistence/persistence_internal.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/neuron_reset_ledger.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "reset_internal.hpp"
#include "reset_representation.hpp"

namespace kamerton::hip::optimizer {
namespace {

namespace wire = ::kamerton::tensorpack::serialization;

struct LedgerAdvance final {
  NeuronResetGenerationLedger ledger;
  std::vector<OptimizerResetSelection> selections;
};

[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration().has_value()) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "optimizer reset requires training configuration");
  }
  return *configuration.optimizer_configuration();
}

[[nodiscard]] std::string parameter_seed_identity(std::uint64_t seed) {
  return ::kamerton::optimizer::representation::parameter_seed_identity(seed);
}

void authenticate_authorities(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const OptimizerResetRequest &request) {
  const auto &values = request.authorities();
  const bool optional_policy_invalid =
      values.policy_identity_sha256().has_value() &&
      !detail::lowercase_sha256(*values.policy_identity_sha256());
  if (values.configuration_identity() != reset_configuration_identity ||
      !detail::lowercase_sha256(values.configuration_sha256()) ||
      !wire::sha256_equal(values.configuration_sha256(),
                          configuration.configuration_sha256()) ||
      !detail::lowercase_sha256(values.current_parameter_generation_id()) ||
      !wire::sha256_equal(values.current_parameter_generation_id(),
                          parameters.generation_identity().value()) ||
      !initialization.initial_state_tensorpack().has_value() ||
      initialization.model_sha256() !=
          configuration::model_sha256(configuration.model_configuration()) ||
      values.initialization_event_identity_sha256() !=
          initialization.sha256() ||
      values.parameter_seed_identity() !=
          parameter_seed_identity(initialization.parameter_seed()) ||
      !detail::lowercase_sha256(values.generation_ledger_sha256()) ||
      !detail::lowercase_sha256(
          values.initialization_event_identity_sha256()) ||
      !detail::lowercase_sha256(values.action_identity_sha256()) ||
      optional_policy_invalid ||
      values.prng_semantics_id() !=
          ::kamerton::configuration::optimizer_reset_prng_semantics_id()) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "optimizer reset authority changed");
  }
}

[[nodiscard]] NeuronResetGenerationLedger
authenticate_ledger(const configuration::ModelConfiguration &model,
                    const OptimizerStateAndLedger &current,
                    const OptimizerResetRequest &request) {
  const PayloadIdentity identity(
      static_cast<std::uint64_t>(request.generation_ledger_payload().size()),
      request.authorities().generation_ledger_sha256());
  NeuronResetGenerationLedger ledger = detail::decode_ledger(
      model, request.generation_ledger_payload(), identity);
  if (ledger != current.neuron_reset_generation_ledger() ||
      !wire::sha256_equal(
          ledger.initialization_event_identity_sha256(),
          request.authorities().initialization_event_identity_sha256())) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "optimizer reset ledger authority changed");
  }
  return ledger;
}

[[nodiscard]] LedgerAdvance
advance_ledger(const configuration::ModelConfiguration &model,
               const NeuronResetGenerationLedger &prior,
               std::span<const OptimizerResetCoordinate> coordinates) {
  auto advanced = ::kamerton::optimizer::representation::
      advance_neuron_reset_ledger_or_throw<
          OptimizerError, OptimizerErrorCode::invalid_reset_request,
          OptimizerErrorCode::extent_unrepresentable>(
          model, detail::ledger_representation(prior), coordinates);
  return {
      .ledger = detail::ledger_from_representation(advanced.ledger),
      .selections = std::move(advanced.selections),
  };
}

[[nodiscard]] OptimizerResetMaterialRequest
make_material_request(const OptimizerResetRequest &request,
                      std::vector<OptimizerResetSelection> selections) {
  const auto &values = request.authorities();
  return {
      .configuration_identity = values.configuration_identity(),
      .configuration_sha256 = values.configuration_sha256(),
      .current_parameter_generation_id =
          values.current_parameter_generation_id(),
      .parameter_seed_identity = values.parameter_seed_identity(),
      .initialization_lineage_identity_sha256 =
          values.initialization_event_identity_sha256(),
      .selections = std::move(selections),
      .prng_semantics_id = values.prng_semantics_id(),
  };
}

// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One reset transaction authenticates callback results before ordered state and generation adoption; owner=CPP HIP
[[nodiscard]] OptimizerResetCandidate execute_reset(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const engine::ParameterRegistry &parameters,
    const OptimizerStateAndLedger &current,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &provider,
    device_port::OptimizerDevicePort *port) {
  const auto &optimizer = require_optimizer(configuration);
  const auto &model = configuration.model_configuration();
  detail::validate_compatibility(configuration, current.optimizer_state());
  authenticate_authorities(configuration, parameters, initialization, request);
  detail::validate_registry(model, parameters);
  static_cast<void>(detail::validate_state(model, optimizer, parameters,
                                           current.optimizer_state()));
  const std::string current_generation =
      parameters.generation_identity().value();
  const NeuronResetGenerationLedger prior =
      authenticate_ledger(model, current, request);
  LedgerAdvance advance =
      advance_ledger(model, prior, request.selected_coordinates());
  const OptimizerResetMaterialRequest material_authority =
      make_material_request(request, std::move(advance.selections));
  detail::validate_reset_material_request(model, material_authority);
  // Rule: performance-unnecessary-copy-initialization
  // Reason: Isolate the provider callback from authority.
  // Owner: CPP HIP
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  OptimizerResetMaterialRequest const provider_request = material_authority;
  const OptimizerResetMaterialResult material_result =
      provider.materialize(provider_request);
  const std::vector<detail::AuthenticatedResetSlice> slices =
      detail::authenticate_reset_material(model, material_authority,
                                          material_result);
  detail::validate_registry(model, parameters);
  if (parameters.generation_identity().value() != current_generation) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         "parameter source changed during optimizer reset");
  }
  detail::CompletedResetTransition transition =
      port == nullptr
          ? detail::apply_reset_transition(configuration, parameters,
                                           current.optimizer_state(), slices)
          : detail::apply_reset_transition_on_device(configuration, parameters,
                                                     current.optimizer_state(),
                                                     slices, *port);
  std::vector<std::byte> ledger_payload =
      detail::encode_ledger(model, advance.ledger);
  std::string ledger_sha256 = wire::sha256_hex(ledger_payload);
  std::vector<std::string> up_names;
  std::vector<std::string> gate_names;
  std::vector<std::string> down_names;
  up_names.reserve(slices.size());
  gate_names.reserve(slices.size());
  down_names.reserve(slices.size());
  for (const auto &slice : slices) {
    const std::string prefix = detail::block_prefix(
        static_cast<std::uint32_t>(slice.selection.coordinate.block_number));
    up_names.push_back(prefix + "up_projection.weight");
    gate_names.push_back(prefix + "gate_projection.weight");
    down_names.push_back(prefix + "down_projection.weight");
  }
  detail::BuiltResetEvent built = detail::build_reset_event(
      detail::ResetEventAuthorities{
          .action_identity_sha256 =
              request.authorities().action_identity_sha256(),
          .initialization_event_identity_sha256 =
              request.authorities().initialization_event_identity_sha256(),
          .policy_identity_sha256 =
              request.authorities().policy_identity_sha256(),
          .parameter_seed = request.authorities().parameter_seed_identity(),
          .optimizer_variant = optimizer.optimizer_variant(),
          .pre_parameter_generation =
              engine::ParameterGenerationIdentity(current_generation),
          .post_parameter_generation = engine::ParameterGenerationIdentity(
              transition.parameter_registry.generation_identity().value()),
          .pre_generation_ledger_sha256 =
              request.authorities().generation_ledger_sha256(),
          .post_generation_ledger_sha256 = ledger_sha256,
      },
      slices, up_names, gate_names, down_names);
  const std::string next_fingerprint =
      transition.parameter_registry.fingerprint_sha256();
  transition.parameter_registry =
      engine::detail::ParameterRegistryBuilder::adopt_generation(
          std::move(transition.parameter_registry),
          built.event.post_parameter_generation(), next_fingerprint);
  transition.optimizer_state = detail::OptimizerStateAccess::adopt_generation(
      std::move(transition.optimizer_state),
      built.event.post_parameter_generation());
  OptimizerStateAndLedger next(std::move(transition.optimizer_state),
                               std::move(advance.ledger));
  return detail::OptimizerResetAccess::candidate(
      std::move(transition.parameter_registry), std::move(next),
      std::move(ledger_payload), std::move(ledger_sha256),
      std::move(built.event), std::move(built.payload),
      std::move(built.sha256));
}

} // namespace

OptimizerResetCandidate reset_state(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerStateAndLedger &current,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider) {
  return detail::run_allocation_guarded("optimizer reset", [&] {
    return execute_reset(configuration, initialization, parameter_registry,
                         current, request, material_provider, nullptr);
  });
}

OptimizerResetCandidate reset_state_on_device(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const engine::ParameterRegistry &parameters,
    const OptimizerStateAndLedger &current,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider,
    device_port::OptimizerDevicePort &port) {
  return detail::run_allocation_guarded("optimizer reset", [&] {
    return execute_reset(configuration, initialization, parameters, current,
                         request, material_provider, &port);
  });
}

} // namespace kamerton::hip::optimizer

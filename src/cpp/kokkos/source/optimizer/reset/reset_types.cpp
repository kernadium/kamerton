#include "kamerton/kokkos/optimizer/reset.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::optimizer {
namespace {

namespace artifact = ::kamerton::optimizer::representation;
namespace wire = ::kamerton::tensorpack::serialization;

// Rule: bugprone-easily-swappable-parameters
// Reason: Digest validation separates the digest value from its diagnostic
// field label.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void require_sha256(std::string_view value, std::string_view role) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  if (!wire::is_lowercase_sha256(value)) {
    throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                         std::string(role) + " must be lowercase SHA-256");
  }
}

} // namespace

NeuronResetLedgerState::NeuronResetLedgerState(reset_contract::Ledger ledger)
    : ledger_(std::move(ledger)), payload_(artifact::encode_ledger(ledger_)),
      sha256_(wire::sha256_hex(payload_)) {
  require_sha256(ledger_.initialization_event_identity_sha256,
                 "initialization event identity");
  try {
    if (artifact::decode_ledger(payload_, payload_.size(), sha256_) !=
        ledger_) {
      throw OptimizerError(OptimizerErrorCode::invalid_reset_request,
                           "reset ledger failed canonical round trip");
    }
  } catch (const artifact::ArtifactError &error) {
    throw OptimizerError(
        error.code() == artifact::ArtifactErrorCode::extent_unrepresentable
            ? OptimizerErrorCode::extent_unrepresentable
            : OptimizerErrorCode::invalid_reset_request,
        error.what());
  }
}

NeuronResetLedgerState
NeuronResetLedgerState::root(std::string initialization_event_identity_sha256) {
  return NeuronResetLedgerState({
      .initialization_event_identity_sha256 =
          std::move(initialization_event_identity_sha256),
      .entries = {},
  });
}

OptimizerResetRequest::OptimizerResetRequest(
    std::vector<OptimizerResetCoordinate> selected_coordinates,
    std::string action_identity_sha256,
    std::optional<std::string> policy_identity_sha256)
    : selected_coordinates_(std::move(selected_coordinates)),
      action_identity_sha256_(std::move(action_identity_sha256)),
      policy_identity_sha256_(std::move(policy_identity_sha256)) {
  require_sha256(action_identity_sha256_, "reset action identity");
  if (policy_identity_sha256_.has_value()) {
    require_sha256(*policy_identity_sha256_, "reset policy identity");
  }
}

OptimizerResetCandidate::OptimizerResetCandidate(
    engine::ParameterGenerationIdentity source_parameter_generation,
    std::uint64_t source_update_count,
    contracts::training::OptimizerStateIdentity source_optimizer_state_identity,
    std::string source_ledger_sha256,
    configuration::ModelConfiguration source_model_configuration,
    engine::ParameterRegistry parameter_registry,
    OptimizerState optimizer_state, NeuronResetLedgerState ledger_state,
    reset_contract::Event event, std::vector<std::byte> event_payload,
    std::string event_sha256)
    : source_parameter_generation_(std::move(source_parameter_generation)),
      source_update_count_(source_update_count),
      source_optimizer_state_identity_(
          std::move(source_optimizer_state_identity)),
      source_ledger_sha256_(std::move(source_ledger_sha256)),
      source_model_configuration_(source_model_configuration),
      parameter_registry_(std::move(parameter_registry)),
      optimizer_state_(std::move(optimizer_state)),
      ledger_state_(std::move(ledger_state)), event_(std::move(event)),
      event_payload_(std::move(event_payload)),
      event_sha256_(std::move(event_sha256)) {}

std::tuple<engine::ParameterRegistry, OptimizerState, NeuronResetLedgerState>
OptimizerResetCandidate::release() && noexcept {
  return {std::move(parameter_registry_), std::move(optimizer_state_),
          std::move(ledger_state_)};
}

NeuronResetLedgerState
detail::OptimizerResetCandidateBuilder::ledger(reset_contract::Ledger ledger) {
  return NeuronResetLedgerState(std::move(ledger));
}

OptimizerResetCandidate detail::OptimizerResetCandidateBuilder::candidate(
    engine::ParameterGenerationIdentity source_parameter_generation,
    std::uint64_t source_update_count,
    contracts::training::OptimizerStateIdentity source_optimizer_state_identity,
    std::string source_ledger_sha256,
    configuration::ModelConfiguration source_model_configuration,
    engine::ParameterRegistry parameter_registry,
    OptimizerState optimizer_state, NeuronResetLedgerState ledger_state,
    reset_contract::Event event, std::vector<std::byte> event_payload,
    std::string event_sha256) {
  return OptimizerResetCandidate(
      std::move(source_parameter_generation), source_update_count,
      std::move(source_optimizer_state_identity),
      std::move(source_ledger_sha256), source_model_configuration,
      std::move(parameter_registry), std::move(optimizer_state),
      std::move(ledger_state), std::move(event), std::move(event_payload),
      std::move(event_sha256));
}

} // namespace kamerton::kokkos::optimizer

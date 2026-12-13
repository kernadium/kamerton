#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/contracts/optimizer_reset.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/parameter_registry.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"

namespace kamerton::kokkos::optimizer {
namespace detail {
class OptimizerResetCandidateBuilder;
}

namespace reset_contract = ::kamerton::contracts::optimizer_reset;

using OptimizerResetCoordinate = reset_contract::Coordinate;
using OptimizerResetSelection = reset_contract::Selection;
using OptimizerResetSliceMaterial = reset_contract::SliceMaterial;
using OptimizerResetMaterialRequest = reset_contract::MaterialRequest;
using OptimizerResetMaterialResult = reset_contract::MaterialResult;
using OptimizerResetMaterialProvider = reset_contract::MaterialProvider;

/** Immutable canonical reset-continuity ledger and its exact byte identity. */
class NeuronResetLedgerState final {
public:
  NeuronResetLedgerState(const NeuronResetLedgerState &) = default;
  NeuronResetLedgerState &operator=(const NeuronResetLedgerState &) = default;
  NeuronResetLedgerState(NeuronResetLedgerState &&) noexcept = default;
  NeuronResetLedgerState &
  operator=(NeuronResetLedgerState &&) noexcept = default;
  ~NeuronResetLedgerState() = default;

  [[nodiscard]] static NeuronResetLedgerState
  root(std::string initialization_event_identity_sha256);

  [[nodiscard]] const reset_contract::Ledger &ledger() const & noexcept {
    return ledger_;
  }
  [[nodiscard]] const reset_contract::Ledger &ledger() const && = delete;
  [[nodiscard]] std::span<const std::byte> payload() const & noexcept {
    return payload_;
  }
  [[nodiscard]] std::span<const std::byte> payload() const && = delete;
  [[nodiscard]] const std::string &sha256() const & noexcept { return sha256_; }
  [[nodiscard]] const std::string &sha256() const && = delete;

private:
  friend class detail::OptimizerResetCandidateBuilder;
  explicit NeuronResetLedgerState(reset_contract::Ledger ledger);

  reset_contract::Ledger ledger_;
  std::vector<std::byte> payload_;
  std::string sha256_;
};

/** Caller-owned action and canonical block-intermediate reset selection. */
class OptimizerResetRequest final {
public:
  OptimizerResetRequest(
      std::vector<OptimizerResetCoordinate> selected_coordinates,
      std::string action_identity_sha256,
      std::optional<std::string> policy_identity_sha256 = std::nullopt);

  [[nodiscard]] std::span<const OptimizerResetCoordinate>
  selected_coordinates() const & noexcept {
    return selected_coordinates_;
  }
  [[nodiscard]] std::span<const OptimizerResetCoordinate>
  selected_coordinates() const && = delete;
  [[nodiscard]] const std::string &action_identity_sha256() const & noexcept {
    return action_identity_sha256_;
  }
  [[nodiscard]] const std::string &action_identity_sha256() const && = delete;
  [[nodiscard]] const std::optional<std::string> &
  policy_identity_sha256() const & noexcept {
    return policy_identity_sha256_;
  }
  [[nodiscard]] const std::optional<std::string> &
  policy_identity_sha256() const && = delete;

private:
  std::vector<OptimizerResetCoordinate> selected_coordinates_;
  std::string action_identity_sha256_;
  std::optional<std::string> policy_identity_sha256_;
};

/** Complete private resident reset candidate for runner-owned adoption. */
class OptimizerResetCandidate final {
public:
  OptimizerResetCandidate(const OptimizerResetCandidate &) = delete;
  OptimizerResetCandidate &operator=(const OptimizerResetCandidate &) = delete;
  OptimizerResetCandidate(OptimizerResetCandidate &&) noexcept = default;
  OptimizerResetCandidate &
  operator=(OptimizerResetCandidate &&) noexcept = default;
  ~OptimizerResetCandidate() = default;

  [[nodiscard]] const engine::ParameterRegistry &
  parameter_registry() const & noexcept {
    return parameter_registry_;
  }
  [[nodiscard]] const OptimizerState &optimizer_state() const & noexcept {
    return optimizer_state_;
  }
  [[nodiscard]] const NeuronResetLedgerState &ledger_state() const & noexcept {
    return ledger_state_;
  }
  [[nodiscard]] const reset_contract::Event &event() const & noexcept {
    return event_;
  }
  [[nodiscard]] std::span<const std::byte> event_payload() const & noexcept {
    return event_payload_;
  }
  [[nodiscard]] const std::string &event_sha256() const & noexcept {
    return event_sha256_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  source_parameter_generation_identity() const & noexcept {
    return source_parameter_generation_;
  }
  [[nodiscard]] std::uint64_t source_update_count() const noexcept {
    return source_update_count_;
  }
  [[nodiscard]] const contracts::training::OptimizerStateIdentity &
  source_optimizer_state_identity() const & noexcept {
    return source_optimizer_state_identity_;
  }
  [[nodiscard]] const std::string &source_ledger_sha256() const & noexcept {
    return source_ledger_sha256_;
  }
  [[nodiscard]] const configuration::ModelConfiguration &
  source_model_configuration() const & noexcept {
    return source_model_configuration_;
  }

  [[nodiscard]]
  std::tuple<engine::ParameterRegistry, OptimizerState, NeuronResetLedgerState>
  release() && noexcept;

private:
  friend class detail::OptimizerResetCandidateBuilder;
  OptimizerResetCandidate(
      engine::ParameterGenerationIdentity source_parameter_generation,
      std::uint64_t source_update_count,
      contracts::training::OptimizerStateIdentity
          source_optimizer_state_identity,
      std::string source_ledger_sha256,
      configuration::ModelConfiguration source_model_configuration,
      engine::ParameterRegistry parameter_registry,
      OptimizerState optimizer_state, NeuronResetLedgerState ledger_state,
      reset_contract::Event event, std::vector<std::byte> event_payload,
      std::string event_sha256);

  engine::ParameterGenerationIdentity source_parameter_generation_;
  std::uint64_t source_update_count_;
  contracts::training::OptimizerStateIdentity source_optimizer_state_identity_;
  std::string source_ledger_sha256_;
  configuration::ModelConfiguration source_model_configuration_;
  engine::ParameterRegistry parameter_registry_;
  OptimizerState optimizer_state_;
  NeuronResetLedgerState ledger_state_;
  reset_contract::Event event_;
  std::vector<std::byte> event_payload_;
  std::string event_sha256_;
};

/** Authenticates reset authority and builds one complete private candidate. */
[[nodiscard]] OptimizerResetCandidate reset_state(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state,
    const NeuronResetLedgerState &ledger_state,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider);

} // namespace kamerton::kokkos::optimizer

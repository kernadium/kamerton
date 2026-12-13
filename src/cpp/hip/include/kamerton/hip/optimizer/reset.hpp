#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/contracts/optimizer_reset.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

namespace kamerton::hip::optimizer {
namespace detail {
class OptimizerResetAccess;
}

namespace reset_contract = ::kamerton::contracts::optimizer_reset;

inline constexpr std::string_view reset_configuration_identity =
    reset_contract::configuration_identity;
inline constexpr std::string_view reset_material_provider_identity =
    reset_contract::material_provider_identity;
inline constexpr std::string_view reset_material_route_identity =
    reset_contract::material_route_identity;

using OptimizerResetCoordinate = reset_contract::Coordinate;
using OptimizerResetSelection = reset_contract::Selection;
using OptimizerResetTensorAxis = reset_contract::TensorAxis;
using OptimizerResetTensorMaterial = reset_contract::TensorMaterial;
using OptimizerResetSliceMaterial = reset_contract::SliceMaterial;
using OptimizerResetMaterialRequest = reset_contract::MaterialRequest;
using OptimizerResetMaterialResult = reset_contract::MaterialResult;
using OptimizerResetMaterialProvider = reset_contract::MaterialProvider;

/** Frozen external authorities captured by one reset request. */
class OptimizerResetAuthorityValues final {
public:
  OptimizerResetAuthorityValues(
      std::string configuration_identity, std::string configuration_sha256,
      std::string current_parameter_generation_id,
      std::string parameter_seed_identity, std::string generation_ledger_sha256,
      std::string initialization_event_identity_sha256,
      std::string action_identity_sha256,
      std::optional<std::string> policy_identity_sha256,
      std::string prng_semantics_id);

  [[nodiscard]] const std::string &configuration_identity() const noexcept;
  [[nodiscard]] const std::string &configuration_sha256() const noexcept;
  [[nodiscard]] const std::string &
  current_parameter_generation_id() const noexcept;
  [[nodiscard]] const std::string &parameter_seed_identity() const noexcept;
  [[nodiscard]] const std::string &generation_ledger_sha256() const noexcept;
  [[nodiscard]] const std::string &
  initialization_event_identity_sha256() const noexcept;
  [[nodiscard]] const std::string &action_identity_sha256() const noexcept;
  [[nodiscard]] const std::optional<std::string> &
  policy_identity_sha256() const noexcept;
  [[nodiscard]] const std::string &prng_semantics_id() const noexcept;

private:
  std::string configuration_identity_;
  std::string configuration_sha256_;
  std::string current_parameter_generation_id_;
  std::string parameter_seed_identity_;
  std::string generation_ledger_sha256_;
  std::string initialization_event_identity_sha256_;
  std::string action_identity_sha256_;
  std::optional<std::string> policy_identity_sha256_;
  std::string prng_semantics_id_;
};

/** Owned complete reset request; caller selects coordinates, not generations.
 */
class OptimizerResetRequest final {
public:
  OptimizerResetRequest(
      std::vector<OptimizerResetCoordinate> selected_coordinates,
      std::vector<std::byte> generation_ledger_payload,
      OptimizerResetAuthorityValues authorities);

  [[nodiscard]] std::span<const OptimizerResetCoordinate>
  selected_coordinates() const noexcept {
    return selected_coordinates_;
  }
  [[nodiscard]] std::span<const std::byte>
  generation_ledger_payload() const noexcept {
    return generation_ledger_payload_;
  }
  [[nodiscard]] const OptimizerResetAuthorityValues &
  authorities() const noexcept {
    return authorities_;
  }

private:
  std::vector<OptimizerResetCoordinate> selected_coordinates_;
  std::vector<std::byte> generation_ledger_payload_;
  OptimizerResetAuthorityValues authorities_;
};

class OptimizerResetEventSlice final {
public:
  [[nodiscard]] const OptimizerResetSelection &selection() const noexcept;
  [[nodiscard]] const std::string &up_projection_row_sha256() const noexcept;
  [[nodiscard]] const std::string &gate_projection_row_sha256() const noexcept;
  [[nodiscard]] const std::string &
  down_projection_column_sha256() const noexcept;

private:
  friend class detail::OptimizerResetAccess;
  OptimizerResetEventSlice(OptimizerResetSelection selection,
                           std::string up_projection_row_sha256,
                           std::string gate_projection_row_sha256,
                           std::string down_projection_column_sha256);

  OptimizerResetSelection selection_;
  std::string up_projection_row_sha256_;
  std::string gate_projection_row_sha256_;
  std::string down_projection_column_sha256_;
};

class OptimizerResetEvent final {
public:
  [[nodiscard]] const std::string &action_identity_sha256() const noexcept;
  [[nodiscard]] const std::string &
  initialization_event_identity_sha256() const noexcept;
  [[nodiscard]] const std::optional<std::string> &
  policy_identity_sha256() const noexcept;
  [[nodiscard]] const std::string &parameter_seed() const noexcept;
  [[nodiscard]] configuration::OptimizerVariant
  optimizer_variant() const noexcept;
  [[nodiscard]] std::span<const OptimizerResetEventSlice>
  selected_slices() const noexcept;
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  pre_parameter_generation() const noexcept;
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  post_parameter_generation() const noexcept;
  [[nodiscard]] const std::string &
  pre_generation_ledger_sha256() const noexcept;
  [[nodiscard]] const std::string &
  post_generation_ledger_sha256() const noexcept;

private:
  friend class detail::OptimizerResetAccess;
  OptimizerResetEvent(
      std::string action_identity_sha256,
      std::string initialization_event_identity_sha256,
      std::optional<std::string> policy_identity_sha256,
      std::string parameter_seed,
      configuration::OptimizerVariant optimizer_variant,
      std::vector<OptimizerResetEventSlice> selected_slices,
      engine::ParameterGenerationIdentity pre_parameter_generation,
      engine::ParameterGenerationIdentity post_parameter_generation,
      std::string pre_generation_ledger_sha256,
      std::string post_generation_ledger_sha256);

  std::string action_identity_sha256_;
  std::string initialization_event_identity_sha256_;
  std::optional<std::string> policy_identity_sha256_;
  std::string parameter_seed_;
  configuration::OptimizerVariant optimizer_variant_;
  std::vector<OptimizerResetEventSlice> selected_slices_;
  engine::ParameterGenerationIdentity pre_parameter_generation_;
  engine::ParameterGenerationIdentity post_parameter_generation_;
  std::string pre_generation_ledger_sha256_;
  std::string post_generation_ledger_sha256_;
};

/** Authenticates an existing event without executing its reset. The caller
 * must join its historical lineage, selected coordinates/cohorts and
 * post-ledger identity to the admitted current state before using it as
 * last-reset evidence. */
[[nodiscard]] OptimizerResetEvent
load_reset_event(std::span<const std::byte> bytes,
                 const PayloadIdentity &identity);

/** Historical state admission additionally joins selected generations and
 * cohort addresses to the current ledger and admitted parameter plan. */
[[nodiscard]] OptimizerResetEvent
load_reset_event(std::span<const std::byte> bytes,
                 const PayloadIdentity &identity,
                 const configuration::ModelConfiguration &model,
                 const engine::ParameterRegistry &parameters,
                 const NeuronResetGenerationLedger &ledger);

/** Complete immutable reset candidate for runner-owned adoption. */
class OptimizerResetCandidate final {
public:
  OptimizerResetCandidate(const OptimizerResetCandidate &) = delete;
  OptimizerResetCandidate &operator=(const OptimizerResetCandidate &) = delete;
  OptimizerResetCandidate(OptimizerResetCandidate &&) noexcept = default;
  OptimizerResetCandidate &
  operator=(OptimizerResetCandidate &&) noexcept = default;
  ~OptimizerResetCandidate() = default;

  [[nodiscard]] const engine::ParameterRegistry &
  parameter_registry() const noexcept;
  [[nodiscard]] const OptimizerStateAndLedger &
  state_and_ledger() const noexcept;
  [[nodiscard]] const OptimizerState &optimizer_state() const noexcept;
  [[nodiscard]] std::span<const std::byte>
  generation_ledger_payload() const noexcept;
  [[nodiscard]] const std::string &generation_ledger_sha256() const noexcept;
  [[nodiscard]] const OptimizerResetEvent &event() const noexcept;
  [[nodiscard]] std::span<const std::byte> event_payload() const noexcept;
  [[nodiscard]] const std::string &event_sha256() const noexcept;

private:
  friend class detail::OptimizerResetAccess;
  OptimizerResetCandidate(engine::ParameterRegistry parameter_registry,
                          OptimizerStateAndLedger state_and_ledger,
                          std::vector<std::byte> generation_ledger_payload,
                          std::string generation_ledger_sha256,
                          OptimizerResetEvent event,
                          std::vector<std::byte> event_payload,
                          std::string event_sha256);

  engine::ParameterRegistry parameter_registry_;
  OptimizerStateAndLedger state_and_ledger_;
  std::vector<std::byte> generation_ledger_payload_;
  std::string generation_ledger_sha256_;
  OptimizerResetEvent event_;
  std::vector<std::byte> event_payload_;
  std::string event_sha256_;
};

[[nodiscard]] OptimizerResetCandidate reset_state(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerStateAndLedger &current,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider);

} // namespace kamerton::hip::optimizer

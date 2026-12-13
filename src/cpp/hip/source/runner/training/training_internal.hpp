#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../runner_internal.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/hip/engine/engine_error.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/optimizer/state.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

/** Shared authenticated training-state admission of the state-consuming
 * ordinary verbs (train-step, train and reset-neurons): the PROTOCOL-001
 * state_lineage_inputs join over the initial training state, the
 * request-local freeze selection, update evidence and the final-state
 * payloads. */
namespace kamerton::hip::runner::detail {

/** The authenticated payload of one declared input role. */
[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload &
training_input(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
               std::string_view name);

/** Every request input has exactly one authenticated payload of the same
 * identity (the process layer read them in request order). */
void require_training_payloads(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** One JSON control artifact decoded from its exact canonical bytes. */
[[nodiscard]] JsonValue canonical_training_record(
    const ::kamerton::artifacts::ArtifactPayload &payload);

/** PROTOCOL-001 freeze_selection_leaf: exact canonical JSON with the closed
 * frozen_cohort_ordinals member of canonical, ascending, unique decimal
 * strings, each below the configured update-cohort count. */
[[nodiscard]] optimizer::OptimizerFreezeSelection
admit_freeze_selection(const ::kamerton::artifacts::ArtifactPayload &payload,
                       std::size_t cohort_count);

/** The authenticated initial training state and the ordinary initialization
 * record that names it. */
struct InitialTrainingLineage final {
  optimizer::OptimizerStateAndLedger state;
  configuration::AuthenticatedInitializationRecord initialization;
};

/** Exact native state codec, shared by initial-only and producer-authorized
 * admission. Its parameter registry must already carry the appropriate
 * independently authenticated generation authority. */
[[nodiscard]] optimizer::OptimizerStateAndLedger load_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** PROTOCOL-001 snapshot_consumers and state_lineage_inputs: the
 * parameter registry has adopted the successful gradient producer's checked
 * generation. Join the native descriptor and historical reset lineage to
 * that authority; never replay reset work or re-fingerprint a generation. */
[[nodiscard]] optimizer::OptimizerStateAndLedger admit_snapshot_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** PROTOCOL-001 parameter_generation_authority.initialization and
 * state_lineage_inputs without a parameter_state_report: loads the exact three
 * persisted state members and admits only the authenticated initial state
 * (initial parameter and state content, initial generation, update_count zero
 * and an empty reset ledger named by this initialization record). A native
 * refusal of persisted state bytes is an I/O-or-format failure. */
[[nodiscard]] InitialTrainingLineage admit_initial_training_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** PROTOCOL-001 update_evidence content_identity projection. */
[[nodiscard]] JsonValue content_identity(
    const ::kamerton::contracts::protocol::ArtifactReference &reference);

/** Validates the same five-field content projection without opening a path. */
[[nodiscard]] ::kamerton::contracts::protocol::ArtifactReference
parse_content_identity(const JsonValue &value);

/** Selects one role from an already uniqueness-validated report collection. */
[[nodiscard]] ::kamerton::contracts::protocol::ArtifactReference
report_artifact(const JsonValue &collection, std::string_view role);

/** Canonical UINT64 report diagnostic count, never optimizer age authority. */
[[nodiscard]] std::uint64_t report_update_count(const JsonValue &value);

/** Optional existing producer authority for ordinary graph parameters. */
void admit_parameter_state_report(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner);

/** Initial state without a report, or all four producer-bound current state
 * members with their descriptor generation and historical reset lineage. */
[[nodiscard]] optimizer::OptimizerStateAndLedger admit_producer_training_state(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine &owner,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** Canonical successful producer envelope; the caller additionally binds its
 * permitted phase/state provenance to the authenticated current inputs. */
[[nodiscard]] JsonValue read_successful_producer_report(
    const ::kamerton::artifacts::ArtifactPayload &payload,
    std::span<const std::string_view> allowed_verbs);

/** Closed inline provenance for a registered cpp_hip gradient producer. This
 * checks claims, not an attestation that source and executed binary agree. */
void validate_gradient_producer(const JsonValue &value);

/** Shared closed snapshot-format validation and report phase binding. */
void validate_phase_snapshot(const JsonValue &value, const JsonObject &report);

struct AdmittedGradientSnapshot final {
  engine::GradientRegistry gradients;
  optimizer::OptimizerStepContentIdentities content;
};

/** Same host/device primitive selection used by ordinary apply-optimizer.
 * The engine-owned caller supplies already joined typed state/gradients. */
[[nodiscard]] optimizer::OptimizerStepCandidate apply_optimizer_snapshot(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const AdmittedGradientSnapshot &snapshot,
    const optimizer::OptimizerState &state,
    const optimizer::OptimizerFreezeSelection &freeze);

struct AdmittedActivationCache final {
  ::kamerton::contracts::protocol::ArtifactReference input;
  tensorpack::TensorPack tensors;
};

struct AuthenticatedCacheArtifact final {
  JsonValue snapshot;
  ::kamerton::contracts::protocol::ArtifactReference parameters;
  ::kamerton::contracts::protocol::ArtifactReference input;
  tensorpack::TensorPack tensors;
};

/** Shared cache/report joins; preserves the original producer on republishing.
 */
[[nodiscard]] AuthenticatedCacheArtifact authenticate_cache_artifact(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** Current-build, same-route forward authority and its original input, joined
 * to explicit authenticated parameters before private native restoration. */
[[nodiscard]] AdmittedActivationCache admit_activation_cache(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner);

/** Adopts only a fully joined producer generation into the request-private
 * owner, then restores the complete authenticated finite gradient payload. */
[[nodiscard]] AdmittedGradientSnapshot admit_gradient_snapshot(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    engine::InitializedEngine &owner);

/** PROTOCOL-001 update_evidence: incoming and outgoing complete state plus the
 * exact request-local freeze authority. */
[[nodiscard]] JsonValue
update_evidence(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::span<const ::kamerton::artifacts::ArtifactPayload> outputs,
                const optimizer::OptimizerState &before,
                const optimizer::OptimizerState &after);

/** The four serialized final-state members of one candidate. */
struct NextTrainingState final {
  std::vector<std::byte> parameters;
  std::vector<std::byte> descriptor;
  std::vector<std::byte> state_tensorpack;
  std::vector<std::byte> ledger;
};

[[nodiscard]] NextTrainingState
serialize_next_state(const configuration::AdmittedConfiguration &configuration,
                     const engine::ParameterRegistry &parameters,
                     const optimizer::OptimizerStateAndLedger &state);

/** Moves out the serialized member of one final-state output role. */
[[nodiscard]] std::vector<std::byte>
take_next_state_member(NextTrainingState &state, std::string_view role);

struct SnapshotExecutionMessages final {
  std::string_view identity_mismatch;
  std::string_view execution_mismatch;
};

inline constexpr std::string_view state_contract_id =
    ::kamerton::runner::optimizer_state_contract_id;

using ::kamerton::configuration::json_fields::append;
using ::kamerton::configuration::json_fields::text;
using ::kamerton::runner::next_state_output_contract;
using ::kamerton::runner::shared_training_input_contract;

struct RoleContractRequirement final {
  std::string_view contract_id;
  std::string_view message;
};

template <typename Identity>
void require_typed_role(const Identity &identity,
                        const RoleContractRequirement &requirement) {
  require_role_contract(
      identity, {
                    .contract_id = requirement.contract_id,
                    .media_type = requirement.contract_id == tensor_contract_id
                                      ? tensor_media_type
                                      : protocol_json_media_type,
                    .message = requirement.message,
                });
}

struct TypedRoleInventoryCheck final {
  std::string_view unexpected_role;
  std::string_view role_error;
  bool has_producer = true;
  const char *reset_history_error = nullptr;
};

template <typename Declarations, typename ResolveContract>
void validate_typed_role_inventory(const Declarations &declarations,
                                   const ResolveContract &resolve_contract,
                                   const TypedRoleInventoryCheck &check) {
  for (const auto &declaration : declarations) {
    const auto contract = resolve_contract(declaration.name());
    if (!contract.has_value()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        check.unexpected_role);
    }
    require_typed_role(declaration,
                       {.contract_id = *contract, .message = check.role_error});
    if (check.reset_history_error != nullptr &&
        declaration.name() == "last_reset_event" && !check.has_producer) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        check.reset_history_error);
    }
  }
}

template <typename ResolveInput, typename ResolveOutput>
void validate_request_role_inventories(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const ResolveInput &resolve_input,
    const TypedRoleInventoryCheck &input_check,
    const ResolveOutput &resolve_output,
    std::string_view unexpected_output_role) {
  validate_typed_role_inventory(request.inputs(), resolve_input, input_check);
  validate_typed_role_inventory(request.expected_outputs(), resolve_output,
                                {
                                    .unexpected_role = unexpected_output_role,
                                    .role_error = input_check.role_error,
                                });
}

[[nodiscard]] engine::InitializedEngine load_training_parameters(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

struct AdmittedFreezeAndParameters final {
  optimizer::OptimizerFreezeSelection freeze;
  engine::InitializedEngine owner;
};

using RequestValidator =
    void (*)(const ::kamerton::contracts::protocol::RunnerRequest &,
             const configuration::AdmittedConfiguration &);

/** Validates the request shape, admits input payload bindings and the
 * PROTOCOL-001 freeze selection, and loads the parameter TensorPack in strict
 * PROTOCOL-001 precedence order. */
[[nodiscard]] AdmittedFreezeAndParameters admit_validated_freeze_and_parameters(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    RequestValidator validate);

[[nodiscard]] ApplyArtifacts publish_next_state(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    const optimizer::OptimizerStateAndLedger &source,
    const optimizer::OptimizerState &after);

/** Verifies producer report/snapshot execution tuples match each other and
 * match the consuming request. */
void require_snapshot_execution_matches(
    const JsonObject &report,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const JsonObject &snapshot, const SnapshotExecutionMessages &messages);

/** Maps native pre-numerical training-state/artifact refusals into
 * PROTOCOL-001 exit 4, optionally preserving nonfinite parameter throws. */
template <bool PreserveNonFiniteEngine = true, typename Operation>
[[nodiscard]] auto with_training_artifact_errors(Operation &&operation) {
  try {
    return std::forward<Operation>(operation)();
  } catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
    throw TrainingStateArtifactError(error.what());
  } catch (const RunnerError &error) {
    throw TrainingStateArtifactError(error.what());
  } catch (const tensorpack::TensorPackFormatError &error) {
    throw TrainingStateArtifactError(error.what());
  } catch (const engine::EngineError &error) {
    if constexpr (PreserveNonFiniteEngine) {
      if (error.code() == engine::EngineErrorCode::nonfinite_parameter) {
        throw;
      }
    }
    throw TrainingStateArtifactError(error.what());
  }
}

} // namespace kamerton::hip::runner::detail

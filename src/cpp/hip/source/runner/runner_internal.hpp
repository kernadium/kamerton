#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../optimizer/device/device_step.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/graph.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/runner/runner_error.hpp"

namespace kamerton::hip::runner {
class ExecutionResult;
} // namespace kamerton::hip::runner

namespace kamerton::artifacts {
class ArtifactPayload;
struct SelftestRosterInputs;
} // namespace kamerton::artifacts

namespace kamerton::hip::backend {
class HipDeviceExecutor;
} // namespace kamerton::hip::backend

namespace kamerton::hip::runner::detail {

using ::kamerton::contracts::protocol::detail::canonicalize_protocol_json;
using ::kamerton::contracts::protocol::detail::dtype_capability_answer_json;
using ::kamerton::contracts::protocol::detail::is_artifact_name;
using ::kamerton::contracts::protocol::detail::is_canonical_positive_u64;
using ::kamerton::contracts::protocol::detail::is_contract_id;
using ::kamerton::contracts::protocol::detail::is_declared_path;
using ::kamerton::contracts::protocol::detail::is_lower_sha256;
using ::kamerton::contracts::protocol::detail::is_media_type;
using ::kamerton::contracts::protocol::detail::is_null;
using ::kamerton::contracts::protocol::detail::JsonNumber;
using ::kamerton::contracts::protocol::detail::JsonObject;
using ::kamerton::contracts::protocol::detail::JsonValue;
using ::kamerton::contracts::protocol::detail::parse_artifact_reference;
using ::kamerton::contracts::protocol::detail::parse_output_declaration;
using ::kamerton::contracts::protocol::detail::parse_protocol_json;
using ::kamerton::contracts::protocol::detail::parse_requested_execution;
using ::kamerton::contracts::protocol::detail::require_array;
using ::kamerton::contracts::protocol::detail::require_boolean;
using ::kamerton::contracts::protocol::detail::require_dtype_capability_answer;
using ::kamerton::contracts::protocol::detail::require_exact_fields;
using ::kamerton::contracts::protocol::detail::require_object;
using ::kamerton::contracts::protocol::detail::require_string;
using ::kamerton::contracts::protocol::detail::required;

/** Extract the four declared common rows from an externally authenticated,
 * build-owned shared inventory. This is not the complete route roster and its
 * digest must never be published as selftest_fixture_roster_sha256. Generation
 * metadata and numerical route descriptors remain owned by the shared producer;
 * this consumer neither regenerates answers nor admits a route. */
[[nodiscard]] JsonValue::Array declared_common_selftest_rows(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory);

/** Expand authenticated shared declarations over ordinary dispatch's complete
 * route set. Returns canonical full-roster bytes, not a numerical verdict.
 * No shipping inventory is selected by this routine or by request inputs. */
[[nodiscard]] std::vector<std::byte> declared_selftest_roster(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory);

/** Authenticate the fixed build-owned inventory and retained expanded array.
 * These are declaration resources, never caller inputs or numerical results. */
[[nodiscard]] std::string authenticated_selftest_roster_sha256(
    const ::kamerton::artifacts::SelftestRosterInputs &inputs);
[[nodiscard]] std::string build_selftest_roster_sha256();

void authenticate_report(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const ExecutionResult &result);

/** Common canonical, closed EngineReport envelope reader. The caller must
 * authenticate the bytes and join its outcome, provenance and artifacts to
 * their numerical authority before adopting state. */
[[nodiscard]] JsonValue parse_engine_report(std::span<const std::byte> bytes);

/** Closed status, exit and error/refusal shape, shared by outgoing report
 * verification and persisted producer admission before identity eligibility. */
[[nodiscard]] std::uint8_t validate_report_outcome(const JsonObject &report);

/** Membership in the same frozen verb table used by ordinary dispatch. */
[[nodiscard]] bool is_protocol_verb(std::string_view value) noexcept;

/** Complete closed execution declarations admitted by ordinary dispatch.
 * Availability remains a later capability decision: a temporarily unavailable
 * declared route must not disappear from the build-owned selftest roster. */
[[nodiscard]] JsonValue::Array declared_execution_routes();
[[nodiscard]] JsonValue declared_training_state_residency();

/** Closed common provenance record; verb-specific authority is checked by
 * the outgoing report verifier or the state/snapshot consumer. */
[[nodiscard]] const JsonObject &report_provenance(const JsonObject &report);

/** The family runner error type classifies shared wire-schema failures;
 * HIP maps each runner error code to its process exit. */
using ::kamerton::runner::protocol_error_code;
[[nodiscard]] std::uint8_t
runner_error_exit_code(RunnerErrorCode code) noexcept;

[[nodiscard]] configuration::AdmittedConfiguration admit_configuration(
    const ::kamerton::contracts::protocol::RunnerRequest &request);
void validate_forward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] std::uint64_t forward_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference);
struct ForwardArtifacts final {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  std::optional<JsonValue> snapshot;
};

void validate_dump_activations_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ForwardArtifacts execute_dump_activations_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

[[nodiscard]] ForwardArtifacts execute_forward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

struct BackwardArtifacts final {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  JsonValue snapshot;
};

void validate_cached_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] BackwardArtifacts execute_cached_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** The file bound of one graph source artifact whose single tensor record is
 * input or target. */
[[nodiscard]] std::uint64_t
graph_source_limit(const configuration::AdmittedConfiguration &configuration,
                   std::string_view record_name);

/** One gfx1151 graph phase of train-step: the declared graph outputs of the
 * retained forward and its reverse, plus the resident parameter and gradient
 * views, in parameter-registry order, that the device optimizer consumes. */
struct DeviceGraphPhase final {
  BackwardArtifacts artifacts;
  optimizer::DeviceParameterGradientViews views;
};

/** Defined only in executables built with the HIP device route. */
[[nodiscard]] DeviceGraphPhase execute_device_graph_phase(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const engine::InitializedEngine &owner,
    backend::HipDeviceExecutor &executor);

/** Entries into the gfx1151 train-step device route in this process: one
 * ordinary gfx1151 train-step enters it exactly once, and a request refused
 * before dispatch never does. */
[[nodiscard]] std::uint64_t device_train_step_entries() noexcept;

/** A persisted training-state member that native optimizer admission refused
 * before numerical work: the protocol's I/O-or-format class (exit 4). */
class TrainingStateArtifactError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/** Well-formed phase/state identities that do not join (PROTOCOL-001 exit 2).
 */
class TrainingStateIdentityError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct TrainStepArtifacts final {
  BackwardArtifacts graph;
  JsonValue update_evidence;
  std::string source_configuration_sha256;
};

[[nodiscard]] bool train_step_has_unimplemented_features(
    const ::kamerton::contracts::protocol::RunnerRequest &request);
void validate_train_step_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] TrainStepArtifacts execute_train_step_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** Multi-step ordinary train: the four final-state outputs, the outer update
 * evidence and one inline record per step (PROTOCOL-001
 * train_step_provenance). */
struct TrainArtifacts final {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  JsonValue update_evidence;
  std::string source_configuration_sha256;
  JsonValue::Array train_steps;
};

struct ApplyArtifacts final {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  JsonValue update_evidence;
  std::string source_configuration_sha256;
};

void validate_apply_optimizer_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ApplyArtifacts execute_apply_optimizer_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

[[nodiscard]] std::uint64_t train_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference);
[[nodiscard]] TrainArtifacts execute_train_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** One ordinary reset: the four next-state artifacts and the produced
 * neuron reset event in declaration order, and the consumed source state's
 * producing configuration digest. */
struct ResetArtifacts final {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  std::string source_configuration_sha256;
};

void validate_reset_neurons_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] std::uint64_t reset_neurons_input_limit(
    const configuration::AdmittedConfiguration &configuration,
    const ::kamerton::contracts::protocol::ArtifactReference &reference);
[[nodiscard]] ResetArtifacts execute_reset_neurons_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** PROTOCOL-001 train_step_provenance of a successful train report: closed
 * contiguous records whose generation chain joins update_evidence. */
void validate_train_provenance(
    const JsonObject &provenance,
    const ::kamerton::contracts::protocol::RunnerRequest &request);

[[nodiscard]] bool backward_has_unimplemented_features(
    const ::kamerton::contracts::protocol::RunnerRequest &request);
void require_hipblaslt_backward_widths(
    const configuration::ModelConfiguration &model);
void validate_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] BackwardArtifacts execute_backward_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);
[[nodiscard]] JsonValue producer_identity();

[[nodiscard]] JsonValue activation_cache_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload, JsonValue producer);

/** The original graph phase, retained even when a snapshot consumer does not
 * consume input/target tensor bytes itself. */
struct GradientSnapshotOrigin final {
  ::kamerton::contracts::protocol::ArtifactReference input;
  std::optional<::kamerton::contracts::protocol::ArtifactReference> target;
  engine::ParameterGenerationIdentity generation;
  std::string producer_verb;
  JsonValue producer;
};

/** Republish immutable authority without pretending to possess its parameters.
 */
[[nodiscard]] JsonValue republished_cache_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::string_view parameter_fingerprint,
    const ::kamerton::artifacts::ArtifactPayload &payload,
    GradientSnapshotOrigin origin);

[[nodiscard]] JsonValue gradient_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload,
    GradientSnapshotOrigin origin);

[[nodiscard]] JsonValue gradient_snapshot_identity(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const engine::ParameterRegistry &parameters,
    const ::kamerton::artifacts::ArtifactPayload &payload, JsonValue producer);

/** PROTOCOL-001 five-field content_identity projection of one artifact. */
[[nodiscard]] JsonValue artifact_content_identity(
    const ::kamerton::contracts::protocol::ArtifactReference &reference);

inline constexpr std::string_view tensor_contract_id =
    "kamerton:tensorpack:1.0";
inline constexpr std::string_view tensor_media_type =
    "application/vnd.kamerton.tensorpack.v1";
inline constexpr std::string_view protocol_json_media_type = "application/json";

[[noreturn]] inline void usage(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_operation_shape, message);
}

struct ExpectedRoleContract final {
  std::string_view contract_id = tensor_contract_id;
  std::string_view media_type = tensor_media_type;
  std::string_view message;
};

template <typename Identity>
void require_role_contract(const Identity &identity,
                           const ExpectedRoleContract &expected) {
  if (identity.contract_id() != expected.contract_id ||
      identity.media_type() != expected.media_type) {
    usage(expected.message);
  }
}

struct AdmittedInputMessages final {
  std::string_view missing;
  std::string_view count_mismatch;
  std::string_view identity_mismatch;
};

[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload *find_input_payload(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::string_view name);

struct InputPayloadRequest final {
  std::string_view name;
  std::string_view missing_message;
};

[[nodiscard]] inline const ::kamerton::artifacts::ArtifactPayload &
require_input_payload(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const InputPayloadRequest &request) {
  const auto *found = find_input_payload(inputs, request.name);
  if (found == nullptr) {
    usage(request.missing_message);
  }
  return *found;
}

void require_admitted_inputs(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    const AdmittedInputMessages &messages);

/** Count optional parameter_state_report and last_reset_event inputs declared
 * on a training or reset request. */
[[nodiscard]] inline std::size_t optional_authority_input_count(
    const ::kamerton::contracts::protocol::RunnerRequest &request) noexcept {
  return static_cast<std::size_t>(
      std::ranges::count_if(request.inputs(), [](const auto &input) {
        return input.name() == "parameter_state_report" ||
               input.name() == "last_reset_event";
      }));
}

/** Whether a request declares an explicit parameter_state_report input. */
[[nodiscard]] inline bool has_parameter_producer_input(
    const ::kamerton::contracts::protocol::RunnerRequest &request) noexcept {
  return std::ranges::any_of(request.inputs(), [](const auto &input) {
    return input.name() == "parameter_state_report";
  });
}

/** Closed PROTOCOL-001 exit code taxonomy (0..5) mapped to report status. */
[[nodiscard]] std::optional<std::string_view>
protocol_exit_status(std::uint8_t exit_code) noexcept;

} // namespace kamerton::hip::runner::detail

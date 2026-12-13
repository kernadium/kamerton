#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace kamerton::runner {

/** The closed runner error registry of every C++ engine, in
 * the order of contracts::protocol::runner_error_identifiers. */
enum class RunnerErrorCode : std::uint8_t {
  invalid_json_format,
  invalid_request_schema,
  unsupported_protocol,
  noncanonical_request_id,
  unsupported_verb,
  invalid_execution,
  invalid_artifact,
  substitution_not_allowed,
  invalid_operation_shape,
  batch_admission_failed,
  output_set_mismatch,
  output_commit_failed,
};

class RunnerError final : public std::runtime_error {
public:
  RunnerError(RunnerErrorCode code, std::string_view message)
      : std::runtime_error(std::string(message)), code_(code) {}

  [[nodiscard]] RunnerErrorCode code() const noexcept { return code_; }

private:
  RunnerErrorCode code_;
};

/** The wire identity of `code`. */
[[nodiscard]] std::string_view identifier(RunnerErrorCode code);

/** The runner error code of a shared wire-schema failure. */
[[nodiscard]] RunnerErrorCode
protocol_error_code(contracts::protocol::ProtocolErrorCode code) noexcept;

/** An owned copy of artifact bytes for one published or staged payload. */
[[nodiscard]] std::vector<std::byte>
copy_bytes(std::span<const std::byte> bytes);

namespace initialization {

/** The init request's declared output that matches `expected`; a missing or
 * different declaration refuses the selected init branch. */
[[nodiscard]] const contracts::protocol::OutputDeclaration &
output(const contracts::protocol::RunnerRequest &request,
       contracts::protocol::RequiredOutput expected);

struct AdmittedInitializationRequest final {
  std::string parameters_path;
  std::optional<std::string> state_path;
};

struct InitializationOutputBytes final {
  std::span<const std::byte> parameters;
  std::vector<std::byte> initialization_record;
  std::span<const std::byte> state_tensorpack;
  std::span<const std::byte> neuron_reset_ledger;
  std::span<const std::byte> descriptor;
  bool has_optimizer_state = false;
};

/** Admit the init request's single canonical JSON seed input, null workload
 * constraint and branch-selected output declarations. */
[[nodiscard]] AdmittedInitializationRequest
admit_request(const contracts::protocol::RunnerRequest &request,
              std::span<const artifacts::ArtifactPayload> inputs,
              bool has_workload, bool has_optimizer);

/** Package initialized parameters, initialization record and optional
 * optimizer-state outputs in the request's declared output order. */
[[nodiscard]] std::vector<artifacts::ArtifactPayload>
package_outputs(const contracts::protocol::RunnerRequest &request,
                InitializationOutputBytes payloads);

/** Admit an init request, invoke the engine's seed parser and artifact
 * generator, and package the declared output payloads while keeping the
 * engine's local InitializationArtifacts alive across package_outputs. */
template <auto ParseSeed, typename Configuration, typename CreateArtifacts>
[[nodiscard]] std::vector<artifacts::ArtifactPayload>
execute_initialization(const contracts::protocol::RunnerRequest &request,
                       const Configuration &configuration,
                       std::span<const artifacts::ArtifactPayload> inputs,
                       CreateArtifacts &&create_artifacts) {
  auto selected = admit_request(
      request, inputs, configuration.workload_configuration().has_value(),
      configuration.optimizer_configuration().has_value());
  const auto &seed_input = inputs.front();
  const auto artifacts = std::forward<CreateArtifacts>(create_artifacts)(
      configuration,
      ParseSeed(seed_input.bytes(), seed_input.bytes().size(),
                seed_input.reference().sha256()),
      selected.parameters_path, std::move(selected.state_path));
  InitializationOutputBytes payloads;
  payloads.parameters = artifacts.parameters.bytes();
  payloads.initialization_record =
      artifacts.initialization_record.canonical_bytes();
  if (artifacts.optimizer_state.has_value()) {
    const auto &optimizer_state = *artifacts.optimizer_state;
    if constexpr (requires { optimizer_state.payloads(); }) {
      const auto &state = optimizer_state.payloads();
      payloads.state_tensorpack = state.state_tensorpack_bytes();
      payloads.neuron_reset_ledger =
          state.neuron_reset_generation_ledger_bytes();
      payloads.descriptor = state.descriptor_bytes();
    } else {
      payloads.state_tensorpack = optimizer_state.state_tensorpack_bytes;
      payloads.neuron_reset_ledger =
          optimizer_state.neuron_reset_generation_ledger_bytes;
      payloads.descriptor = optimizer_state.descriptor_bytes;
    }
    payloads.has_optimizer_state = true;
  }
  return package_outputs(request, std::move(payloads));
}

} // namespace initialization

struct UpdateEvidenceMessages final {
  std::string_view missing_artifact =
      "producer report omits a required phase artifact";
  std::string_view content_mismatch =
      "parameter producer content does not join its authenticated artifact";
  ReportCountMessages update_count{};
  ReportCountMessages train_count{
      .role = "count",
  };
};

/** Validate a producer report's `update_evidence` sides, freeze authority and
 * single-step or multi-step count transition, returning the outgoing parameter
 * generation SHA-256. */
[[nodiscard]] std::string validate_update_evidence_generation(
    const contracts::protocol::detail::JsonObject &report,
    const contracts::protocol::detail::JsonObject &provenance,
    UpdateEvidenceMessages messages = {});

inline constexpr std::string_view tensor_pack_contract_id =
    "kamerton:tensorpack:1.0";
inline constexpr std::string_view optimizer_state_contract_id =
    "kamerton:optimizer_state:1.0";

/** Expected PROTOCOL-001 contract identifier for a shared training-state or
 * control input role (`selection_role` names the verb's freeze or reset
 * selection input), or nothing for verb-specific roles. */
[[nodiscard]] inline std::optional<std::string_view>
shared_training_input_contract(std::string_view role,
                               std::string_view selection_role) noexcept {
  if (role == "parameters" || role == "optimizer_state_tensorpack") {
    return tensor_pack_contract_id;
  }
  if (role == "optimizer_state" || role == "neuron_reset_ledger") {
    return optimizer_state_contract_id;
  }
  if (role == "initialization_record") {
    return contracts::protocol::initialization_record_contract_id;
  }
  if (role == selection_role || role == "parameter_state_report" ||
      role == "last_reset_event") {
    return contracts::protocol::engine_protocol_contract_id;
  }
  return std::nullopt;
}

/** Expected PROTOCOL-001 contract identifier for one of the four final-state
 * output roles (`next_parameters`, `next_optimizer_state_tensorpack`,
 * `next_optimizer_state`, `next_neuron_reset_ledger`), or nothing otherwise. */
[[nodiscard]] inline std::optional<std::string_view>
next_state_output_contract(std::string_view role) noexcept {
  if (role == "next_parameters" || role == "next_optimizer_state_tensorpack") {
    return tensor_pack_contract_id;
  }
  if (role == "next_optimizer_state" || role == "next_neuron_reset_ledger") {
    return optimizer_state_contract_id;
  }
  return std::nullopt;
}

} // namespace kamerton::runner

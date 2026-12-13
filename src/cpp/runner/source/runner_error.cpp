#include "kamerton/runner/runner_error.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <iterator>
#include <system_error>
#include <utility>

#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"

namespace kamerton::runner {
namespace {
namespace wire = contracts::protocol::detail;

constexpr std::string_view tensor_contract = "kamerton:tensorpack:1.0";
constexpr std::string_view tensor_media =
    "application/vnd.kamerton.tensorpack.v1";
constexpr std::string_view state_contract = "kamerton:optimizer_state:1.0";
constexpr std::string_view initialization_contract =
    "kamerton:initialization:1.0";
constexpr std::array<std::string_view, 4U> state_evidence_roles{
    "parameters",
    "optimizer_state_tensorpack",
    "optimizer_state",
    "neuron_reset_ledger",
};

void require_seed_input(const contracts::protocol::RunnerRequest &request,
                        std::span<const artifacts::ArtifactPayload> inputs,
                        bool has_workload) {
  if (has_workload || request.inputs().size() != 1U || inputs.size() != 1U ||
      inputs.front().reference() != request.inputs().front()) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "init requires exactly its authenticated seed input and null workload");
  }
  const auto &seed = request.inputs().front();
  if (seed.name() != "initialization_input" ||
      seed.contract_id() != contracts::protocol::engine_protocol_contract_id ||
      seed.media_type() != "application/json") {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "init requires exactly its authenticated seed input and null workload");
  }
}

void require_canonical_seed_json(const artifacts::ArtifactPayload &input) {
  const auto document = wire::parse_protocol_json(input.bytes());
  if (!std::ranges::equal(wire::canonicalize_protocol_json(document),
                          input.bytes())) {
    throw RunnerError(
        RunnerErrorCode::invalid_json_format,
        "initialization_input must contain exact canonical JSON bytes");
  }
}

[[nodiscard]] contracts::protocol::ArtifactReference
find_report_artifact(const wire::JsonValue &collection, std::string_view role,
                     UpdateEvidenceMessages messages) {
  for (const auto &row : wire::require_array(collection, "report artifacts")) {
    auto reference = wire::parse_artifact_reference(row, "report artifact");
    if (reference.name() == role) {
      return reference;
    }
  }
  throw RunnerError(RunnerErrorCode::output_set_mismatch,
                    messages.missing_artifact);
}

void require_content_match(const contracts::protocol::ContentIdentity &actual,
                           const contracts::protocol::ArtifactReference &target,
                           UpdateEvidenceMessages messages) {
  if (actual.contract_id != target.contract_id() ||
      actual.media_type != target.media_type() ||
      actual.byte_count != target.byte_count() ||
      actual.sha256 != target.sha256()) {
    throw RunnerError(RunnerErrorCode::output_set_mismatch,
                      messages.content_mismatch);
  }
}

void validate_side_format(const wire::JsonObject &side,
                          ReportCountMessages count_messages) {
  constexpr std::array fields{
      std::string_view{"parameters"},
      std::string_view{"optimizer_state_tensorpack"},
      std::string_view{"optimizer_state"},
      std::string_view{"neuron_reset_ledger"},
      std::string_view{"parameter_generation_id"},
      std::string_view{"update_count"},
  };
  wire::require_exact_fields(side, fields, "update evidence side");
  for (const std::string_view role : state_evidence_roles) {
    const auto content = contracts::protocol::parse_content_identity(
        wire::required(side, role, "side"));
    const bool tensor =
        role == "parameters" || role == "optimizer_state_tensorpack";
    if (content.contract_id != (tensor ? tensor_contract : state_contract) ||
        content.media_type != (tensor ? tensor_media : "application/json")) {
      throw RunnerError(RunnerErrorCode::invalid_artifact,
                        "update evidence state format differs");
    }
  }
  if (!wire::is_lower_sha256(wire::require_string(
          wire::required(side, "parameter_generation_id", "side"),
          "parameter_generation_id"))) {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "producer generation is malformed");
  }
  static_cast<void>(canonical_report_count(
      wire::required(side, "update_count", "state evidence"), count_messages));
}

void require_side_bindings(const wire::JsonObject &side,
                           const wire::JsonValue &artifacts, bool after,
                           UpdateEvidenceMessages messages) {
  for (const std::string_view role : state_evidence_roles) {
    const auto expected_role = (after ? "next_" : "") + std::string(role);
    const auto content = contracts::protocol::parse_content_identity(
        wire::required(side, role, "side"));
    if (content.name != expected_role) {
      throw RunnerError(RunnerErrorCode::output_set_mismatch,
                        "update evidence state role differs");
    }
    require_content_match(
        content, find_report_artifact(artifacts, expected_role, messages),
        messages);
  }
}

struct UpdateEvidenceSides final {
  const wire::JsonObject *before;
  const wire::JsonObject *after;
};

[[nodiscard]] UpdateEvidenceSides
extract_update_evidence_sides(const wire::JsonObject &provenance) {
  const auto &update = wire::require_object(
      wire::required(provenance, "update_evidence", "provenance"),
      "update_evidence");
  constexpr std::array fields{
      std::string_view{"before"},
      std::string_view{"after"},
      std::string_view{"freeze_selection_artifact_identity"},
  };
  wire::require_exact_fields(update, fields, "update evidence");
  return {
      .before = &wire::require_object(
          wire::required(update, "before", "evidence"), "before"),
      .after = &wire::require_object(
          wire::required(update, "after", "evidence"), "after"),
  };
}

} // namespace

std::string_view identifier(RunnerErrorCode code) {
  const auto &identities = contracts::protocol::runner_error_identifiers;
  static_assert(std::to_underlying(RunnerErrorCode::output_commit_failed) +
                    1U ==
                contracts::protocol::runner_error_identifiers.size());
  const std::size_t index = std::to_underlying(code);
  if (index < identities.size()) {
    return identities[index];
  }
  throw RunnerError(RunnerErrorCode::invalid_request_schema,
                    "runner error code is outside the closed registry");
}

RunnerErrorCode
protocol_error_code(contracts::protocol::ProtocolErrorCode code) noexcept {
  using contracts::protocol::ProtocolErrorCode;
  return code == ProtocolErrorCode::invalid_json_format
             ? RunnerErrorCode::invalid_json_format
             : RunnerErrorCode::invalid_request_schema;
}

std::vector<std::byte> copy_bytes(std::span<const std::byte> bytes) {
  return {bytes.begin(), bytes.end()};
}

const contracts::protocol::OutputDeclaration &
initialization::output(const contracts::protocol::RunnerRequest &request,
                       contracts::protocol::RequiredOutput expected) {
  const auto *found = request.find_output_declaration(expected);
  if (found == nullptr) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "init output declaration differs from the selected branch");
  }
  return *found;
}

initialization::AdmittedInitializationRequest initialization::admit_request(
    const contracts::protocol::RunnerRequest &request,
    std::span<const artifacts::ArtifactPayload> inputs, bool has_workload,
    bool has_optimizer) {
  require_seed_input(request, inputs, has_workload);
  if (request.expected_outputs().size() != (has_optimizer ? 5U : 2U)) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "init output count differs from the selected branch");
  }
  const auto &parameters = output(request, {
                                               .name = "initial_parameters",
                                               .contract = tensor_contract,
                                               .media = tensor_media,
                                           });
  static_cast<void>(output(request, {
                                        .name = "initialization_record",
                                        .contract = initialization_contract,
                                        .media = "application/json",
                                    }));
  std::optional<std::string> state_path;
  if (has_optimizer) {
    state_path = output(request,
                        {
                            .name = "initial_optimizer_state_tensorpack",
                            .contract = tensor_contract,
                            .media = tensor_media,
                        })
                     .path();
    static_cast<void>(output(request, {
                                          .name = "initial_optimizer_state",
                                          .contract = state_contract,
                                          .media = "application/json",
                                      }));
    static_cast<void>(output(request, {
                                          .name = "initial_neuron_reset_ledger",
                                          .contract = state_contract,
                                          .media = "application/json",
                                      }));
  }
  require_canonical_seed_json(inputs.front());
  return {
      .parameters_path = parameters.path(),
      .state_path = std::move(state_path),
  };
}

std::vector<artifacts::ArtifactPayload> initialization::package_outputs(
    const contracts::protocol::RunnerRequest &request,
    InitializationOutputBytes payloads) {
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "initial_parameters") {
      outputs.emplace_back(declaration, copy_bytes(payloads.parameters));
    } else if (declaration.name() == "initialization_record") {
      outputs.emplace_back(declaration,
                           std::move(payloads.initialization_record));
    } else if (payloads.has_optimizer_state) {
      if (declaration.name() == "initial_optimizer_state_tensorpack") {
        outputs.emplace_back(declaration,
                             copy_bytes(payloads.state_tensorpack));
      } else if (declaration.name() == "initial_neuron_reset_ledger") {
        outputs.emplace_back(declaration,
                             copy_bytes(payloads.neuron_reset_ledger));
      } else {
        outputs.emplace_back(declaration, copy_bytes(payloads.descriptor));
      }
    }
  }
  return outputs;
}

std::uint64_t canonical_report_count(const wire::JsonValue &value,
                                     ReportCountMessages messages) {
  const std::string &text = wire::require_string(value, messages.role);
  std::uint64_t parsed = 0U;
  const char *const end_of_text = std::next(text.data(), std::ssize(text));
  const auto [end, error] = std::from_chars(text.data(), end_of_text, parsed);
  if (error != std::errc{} || end != end_of_text ||
      text != std::to_string(parsed)) {
    throw RunnerError(RunnerErrorCode::invalid_json_format,
                      messages.invalid_count);
  }
  return parsed;
}

namespace {

void require_no_train_sequence_control(const wire::JsonValue &report_inputs) {
  for (const auto &row : wire::require_array(report_inputs, "inputs")) {
    const auto &object = wire::require_object(row, "producer input");
    if (wire::require_string(wire::required(object, "name", "producer input"),
                             "name") ==
        contracts::protocol::train_sequence_control_role) {
      throw RunnerError(
          RunnerErrorCode::output_set_mismatch,
          "non-train producer report must not declare train_sequence_control");
    }
  }
}

} // namespace

std::string
validate_update_evidence_generation(const wire::JsonObject &report,
                                    const wire::JsonObject &provenance,
                                    UpdateEvidenceMessages messages) {
  const auto sides = extract_update_evidence_sides(provenance);
  const auto &before = *sides.before;
  const auto &after = *sides.after;
  validate_side_format(before, messages.update_count);
  validate_side_format(after, messages.update_count);
  const auto &update = wire::require_object(
      wire::required(provenance, "update_evidence", "provenance"),
      "update evidence");
  const auto freeze = contracts::protocol::parse_content_identity(
      wire::required(update, "freeze_selection_artifact_identity", "update"));
  if (freeze.contract_id != contracts::protocol::engine_protocol_contract_id ||
      freeze.media_type != "application/json") {
    throw RunnerError(RunnerErrorCode::invalid_artifact,
                      "producer freeze authority format differs");
  }
  const auto &report_inputs = wire::required(report, "inputs", "report");
  require_side_bindings(before, report_inputs, false, messages);
  require_side_bindings(after, wire::required(report, "outputs", "report"),
                        true, messages);
  const auto &after_generation = wire::require_string(
      wire::required(after, "parameter_generation_id", "after"), "generation");
  if (freeze.name != "freeze_selection" ||
      wire::require_string(
          wire::required(before, "parameter_generation_id", "before"),
          "generation") == after_generation) {
    throw RunnerError(RunnerErrorCode::output_set_mismatch,
                      "producer update authority is inconsistent");
  }
  require_content_match(
      freeze, find_report_artifact(report_inputs, "freeze_selection", messages),
      messages);
  if (wire::require_string(wire::required(report, "verb", "report"), "verb") ==
      "train") {
    std::vector<contracts::protocol::ArtifactReference> inputs;
    for (const auto &row : wire::require_array(report_inputs, "inputs")) {
      inputs.push_back(wire::parse_artifact_reference(row, "producer input"));
    }
    validate_train_step_records(provenance, inputs, messages.train_count);
  } else {
    require_no_train_sequence_control(report_inputs);
    const auto incoming_count =
        canonical_report_count(wire::required(before, "update_count", "before"),
                               messages.update_count);
    const auto outgoing_count = canonical_report_count(
        wire::required(after, "update_count", "after"), messages.update_count);
    if (outgoing_count <= incoming_count ||
        outgoing_count - incoming_count != 1U) {
      throw RunnerError(RunnerErrorCode::output_set_mismatch,
                        "producer update count did not advance once");
    }
  }
  return after_generation;
}

} // namespace kamerton::runner

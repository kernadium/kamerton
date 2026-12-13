#include "capability/capability_route.hpp"
#include "runner_internal.hpp"
#include "training/training_internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/hip/runner/publication.hpp"

namespace kamerton::hip::runner::detail {
namespace {

[[noreturn]] void mismatch(std::string_view message) {
  throw RunnerError(RunnerErrorCode::output_set_mismatch, message);
}

[[nodiscard]] bool execution_matches(
    const JsonValue &value,
    const ::kamerton::contracts::protocol::RequestedExecution &expected) {
  const ::kamerton::contracts::protocol::RequestedExecution observed =
      parse_requested_execution(value);
  return observed == expected;
}

struct ArtifactEvidenceLabels final {
  std::string_view array_role;
  std::string_view entry_role;
  std::string_view incomplete_message;
  std::string_view mismatch_message;
};

constexpr ArtifactEvidenceLabels input_evidence_labels{
    .array_role = "report inputs",
    .entry_role = "report input",
    .incomplete_message = "report input evidence is incomplete",
    .mismatch_message = "report input evidence does not match its request",
};

constexpr ArtifactEvidenceLabels output_evidence_labels{
    .array_role = "report outputs",
    .entry_role = "report output",
    .incomplete_message = "report output evidence is incomplete",
    .mismatch_message = "report output evidence does not match its exact bytes",
};

template <typename Expected, typename Reference>
void validate_artifact_bindings(const JsonValue &value,
                                const ArtifactEvidenceLabels &labels,
                                std::span<const Expected> expected,
                                const Reference &reference) {
  const JsonValue::Array &entries = require_array(value, labels.array_role);
  if (entries.size() != expected.size()) {
    mismatch(labels.incomplete_message);
  }
  for (std::size_t index = 0U; index < entries.size(); ++index) {
    if (parse_artifact_reference(entries[index], labels.entry_role) !=
        std::invoke(reference, expected[index])) {
      mismatch(labels.mismatch_message);
    }
  }
}

void validate_declaration_binding(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const ExecutionResult &result) {
  if (result.exit_code() != 0U) {
    return;
  }
  if (request.expected_outputs().size() != result.outputs().size()) {
    mismatch("successful result does not cover every declared output");
  }
  for (std::size_t index = 0U; index < result.outputs().size(); ++index) {
    const ::kamerton::contracts::protocol::OutputDeclaration &declaration =
        request.expected_outputs()[index];
    const ::kamerton::contracts::protocol::ArtifactReference &reference =
        result.outputs()[index].reference();
    if (reference.name() != declaration.name() ||
        reference.contract_id() != declaration.contract_id() ||
        reference.media_type() != declaration.media_type() ||
        reference.path() != declaration.path()) {
      mismatch("result output identity does not match its declaration");
    }
  }
}

/** PROTOCOL-001 update_evidence.location and report_rules[12]: successful
 * apply-optimizer, train-step and train carry one closed update_evidence
 * object; successful optimizer-state consumers (those three and
 * reset-neurons) name the source state's producing configuration digest;
 * every other or failed report carries JSON null for each. */
void validate_state_provenance(
    const JsonObject &provenance,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::uint8_t exit_code) {
  const std::string_view verb = request.verb();
  const bool success = exit_code == 0U;
  const bool updates_optimizer =
      success &&
      (verb == "apply-optimizer" || verb == "train-step" || verb == "train");
  const bool consumes_state =
      updates_optimizer || (success && verb == "reset-neurons");
  const auto &evidence = required(provenance, "update_evidence", "provenance");
  const auto &source =
      required(provenance, "source_state_configuration_sha256", "provenance");
  if (is_null(evidence) == updates_optimizer ||
      is_null(source) == consumes_state) {
    mismatch("state provenance does not match a successful optimizer-state "
             "consumer");
  }
  if (updates_optimizer) {
    constexpr std::array fields{
        std::string_view{"before"},
        std::string_view{"after"},
        std::string_view{"freeze_selection_artifact_identity"},
    };
    require_exact_fields(require_object(evidence, "update_evidence"), fields,
                         "update_evidence");
  }
}

void validate_provenance_shape(
    const JsonObject &report,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::uint8_t exit_code) {
  const auto &provenance = report_provenance(report);
  const auto &snapshots = require_array(
      required(provenance, "snapshots", "provenance"), "snapshots");
  const auto &steps = require_array(
      required(provenance, "train_steps", "provenance"), "train_steps");
  const auto &source =
      required(provenance, "source_state_configuration_sha256", "provenance");
  if (!is_null(source) && !is_lower_sha256(require_string(
                              source, "source_state_configuration_sha256"))) {
    mismatch("source configuration must be null or a canonical digest");
  }
  if ((exit_code != 0U || request.verb() != "train") && !steps.empty()) {
    mismatch("report cannot expose uncommitted or non-train steps");
  }
  validate_state_provenance(provenance, request, exit_code);
  if (exit_code == 0U && request.verb() == "train") {
    if (!snapshots.empty()) {
      mismatch("train keeps every per-step snapshot private");
    }
    validate_train_provenance(provenance, request);
  }
  if (request.verb() == "init" &&
      (!snapshots.empty() || !steps.empty() ||
       !is_null(required(provenance, "selftest", "provenance")) ||
       !is_null(required(provenance, "update_evidence", "provenance")) ||
       !is_null(source))) {
    mismatch(
        "init report cannot invent graph snapshots or consumed training state");
  }
}

[[nodiscard]] bool report_identity_matches(
    const JsonObject &report,
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  const auto text = [&](std::string_view name) {
    return require_string(required(report, name, "report"), name);
  };
  return text("contract_id") == request.contract_id() &&
         text("request_id") == request.request_id() &&
         text("request_sha256") == request.sha256() &&
         text("verb") == request.verb();
}

[[nodiscard]] bool execution_identity_matches(
    const JsonObject &report,
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return execution_matches(required(report, "requested_execution", "report"),
                           request.requested_execution()) &&
         execution_matches(required(report, "resolved_execution", "report"),
                           request.requested_execution());
}

} // namespace

std::uint64_t report_update_count(const JsonValue &value) {
  return ::kamerton::runner::canonical_report_count(value);
}

void validate_train_provenance(
    const JsonObject &provenance,
    const ::kamerton::contracts::protocol::RunnerRequest &request) {
  // Every structural defect of the closed train records is a report/output
  // mismatch, whatever primitive check observed it first.
  try {
    ::kamerton::runner::validate_train_step_records(provenance,
                                                    request.inputs());
  } catch (const TrainingStateArtifactError &error) {
    mismatch(error.what());
  } catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
    mismatch(error.what());
  } catch (const RunnerError &error) {
    if (error.code() == RunnerErrorCode::output_set_mismatch) {
      throw;
    }
    mismatch(error.what());
  }
}

JsonValue parse_engine_report(std::span<const std::byte> bytes) try {
  auto document =
      ::kamerton::contracts::protocol::detail::parse_canonical_engine_report(
          bytes, "report");
  if (!document.has_value()) {
    mismatch("report must be exact RFC 8785 JSON bytes");
  }
  return std::move(*document);
} catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
  throw RunnerError(protocol_error_code(error.code()), error.what());
}

void authenticate_report(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const ExecutionResult &result) try {
  const JsonValue document = parse_engine_report(result.report_bytes());
  const JsonObject &report = require_object(document, "report");
  const std::uint8_t exit_code = validate_report_outcome(report);
  if (exit_code != result.exit_code() ||
      !report_identity_matches(report, request) ||
      !execution_identity_matches(report, request)) {
    mismatch(
        "report identity or exit classification does not match its request");
  }
  validate_provenance_shape(report, request, exit_code);
  validate_artifact_bindings(required(report, "inputs", "report"),
                             input_evidence_labels, request.inputs(),
                             std::identity{});
  validate_declaration_binding(request, result);
  validate_artifact_bindings(
      required(report, "outputs", "report"), output_evidence_labels,
      result.outputs(), &::kamerton::artifacts::ArtifactPayload::reference);
  if (exit_code == 0U && request.verb() == "capabilities") {
    validate_capabilities_result(required(report, "capabilities", "report"),
                                 request, result.outputs());
  }
} catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
  throw RunnerError(protocol_error_code(error.code()), error.what());
}

} // namespace kamerton::hip::runner::detail

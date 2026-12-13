#include "producer_report.hpp"

#include <algorithm>
#include <set>

#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace wire = contracts::protocol::detail;
namespace protocol = contracts::protocol;
namespace {

[[noreturn]] void invalid(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, message);
}

void artifact_rows(const JsonValue &value) {
  std::set<std::string> names;
  for (const auto &row : wire::require_array(value, "report artifacts")) {
    const auto reference =
        wire::parse_artifact_reference(row, "report artifact");
    static_cast<void>(protocol::content_identity(reference));
    if (!wire::is_declared_path(reference.path()) ||
        !names.insert(reference.name()).second) {
      invalid("producer artifacts require unique roles and canonical paths");
    }
  }
}

} // namespace

std::uint64_t report_count(const JsonValue &value) {
  try {
    return ::kamerton::runner::canonical_report_count(
        value, {
                   .role = "report count",
                   .invalid_count =
                       "report count must be a canonical unsigned decimal",
               });
  } catch (const RunnerError &error) {
    invalid(error.what());
  }
}

protocol::ArtifactReference report_artifact(const JsonValue &artifacts,
                                            std::string_view role) {
  for (const auto &row : wire::require_array(artifacts, "report artifacts")) {
    auto reference = wire::parse_artifact_reference(row, "report artifact");
    if (reference.name() == role) {
      return reference;
    }
  }
  invalid("producer report does not carry the required explicit role");
}

void require_content(const protocol::ContentIdentity &actual,
                     const protocol::ArtifactReference &expected) {
  // Callers make the explicit current/next role mapping. Neither that mapped
  // role nor relocation of a path can stand in for any exact content field.
  if (actual.contract_id != expected.contract_id() ||
      actual.media_type != expected.media_type() ||
      actual.byte_count != expected.byte_count() ||
      actual.sha256 != expected.sha256()) {
    invalid("producer content does not join the exact authenticated artifact");
  }
}

protocol::ContentIdentity
original_cache_input_identity(const JsonObject &report,
                              const JsonValue &snapshot) {
  const auto reference =
      report_artifact(wire::required(report, "inputs", "report"), "input");
  if (reference.contract_id() != "kamerton:tensorpack:1.0" ||
      reference.media_type() != "application/vnd.kamerton.tensorpack.v1") {
    invalid("cache producer input must have the original TensorPack contract");
  }
  const auto identity = protocol::content_identity(reference);
  const auto &object = wire::require_object(snapshot, "cache snapshot");
  const auto &inputs = wire::require_array(
      wire::required(object, "input_artifact_identities", "cache snapshot"),
      "cache original inputs");
  if (inputs.size() != 1U ||
      protocol::parse_content_identity(inputs.front()) != identity) {
    invalid("cache original input identity differs from its producer report");
  }
  // PROTOCOL-001 retains the original FP32 artifact identity separately from
  // the stored compute tensor. BF16 rounding is not invertible: reserializing
  // cache.input cannot reconstruct the producer's original artifact bytes.
  // The caller still authenticates the complete snapshot, producer, cache
  // payload and typed compute inventory before adopting the authority.
  return identity;
}

const JsonObject &report_provenance(const JsonObject &report) {
  const auto &provenance =
      wire::require_engine_report_provenance(report, "producer report");
  static_cast<void>(wire::require_array(
      wire::required(provenance, "snapshots", "provenance"), "snapshots"));
  static_cast<void>(wire::require_array(
      wire::required(provenance, "train_steps", "provenance"), "train steps"));
  const auto &source = wire::required(
      provenance, "source_state_configuration_sha256", "provenance");
  if (!wire::is_null(source) && !wire::is_lower_sha256(wire::require_string(
                                    source, "source configuration"))) {
    invalid("source state configuration is not null or canonical SHA-256");
  }
  return provenance;
}

JsonValue
read_successful_report(const artifacts::ArtifactPayload &payload,
                       std::span<const std::string_view> allowed_verbs) {
  if (payload.reference().contract_id() !=
          protocol::engine_protocol_contract_id ||
      payload.reference().media_type() != "application/json") {
    invalid("producer report must have the ordinary protocol JSON contract");
  }
  auto canonical =
      wire::parse_canonical_engine_report(payload.bytes(), "producer report");
  if (!canonical.has_value()) {
    invalid("producer report must contain exact canonical JSON bytes");
  }
  auto document = std::move(*canonical);
  const auto &report = wire::require_object(document, "producer report");
  auto field = [&](std::string_view name) -> const JsonValue & {
    return wire::required(report, name, "producer report");
  };
  const auto text = [&](std::string_view name) -> const std::string & {
    return wire::require_string(field(name), name);
  };
  const auto *exit = std::get_if<wire::JsonNumber>(&field("exit_code").storage);
  if (text("contract_id") != protocol::engine_protocol_contract_id ||
      !wire::is_request_id(text("request_id")) ||
      !wire::is_lower_sha256(text("request_sha256")) ||
      std::ranges::find(allowed_verbs, text("verb")) == allowed_verbs.end() ||
      text("status") != "success" || exit == nullptr || exit->value != 0.0 ||
      !wire::is_null(field("refusal")) || !wire::is_null(field("error")) ||
      !wire::is_null(field("capabilities"))) {
    invalid("producer is not a successful allowed ordinary operation");
  }
  const auto requested =
      wire::parse_requested_execution(field("requested_execution"));
  if (requested !=
      wire::parse_requested_execution(field("resolved_execution"))) {
    invalid("successful producer cannot substitute its requested execution");
  }
  artifact_rows(field("inputs"));
  artifact_rows(field("outputs"));
  const auto &provenance = report_provenance(report);
  if (!wire::is_null(wire::required(provenance, "selftest", "provenance"))) {
    invalid("ordinary artifact producer cannot carry selftest evidence");
  }
  return document;
}

const JsonValue &report_snapshot(const JsonObject &report,
                                 std::string_view payload_role) {
  const auto &provenance = report_provenance(report);
  const auto &snapshots = wire::require_array(
      wire::required(provenance, "snapshots", "provenance"), "snapshots");
  if (snapshots.size() != 1U) {
    invalid("snapshot producer must retain exactly one phase identity");
  }
  const auto &snapshot =
      wire::require_object(snapshots.front(), "phase snapshot");
  const auto &identity = wire::require_object(
      wire::required(snapshot, "snapshot_identity", "phase snapshot"),
      "snapshot identity");
  if (wire::require_string(wire::required(identity, "payload_artifact_name",
                                          "snapshot identity"),
                           "payload role") != payload_role) {
    invalid("producer snapshot names another payload role");
  }
  if (wire::canonicalize_protocol_json(
          wire::required(identity, "producer_verb", "snapshot identity")) !=
      wire::canonicalize_protocol_json(
          wire::required(report, "verb", "producer report"))) {
    invalid("snapshot phase verb differs from its producer envelope");
  }
  const auto &execution = wire::require_object(
      wire::required(snapshot, "execution_identities", "snapshot"),
      "snapshot execution");
  for (const auto *const field :
       {"requested_execution", "resolved_execution"}) {
    if (wire::canonicalize_protocol_json(
            wire::required(execution, field, "snapshot execution")) !=
        wire::canonicalize_protocol_json(
            wire::required(report, field, "producer report"))) {
      invalid("snapshot execution differs from its producer envelope");
    }
  }
  return snapshots.front();
}

} // namespace kamerton::kokkos::runner::detail

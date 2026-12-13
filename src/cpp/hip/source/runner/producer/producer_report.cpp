#include "../training/training_internal.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kamerton::hip::runner::detail {
namespace {
using ::kamerton::contracts::protocol::detail::require_exact_object;

[[nodiscard]] const std::string &text(const JsonObject &object,
                                      std::string_view field) {
  return require_string(required(object, field, "producer report"), field);
}

void validate_artifacts(const JsonValue &value) {
  std::vector<std::string> names;
  for (const auto &row : require_array(value, "producer artifacts")) {
    const auto artifact = parse_artifact_reference(row, "producer artifact");
    if (std::ranges::find(names, artifact.name()) != names.end()) {
      throw TrainingStateArtifactError(
          "producer artifact roles must be unique");
    }
    names.push_back(artifact.name());
  }
}

[[nodiscard]] std::uint8_t validate_envelope(const JsonObject &report) {
  if (text(report, "contract_id") !=
          ::kamerton::contracts::protocol::engine_protocol_contract_id ||
      text(report, "request_id").empty() ||
      !is_lower_sha256(text(report, "request_sha256")) ||
      !is_protocol_verb(text(report, "verb"))) {
    throw TrainingStateArtifactError(
        "producer report has an unsupported or malformed envelope");
  }
  const auto exit_code = validate_report_outcome(report);
  validate_artifacts(required(report, "inputs", "report"));
  validate_artifacts(required(report, "outputs", "report"));
  return exit_code;
}

void validate_producer_provenance(const JsonObject &report, bool success) {
  const auto &provenance = report_provenance(report);
  const auto &snapshots = require_array(
      required(provenance, "snapshots", "provenance"), "snapshots");
  const auto &steps = require_array(
      required(provenance, "train_steps", "provenance"), "train_steps");
  const auto &verb = text(report, "verb");
  const bool updated = success && (verb == "apply-optimizer" ||
                                   verb == "train-step" || verb == "train");
  const bool consumed = updated || (success && verb == "reset-neurons");
  const auto &source =
      required(provenance, "source_state_configuration_sha256", "provenance");
  const auto &update = required(provenance, "update_evidence", "provenance");
  const auto &selftest = required(provenance, "selftest", "provenance");
  if ((!is_null(selftest) && (!success || verb != "selftest")) ||
      (!success && !snapshots.empty()) ||
      ((!success || verb != "train") && !steps.empty()) ||
      is_null(source) == consumed || is_null(update) == updated ||
      (!is_null(source) &&
       !is_lower_sha256(require_string(source, "source configuration")))) {
    throw TrainingStateArtifactError(
        "producer provenance differs from its successful verb");
  }
  if (!is_null(selftest)) {
    static_cast<void>(require_object(selftest, "selftest"));
  }
  if (updated) {
    constexpr std::array fields{
        std::string_view{"before"},
        std::string_view{"after"},
        std::string_view{"freeze_selection_artifact_identity"},
    };
    require_exact_fields(require_object(update, "update evidence"), fields,
                         "update evidence");
  }
}

struct OrderedRowSchema final {
  std::string_view row_role;
  std::string_view key_field;
  std::string_view value_field;
  std::string_view invalid_message;
};

template <typename ValidValue>
void validate_unique_ordered_rows(const JsonValue::Array &entries,
                                  const OrderedRowSchema &schema,
                                  const ValidValue &valid_value) {
  const std::array fields{schema.key_field, schema.value_field};
  std::string previous;
  for (const auto &entry : entries) {
    const auto &row = require_exact_object(entry, fields, schema.row_role);
    const auto &key = text(row, schema.key_field);
    if (key.empty() || key <= previous ||
        !valid_value(text(row, schema.value_field))) {
      throw TrainingStateArtifactError(std::string(schema.invalid_message));
    }
    previous = key;
  }
}

[[nodiscard]] bool validate_file_group(const JsonValue &value) {
  constexpr auto fields =
      std::to_array<std::string_view>({"files", "absence_reason"});
  const auto &group =
      require_exact_object(value, fields, "producer file group");
  const auto &files = require_array(required(group, "files", "group"), "files");
  const auto &absence = required(group, "absence_reason", "group");
  if (files.empty()) {
    const auto *reason = std::get_if<std::string>(&absence.storage);
    if (reason == nullptr || reason->empty()) {
      throw TrainingStateArtifactError(
          "absent producer files require an explicit factual reason");
    }
    return false;
  }
  if (!is_null(absence)) {
    throw TrainingStateArtifactError(
        "present producer files cannot claim absence");
  }
  validate_unique_ordered_rows(
      files,
      {
          .row_role = "producer file",
          .key_field = "path",
          .value_field = "sha256",
          .invalid_message =
              "producer files require unique ordered paths and digests",
      },
      is_lower_sha256);
  return true;
}

void validate_source_identity(const JsonValue &value) {
  constexpr auto fields =
      std::to_array<std::string_view>({"commit", "tree", "roots"});
  const auto &source = require_exact_object(value, fields, "producer source");
  for (const std::string_view field : {"commit", "tree"}) {
    if (field == "commit" && is_null(required(source, field, "source"))) {
      continue;
    }
    const auto &identity = text(source, field);
    if ((identity.size() != 40U && identity.size() != 64U) ||
        !std::ranges::all_of(identity, [](char digit) {
          return (digit >= '0' && digit <= '9') ||
                 (digit >= 'a' && digit <= 'f');
        })) {
      throw TrainingStateArtifactError(
          "producer source requires immutable Git object identities");
    }
  }
  const auto &roots =
      require_array(required(source, "roots", "source"), "roots");
  if (roots.empty()) {
    throw TrainingStateArtifactError("producer source roots cannot be absent");
  }
  std::string previous;
  for (const auto &root : roots) {
    const auto &path = require_string(root, "source root");
    if (!is_declared_path(path) || path <= previous) {
      throw TrainingStateArtifactError(
          "source roots must be unique ordered repository-relative paths");
    }
    previous = path;
  }
}

void validate_toolchain(const JsonValue &value) {
  const auto &entries = require_array(value, "producer toolchain");
  if (entries.empty()) {
    throw TrainingStateArtifactError("producer toolchain cannot be absent");
  }
  validate_unique_ordered_rows(
      entries,
      {
          .row_role = "toolchain entry",
          .key_field = "name",
          .value_field = "version",
          .invalid_message =
              "toolchain entries require unique ordered names and exact "
              "versions",
      },
      [](std::string_view version) { return !version.empty(); });
}

} // namespace

const JsonObject &report_provenance(const JsonObject &report) {
  return ::kamerton::contracts::protocol::detail::
      require_engine_report_provenance(report, "report");
}

::kamerton::contracts::protocol::ArtifactReference
parse_content_identity(const JsonValue &value) {
  constexpr auto fields = std::to_array<std::string_view>(
      {"name", "contract_id", "media_type", "byte_count", "sha256"});
  const auto &identity =
      require_exact_object(value, fields, "content identity");
  if (!is_artifact_name(text(identity, "name")) ||
      !is_contract_id(text(identity, "contract_id")) ||
      !is_media_type(text(identity, "media_type")) ||
      !is_canonical_positive_u64(text(identity, "byte_count")) ||
      !is_lower_sha256(text(identity, "sha256"))) {
    throw TrainingStateArtifactError("content identity has an invalid member");
  }
  // This projection never opens a path; retain only its five authority fields.
  return ::kamerton::contracts::protocol::ArtifactReference(
      text(identity, "name"), text(identity, "contract_id"),
      text(identity, "media_type"), "unconsumed-content",
      text(identity, "byte_count"), text(identity, "sha256"));
}

::kamerton::contracts::protocol::ArtifactReference
report_artifact(const JsonValue &collection, std::string_view role) {
  for (const auto &row : require_array(collection, "producer artifacts")) {
    auto reference = parse_artifact_reference(row, "producer artifact");
    if (reference.name() == role) {
      return reference;
    }
  }
  throw TrainingStateIdentityError(
      "producer report omits a required phase artifact");
}

JsonValue read_successful_producer_report(
    const ::kamerton::artifacts::ArtifactPayload &payload,
    std::span<const std::string_view> allowed_verbs) {
  return with_training_artifact_errors([&] {
    auto document = parse_engine_report(payload.bytes());
    const auto &report = require_object(document, "producer report");
    const auto exit_code = validate_envelope(report);
    const auto requested = parse_requested_execution(
        required(report, "requested_execution", "report"));
    const auto resolved = parse_requested_execution(
        required(report, "resolved_execution", "report"));
    validate_producer_provenance(report, exit_code == 0U);
    if (exit_code != 0U ||
        std::ranges::find(allowed_verbs, text(report, "verb")) ==
            allowed_verbs.end()) {
      throw TrainingStateIdentityError(
          "state authority requires a successful allowed producer");
    }
    if (requested != resolved) {
      throw TrainingStateIdentityError("producer execution resolution differs");
    }
    return document;
  });
}

void require_snapshot_execution_matches(
    const JsonObject &report,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const JsonObject &snapshot, const SnapshotExecutionMessages &messages) {
  const auto &execution = require_object(
      required(snapshot, "execution_identities", "snapshot"), "execution");
  for (const auto *const field :
       {"requested_execution", "resolved_execution"}) {
    if (canonicalize_protocol_json(required(execution, field, "execution")) !=
        canonicalize_protocol_json(required(report, field, "report"))) {
      throw TrainingStateIdentityError(std::string(messages.identity_mismatch));
    }
  }
  if (parse_requested_execution(
          required(report, "requested_execution", "report")) !=
      request.requested_execution()) {
    throw TrainingStateIdentityError(std::string(messages.execution_mismatch));
  }
}

void validate_gradient_producer(const JsonValue &value) {
  constexpr auto fields = std::to_array<std::string_view>({
      "implementation",
      "source",
      "toolchain",
      "dependency_locks",
      "build_artifacts",
  });
  const auto &producer =
      require_exact_object(value, fields, "gradient producer");
  constexpr auto implementation_fields = std::to_array<std::string_view>(
      {"projection_id", "family_id", "engine_id", "registered"});
  const auto &implementation =
      require_exact_object(required(producer, "implementation", "producer"),
                           implementation_fields, "implementation");
  const auto &projection = text(implementation, "projection_id");
  const auto &family = text(implementation, "family_id");
  const bool registered = require_boolean(
      required(implementation, "registered", "implementation"), "registered");
  const auto &engine = required(implementation, "engine_id", "implementation");
  if (!is_null(engine)) {
    static_cast<void>(require_string(engine, "engine_id"));
  }
  validate_source_identity(required(producer, "source", "producer"));
  validate_toolchain(required(producer, "toolchain", "producer"));
  static_cast<void>(
      validate_file_group(required(producer, "dependency_locks", "producer")));
  const bool has_binary =
      validate_file_group(required(producer, "build_artifacts", "producer"));
  // Authenticate the producing implementation, independently of admitted
  // routes.
  if (projection != "cpp" || family != "cpp_hip" || is_null(engine) ||
      require_string(engine, "engine_id") != "cpp_hip" || !registered ||
      !has_binary) {
    throw TrainingStateIdentityError(
        "gradient producer does not name the registered native implementation");
  }
}

} // namespace kamerton::hip::runner::detail

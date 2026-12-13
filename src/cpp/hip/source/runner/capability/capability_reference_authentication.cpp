#include "capability_authentication_internal.hpp"

#include <array>
#include <string>
#include <string_view>
#include <variant>

namespace kamerton::hip::runner::detail {

namespace {

void validate_argv(const JsonValue &argv, EvidenceContext &context) {
  const auto &arguments = require_array(argv, "producer_argv");
  require(!arguments.empty(), "producer_argv must be nonempty");
  for (const auto &argument : arguments) {
    static_cast<void>(nonempty(argument, "producer argument"));
  }
  if (context.producer_argv.has_value()) {
    require(same_json(argv, *context.producer_argv),
            "capability references name different producers");
  } else {
    context.producer_argv = canonicalize_protocol_json(argv);
  }
}

void validate_common_reference(const JsonObject &reference,
                               const ReferenceExpectation &expected,
                               EvidenceContext &context) {
  const auto &output = *context.output;
  require(
      require_string(required(reference, "evidence_path", "reference"),
                     "evidence_path") == output.path() &&
          require_string(
              required(reference, "evidence_media_type", "reference"),
              "evidence_media_type") == output.media_type() &&
          require_string(
              required(reference, "evidence_byte_count", "reference"),
              "evidence_byte_count") == output.byte_count() &&
          require_string(required(reference, "evidence_sha256", "reference"),
                         "evidence_sha256") == output.sha256(),
      "capability reference does not authenticate the published evidence");
  const auto *resolved = resolve_json_pointer(
      context.document,
      require_string(required(reference, "evidence_json_pointer", "reference"),
                     "evidence_json_pointer"));
  require(resolved != nullptr && same_json(*resolved, *expected.value),
          "capability evidence pointer does not resolve to the reported value");
  validate_argv(required(reference, "producer_argv", "reference"), context);
  const auto &exit_code =
      required(reference, "producer_exit_code", "reference");
  const auto *number = std::get_if<JsonNumber>(&exit_code.storage);
  require(number != nullptr && number->lexeme == "0",
          "capability producer exit code must be integer zero");
  require(require_string(
              required(reference, "producer_identity_sha256", "reference"),
              "producer_identity_sha256") == context.producer_identity_sha256,
          "capability reference names another producer identity");
}

} // namespace

inline namespace authentication_internal {

void validate_reference(const JsonValue &value,
                        const ReferenceExpectation &expected,
                        EvidenceContext &context) {
  require(expected.evaluation == CapabilityEvaluation::runtime_query,
          "compile-target dtype answer lacks a resolving proof");
  const auto &reference = require_object(value, "evidence_reference");
  constexpr std::array<std::string_view, 11U> runtime_fields{
      "provenance_class",
      "evidence_path",
      "evidence_media_type",
      "evidence_byte_count",
      "evidence_sha256",
      "evidence_json_pointer",
      "producer_argv",
      "producer_exit_code",
      "producer_identity_sha256",
      "query_id",
      "executed_device_identity",
  };
  require_exact_fields(reference, runtime_fields, "evidence_reference");
  require(require_string(required(reference, "provenance_class", "reference"),
                         "provenance_class") == "runtime_query",
          "capability reference has another provenance class");
  validate_common_reference(reference, expected, context);
  require(require_string(required(reference, "query_id", "reference"),
                         "query_id") == expected.query_id &&
              same_json(
                  required(reference, "executed_device_identity", "reference"),
                  context.device_key),
          "runtime-query reference does not bind its query and device");
}

[[nodiscard]] std::string runtime_query_id(std::string_view subject) {
  return "cpp_hip.runtime_query." + std::string(subject);
}

} // namespace authentication_internal

} // namespace kamerton::hip::runner::detail

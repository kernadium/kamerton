#include "kamerton/contracts/protocol/json.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::contracts::protocol {
namespace {

constexpr std::size_t maximum_request_size = std::size_t{16U} * 1024U * 1024U;

[[nodiscard]] std::string bytes_as_string(std::span<const std::byte> bytes) {
  std::string text(bytes.size(), '\0');
  std::ranges::transform(bytes, text.begin(), [](std::byte value) {
    return static_cast<char>(std::to_integer<unsigned char>(value));
  });
  return text;
}

[[nodiscard]] std::vector<ArtifactReference>
parse_inputs(const detail::JsonValue &value) {
  std::vector<ArtifactReference> result;
  for (const detail::JsonValue &entry :
       detail::require_array(value, "inputs")) {
    result.push_back(detail::parse_artifact_reference(entry, "input"));
  }
  return result;
}

[[nodiscard]] std::vector<OutputDeclaration>
parse_outputs(const detail::JsonValue &value) {
  std::vector<OutputDeclaration> result;
  for (const detail::JsonValue &entry :
       detail::require_array(value, "expected_outputs")) {
    result.push_back(detail::parse_output_declaration(entry));
  }
  return result;
}

} // namespace

RequestedExecution::RequestedExecution(configuration::ExecutionTarget target,
                                       RequestedDataTypes data_types,
                                       std::string materialization_permission)
    : target_(std::move(target)), data_types_(std::move(data_types)),
      materialization_permission_(std::move(materialization_permission)) {}

ArtifactReference::ArtifactReference(std::string name, std::string contract_id,
                                     std::string media_type, std::string path,
                                     std::string byte_count, std::string sha256)
    : ArtifactDeclarationBase(std::move(name), std::move(contract_id),
                              std::move(media_type), std::move(path)),
      byte_count_(std::move(byte_count)), sha256_(std::move(sha256)) {}

OutputDeclaration::OutputDeclaration(std::string name, std::string contract_id,
                                     std::string media_type, std::string path)
    : ArtifactDeclarationBase(std::move(name), std::move(contract_id),
                              std::move(media_type), std::move(path)) {}

const OutputDeclaration *
RunnerRequest::find_output_declaration(RequiredOutput expected) const {
  const auto found = std::ranges::find(expected_outputs_, expected.name,
                                       &OutputDeclaration::name);
  if (found == expected_outputs_.end() ||
      found->contract_id() != expected.contract ||
      found->media_type() != expected.media) {
    return nullptr;
  }
  return &*found;
}

RunnerRequest parse_request(std::span<const std::byte> bytes) {
  if (bytes.empty() || bytes.size() > maximum_request_size) {
    throw ProtocolError(ProtocolErrorCode::invalid_json_format,
                        "request must fit the finite nonempty input budget");
  }
  const detail::JsonValue document = detail::parse_protocol_json(bytes);
  const detail::JsonObject &object =
      detail::require_object(document, "request");
  constexpr std::array<std::string_view, 9> fields{
      "contract_id",
      "request_id",
      "verb",
      "output_directory",
      "requested_execution",
      "allow_substitution",
      "configuration",
      "inputs",
      "expected_outputs",
  };
  detail::require_exact_fields(object, fields, "request");
  const auto field = [&](std::string_view name) -> const detail::JsonValue & {
    return detail::required(object, name, "request");
  };
  const detail::JsonValue &configuration = field("configuration");
  std::vector<std::byte> configuration_bytes =
      detail::canonicalize_protocol_json(configuration);
  std::vector<std::byte> canonical =
      detail::canonicalize_protocol_json(document);
  std::string digest = cryptography::sha256_hex(canonical);
  return RunnerRequest(
      detail::require_string(field("contract_id"), "contract_id"),
      detail::require_string(field("request_id"), "request_id"),
      detail::require_string(field("verb"), "verb"),
      detail::require_string(field("output_directory"), "output_directory"),
      detail::parse_requested_execution(field("requested_execution")),
      detail::require_boolean(field("allow_substitution"),
                              "allow_substitution"),
      bytes_as_string(configuration_bytes),
      std::holds_alternative<detail::JsonObject>(configuration.storage),
      parse_inputs(field("inputs")), parse_outputs(field("expected_outputs")),
      std::move(canonical), std::move(digest));
}

namespace detail {

std::optional<JsonValue>
parse_canonical_engine_report(std::span<const std::byte> bytes,
                              std::string_view role) {
  auto document = parse_protocol_json(bytes);
  if (!std::ranges::equal(canonicalize_protocol_json(document), bytes)) {
    return std::nullopt;
  }
  const auto &report = require_object(document, role);
  constexpr std::array<std::string_view, 14> fields{
      "contract_id",
      "request_id",
      "request_sha256",
      "verb",
      "status",
      "exit_code",
      "requested_execution",
      "resolved_execution",
      "inputs",
      "outputs",
      "refusal",
      "error",
      "capabilities",
      "provenance",
  };
  require_exact_fields(report, fields, role);
  return document;
}

const JsonObject &
require_engine_report_provenance(const JsonObject &report,
                                 std::string_view report_role) {
  const auto &provenance =
      require_object(required(report, "provenance", report_role), "provenance");
  constexpr std::array<std::string_view, 5> fields{
      "snapshots",
      "train_steps",
      "selftest",
      "update_evidence",
      "source_state_configuration_sha256",
  };
  require_exact_fields(provenance, fields, "provenance");
  return provenance;
}

} // namespace detail

} // namespace kamerton::contracts::protocol

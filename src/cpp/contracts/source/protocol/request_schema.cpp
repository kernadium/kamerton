#include "kamerton/contracts/protocol/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <variant>

namespace kamerton::contracts::protocol::detail {
namespace {

[[nodiscard]] ProtocolError make_schema_error(std::string_view message) {
  return ProtocolError(ProtocolErrorCode::invalid_request_schema, message);
}

[[noreturn]] void schema_error(std::string_view message) {
  throw make_schema_error(message);
}

[[nodiscard]] bool is_artifact_tail(unsigned char value) noexcept {
  return (value >= 'a' && value <= 'z') || (value >= '0' && value <= '9') ||
         value == '_';
}

[[nodiscard]] bool is_canonical_decimal(std::string_view value) noexcept {
  return !value.empty() && (value == "0" || value.front() != '0') &&
         std::ranges::all_of(value, [](unsigned char character) {
           return character >= '0' && character <= '9';
         });
}

[[nodiscard]] bool is_media_token(std::string_view value) noexcept {
  const auto is_first = [](unsigned char character) {
    return (character >= 'a' && character <= 'z') ||
           (character >= '0' && character <= '9');
  };
  const auto is_tail = [&](unsigned char character) {
    return is_first(character) || character == '.' || character == '+' ||
           character == '-';
  };
  return !value.empty() &&
         is_first(static_cast<unsigned char>(value.front())) &&
         std::ranges::all_of(value, is_tail);
}

[[nodiscard]] bool valid_path_envelope(std::string_view value) noexcept {
  const bool bounded = !value.empty() && value.size() <= 4096U;
  const bool relative =
      bounded && value.front() != '/' && value.front() != '\\';
  const bool clean = !value.contains('\\') && !value.contains('\0');
  return relative && clean;
}

[[nodiscard]] bool valid_path_part(std::string_view value) noexcept {
  return !value.empty() && value != "." && value != "..";
}

[[nodiscard]] auto
validated_string_fields(const JsonValue &value,
                        std::span<const std::string_view> fields,
                        std::string_view role) {
  const auto &object = require_object(value, role);
  require_exact_fields(object, fields, role);
  return [object = &object, role](std::string_view name) {
    return require_string(required(*object, name, role), name);
  };
}

} // namespace

const JsonObject &require_object(const JsonValue &value,
                                 std::string_view role) {
  return configuration::detail::require_json_alternative<JsonObject>(
      value, [role] {
        return make_schema_error(std::string(role) + " must be an object");
      });
}

const JsonValue &required(const JsonObject &object, std::string_view field,
                          std::string_view role) {
  return configuration::detail::require_json_field(
      object, field, [role, field] {
        return make_schema_error(std::string(role) + " is missing field " +
                                 std::string(field));
      });
}

void require_exact_fields(const JsonObject &object,
                          std::span<const std::string_view> expected,
                          std::string_view role) {
  configuration::detail::require_json_field_set(
      object, expected,
      [role] {
        return make_schema_error(std::string(role) +
                                 " has an unknown or missing field");
      },
      [role](std::string_view name) {
        return make_schema_error(std::string(role) + " has unknown field " +
                                 std::string(name));
      });
}

const std::string &require_string(const JsonValue &value,
                                  std::string_view role) {
  return configuration::detail::require_json_alternative<std::string>(
      value, [role] {
        return make_schema_error(std::string(role) + " must be a string");
      });
}

bool require_boolean(const JsonValue &value, std::string_view role) {
  return configuration::detail::require_json_alternative<bool>(value, [role] {
    return make_schema_error(std::string(role) + " must be a boolean");
  });
}

CapabilityAnswer require_dtype_capability_answer(const JsonValue &value) {
  if (const auto *boolean = std::get_if<bool>(&value.storage)) {
    return capability_answer(*boolean);
  }
  const auto *text = std::get_if<std::string>(&value.storage);
  if (text != nullptr && *text == "not_claimed") {
    return CapabilityAnswer::not_claimed;
  }
  schema_error("dtype capability answer must be boolean or not_claimed");
}

JsonValue dtype_capability_answer_json(CapabilityAnswer value) {
  switch (value) {
  case CapabilityAnswer::proven_false:
    return {.storage = false};
  case CapabilityAnswer::proven_true:
    return {.storage = true};
  case CapabilityAnswer::not_claimed:
    return {.storage = std::string("not_claimed")};
  }
  schema_error("dtype capability answer is outside the closed denominator");
}

const JsonValue::Array &require_array(const JsonValue &value,
                                      std::string_view role) {
  return configuration::detail::require_json_alternative<JsonValue::Array>(
      value, [role] {
        return make_schema_error(std::string(role) + " must be an array");
      });
}

bool is_null(const JsonValue &value) noexcept {
  return std::holds_alternative<std::nullptr_t>(value.storage);
}

RequestedExecution parse_requested_execution(const JsonValue &value) {
  constexpr auto fields = std::to_array<std::string_view>({
      "engine_id",
      "backend_id",
      "provider_id",
      "configuration_id",
      "target_id",
      "device_id",
      "master_dtype",
      "compute_dtype",
      "accumulation_dtype",
      "storage_dtype",
      "materialization_permission",
  });
  const auto text =
      validated_string_fields(value, fields, "requested_execution");
  return RequestedExecution(
      configuration::ExecutionTarget{
          .engine_id = text("engine_id"),
          .backend_id = text("backend_id"),
          .provider_id = text("provider_id"),
          .configuration_id = text("configuration_id"),
          .target_id = text("target_id"),
          .device_id = text("device_id"),
      },
      RequestedDataTypes{
          .master = text("master_dtype"),
          .compute = text("compute_dtype"),
          .accumulation = text("accumulation_dtype"),
          .storage = text("storage_dtype"),
      },
      text("materialization_permission"));
}

ArtifactReference parse_artifact_reference(const JsonValue &value,
                                           std::string_view role) {
  constexpr std::array fields{
      std::string_view{"name"},       std::string_view{"contract_id"},
      std::string_view{"media_type"}, std::string_view{"path"},
      std::string_view{"byte_count"}, std::string_view{"sha256"},
  };
  const auto text = validated_string_fields(value, fields, role);
  return ArtifactReference(text("name"), text("contract_id"),
                           text("media_type"), text("path"), text("byte_count"),
                           text("sha256"));
}

OutputDeclaration parse_output_declaration(const JsonValue &value) {
  constexpr std::array fields{
      std::string_view{"name"},
      std::string_view{"contract_id"},
      std::string_view{"media_type"},
      std::string_view{"path"},
  };
  const auto text = validated_string_fields(value, fields, "expected output");
  return OutputDeclaration(text("name"), text("contract_id"),
                           text("media_type"), text("path"));
}

bool is_lower_sha256(std::string_view value) noexcept {
  return value.size() == 64U &&
         std::ranges::all_of(value, [](unsigned char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

bool is_artifact_name(std::string_view value) noexcept {
  return !value.empty() && value.size() <= 128U && value.front() >= 'a' &&
         value.front() <= 'z' &&
         std::ranges::all_of(value.substr(1U), is_artifact_tail);
}

bool is_ascii_protocol_identifier(std::string_view value) noexcept {
  const auto alphanumeric = [](char character) {
    return (character >= 'a' && character <= 'z') ||
           (character >= '0' && character <= '9');
  };
  return !value.empty() && alphanumeric(value.front()) &&
         std::ranges::all_of(value.substr(1U), [&](char character) {
           return alphanumeric(character) || character == '.' ||
                  character == '_' || character == '-';
         });
}

bool is_request_id(std::string_view value) noexcept {
  return value.size() <= 128U && is_ascii_protocol_identifier(value);
}

bool is_contract_id(std::string_view value) noexcept {
  if (!value.starts_with("kamerton:") || value.size() > 256U) {
    return false;
  }
  value.remove_prefix(std::string_view("kamerton:").size());
  const std::size_t separator = value.find(':');
  if (separator == std::string_view::npos ||
      value.find(':', separator + 1U) != std::string_view::npos) {
    return false;
  }
  const std::string_view version = value.substr(separator + 1U);
  const std::size_t point = version.find('.');
  return is_artifact_name(value.substr(0U, separator)) &&
         point != std::string_view::npos &&
         version.find('.', point + 1U) == std::string_view::npos &&
         is_canonical_decimal(version.substr(0U, point)) &&
         is_canonical_decimal(version.substr(point + 1U));
}

bool is_media_type(std::string_view value) noexcept {
  const std::size_t slash = value.find('/');
  return slash != std::string_view::npos && slash != 0U &&
         slash + 1U < value.size() && value.size() <= 128U &&
         value.find('/', slash + 1U) == std::string_view::npos &&
         is_media_token(value.substr(0U, slash)) &&
         is_media_token(value.substr(slash + 1U));
}

bool is_declared_path(std::string_view value) noexcept {
  if (!valid_path_envelope(value)) {
    return false;
  }
  std::size_t start = 0U;
  while (start < value.size()) {
    const std::size_t end = value.find('/', start);
    const std::string_view part = value.substr(start, end - start);
    if (!valid_path_part(part)) {
      return false;
    }
    start = end == std::string_view::npos ? value.size() : end + 1U;
  }
  return true;
}

bool is_canonical_positive_u64(std::string_view value) noexcept {
  if (value.empty() || value.front() == '0') {
    return false;
  }
  std::uint64_t parsed = 0U;
  const char *const value_end = value.end();
  const auto [end, error] = std::from_chars(value.begin(), value_end, parsed);
  return error == std::errc{} && end == value_end;
}

} // namespace kamerton::contracts::protocol::detail

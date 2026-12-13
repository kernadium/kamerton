#include "kamerton/configuration/initialization.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <utility>

#include "configuration_internal.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::configuration {
namespace {

constexpr std::string_view tensorpack_contract = "kamerton:tensorpack:1.0";
constexpr std::string_view tensorpack_media =
    "application/vnd.kamerton.tensorpack.v1";

[[noreturn]] void refuse(std::string_view reason) {
  throw ConfigurationError("initialization_record " + std::string(reason));
}

[[nodiscard]] bool valid_digest(std::string_view digest) {
  return cryptography::is_lowercase_sha256(digest);
}

[[nodiscard]] std::string quoted(std::string_view value) {
  return detail::escaped_json_string(value);
}

[[nodiscard]] std::string
reference_json(const InitializationTensorReference &reference) {
  return "{\"byte_count\":\"" + std::to_string(reference.byte_count()) +
         "\",\"contract_id\":" + quoted(tensorpack_contract) +
         ",\"media_type\":" + quoted(tensorpack_media) +
         ",\"name\":" + quoted(reference.name()) +
         ",\"path\":" + quoted(reference.path()) +
         ",\"sha256\":" + quoted(reference.sha256()) + "}";
}

[[nodiscard]] const detail::JsonObject &
object(const detail::JsonValue &value,
       std::span<const std::string_view> names) {
  const auto *record = std::get_if<detail::JsonObject>(&value.storage);
  if (record == nullptr || !std::ranges::equal(record->names, names)) {
    refuse("has unknown or missing fields");
  }
  return *record;
}

[[nodiscard]] const std::string &text(const detail::JsonObject &record,
                                      std::size_t index) {
  const auto *value = std::get_if<std::string>(&record.values[index].storage);
  if (value == nullptr) {
    refuse("requires exact string fields");
  }
  return *value;
}

[[nodiscard]] InitializationTensorReference
reference(const detail::JsonValue &value, InitializationTensorRole role) {
  constexpr std::array<std::string_view, 6U> names{
      // LLVM 23 alternately adds/removes this comma after formatting.
      // Owner: CPP shared.
      // NOLINTNEXTLINE(readability-trailing-comma)
      "byte_count", "contract_id", "media_type", "name", "path", "sha256"};
  const auto &record = object(value, names);
  const auto &count_text = text(record, 0U);
  std::uint64_t count = 0U;
  const std::string_view count_view(count_text);
  const auto [end, error] =
      std::from_chars(count_view.begin(), count_view.end(), count);
  if (error != std::errc{} || end != count_view.end() ||
      count_text != std::to_string(count)) {
    refuse("has noncanonical byte_count");
  }
  InitializationTensorReference result(role, text(record, 4U), count,
                                       text(record, 5U));
  if (text(record, 1U) != tensorpack_contract ||
      text(record, 2U) != tensorpack_media ||
      text(record, 3U) != result.name()) {
    refuse("has an invalid tensor reference role or identity");
  }
  return result;
}

[[nodiscard]] std::uint64_t seed(const std::string &value) {
  if (value.size() != 18U || !value.starts_with("0x") ||
      !std::ranges::all_of(std::string_view(value).substr(2U),
                           [](char character) {
                             return (character >= '0' && character <= '9') ||
                                    (character >= 'a' && character <= 'f');
                           })) {
    refuse("has an invalid parameter_seed");
  }
  std::uint64_t result = 0U;
  const auto digits = std::string_view(value).substr(2U);
  const auto [end, error] =
      std::from_chars(digits.begin(), digits.end(), result, 16);
  if (error != std::errc{} || end != digits.end()) {
    refuse("parameter_seed overflows");
  }
  return result;
}

void require_versions(const detail::JsonValue &value,
                      VersionCategory category) {
  const auto expected_json =
      record_version_map_json(SemanticRecord::initialization, category);
  const auto expected_document =
      detail::parse_canonical_document(std::as_bytes(std::span(expected_json)));
  const auto &expected =
      std::get<detail::JsonObject>(expected_document.storage);
  const auto *observed = std::get_if<detail::JsonObject>(&value.storage);
  if (observed == nullptr || observed->names != expected.names) {
    refuse("semantic version map keys changed");
  }
  for (std::size_t index = 0U; index < expected.names.size(); ++index) {
    if (text(*observed, index) != text(expected, index)) {
      refuse("semantic version changed");
    }
  }
}

} // namespace

InitializationTensorReference::InitializationTensorReference(
    InitializationTensorRole role, std::string path, std::uint64_t byte_count,
    std::string sha256)
    : role_(role), path_(std::move(path)), byte_count_(byte_count),
      sha256_(std::move(sha256)) {
  if ((role != InitializationTensorRole::parameters &&
       role != InitializationTensorRole::optimizer_state) ||
      path_.empty() || path_.contains('\0') || byte_count == 0U ||
      !valid_digest(sha256_)) {
    refuse("has an invalid TensorPack reference");
  }
  detail::validate_strict_utf8(path_);
}

std::string_view InitializationTensorReference::name() const noexcept {
  return role_ == InitializationTensorRole::parameters
             ? "initial_parameters"
             : "initial_optimizer_state_tensorpack";
}

AuthenticatedInitializationRecord::AuthenticatedInitializationRecord(
    std::string model_sha256, std::uint64_t parameter_seed,
    InitializationTensorReference parameters, std::string parameter_generation,
    std::optional<InitializationTensorReference> initial_state)
    : model_sha256_(std::move(model_sha256)), parameter_seed_(parameter_seed),
      parameters_(std::move(parameters)),
      parameter_generation_(std::move(parameter_generation)),
      initial_state_(std::move(initial_state)) {
  if (!valid_digest(model_sha256_) || !valid_digest(parameter_generation_) ||
      parameters_.role() != InitializationTensorRole::parameters ||
      (initial_state_.has_value() &&
       initial_state_->role() != InitializationTensorRole::optimizer_state)) {
    refuse("has an invalid lineage identity or reference role");
  }
  std::string value = "{\"contract_id\":" + quoted(contract_id) +
                      ",\"file_format_versions\":" +
                      record_version_map_json(SemanticRecord::initialization,
                                              VersionCategory::file_format) +
                      ",\"initial_state_tensorpack_or_null\":";
  value +=
      initial_state_.has_value() ? reference_json(*initial_state_) : "null";
  value +=
      ",\"initializer_algorithm_id\":" + quoted(initialization_semantics_id()) +
      ",\"model_sha256\":" + quoted(model_sha256_);
  value += ",\"parameter_generation_id\":" + quoted(parameter_generation_);
  value += ",\"parameter_seed\":" + quoted(parameter_seed_identity());
  value += ",\"parameter_tensorpack\":" + reference_json(parameters_);
  value += ",\"protocol_versions\":" +
           record_version_map_json(SemanticRecord::initialization,
                                   VersionCategory::protocol);
  value += ",\"spec_versions\":" +
           record_version_map_json(SemanticRecord::initialization,
                                   VersionCategory::spec) +
           "}";
  bytes_ = ascii_bytes(value);
  sha256_ = cryptography::sha256_hex(bytes_);
}

std::string format_parameter_seed(std::uint64_t parameter_seed) {
  constexpr std::string_view hexadecimal = "0123456789abcdef";
  std::string value = "0x";
  for (unsigned int digit = 16U; digit > 0U; --digit) {
    value.push_back(
        hexadecimal[(parameter_seed >> ((digit - 1U) * 4U)) & 0xfU]);
  }
  return value;
}

std::vector<std::byte> ascii_bytes(std::string_view text) {
  std::vector<std::byte> bytes;
  bytes.reserve(text.size());
  for (const char character : text) {
    bytes.push_back(
        static_cast<std::byte>(static_cast<unsigned char>(character)));
  }
  return bytes;
}

std::string AuthenticatedInitializationRecord::parameter_seed_identity() const {
  return format_parameter_seed(parameter_seed_);
}

AuthenticatedInitializationRecord make_initialization_record(
    const ModelConfiguration &model,
    const AuthenticatedInitializationInput &initialization,
    InitializationTensorReference parameters, std::string parameter_generation,
    std::optional<InitializationTensorReference> initial_state) {
  return AuthenticatedInitializationRecord(
      model_sha256(model), initialization.parameter_seed(),
      std::move(parameters), std::move(parameter_generation),
      std::move(initial_state));
}

AuthenticatedInitializationRecord
parse_initialization_record(std::span<const std::byte> bytes,
                            std::uint64_t expected_byte_count,
                            std::string_view expected_sha256) {
  if (bytes.empty() || bytes.size() != expected_byte_count ||
      !valid_digest(expected_sha256)) {
    refuse("did not authenticate");
  }
  const std::vector<std::byte> snapshot(bytes.begin(), bytes.end());
  if (cryptography::sha256_hex(snapshot) != expected_sha256) {
    refuse("did not authenticate");
  }
  const auto document = detail::parse_canonical_document(snapshot);
  constexpr std::array<std::string_view, 10U> names{
      "contract_id",
      "file_format_versions",
      "initial_state_tensorpack_or_null",
      "initializer_algorithm_id",
      "model_sha256",
      "parameter_generation_id",
      "parameter_seed",
      "parameter_tensorpack",
      "protocol_versions",
      "spec_versions",
  };
  const auto &record = object(document, names);
  if (text(record, 0U) != AuthenticatedInitializationRecord::contract_id ||
      text(record, 3U) != initialization_semantics_id()) {
    refuse("contract or initializer identity changed");
  }
  require_versions(record.values[1U], VersionCategory::file_format);
  require_versions(record.values[8U], VersionCategory::protocol);
  require_versions(record.values[9U], VersionCategory::spec);
  std::optional<InitializationTensorReference> initial_state;
  if (!std::holds_alternative<std::nullptr_t>(record.values[2U].storage)) {
    initial_state =
        reference(record.values[2U], InitializationTensorRole::optimizer_state);
  }
  AuthenticatedInitializationRecord result(
      text(record, 4U), seed(text(record, 6U)),
      reference(record.values[7U], InitializationTensorRole::parameters),
      text(record, 5U), std::move(initial_state));
  if (result.canonical_bytes() != snapshot) {
    refuse("bytes are not canonical");
  }
  return result;
}

AuthenticatedInitializationInput initialization_input_from_record(
    const AuthenticatedInitializationRecord &record) {
  const auto bytes =
      detail::serialize_initialization_input(record.parameter_seed());
  return parse_initialization_input(bytes, bytes.size(),
                                    cryptography::sha256_hex(bytes));
}

} // namespace kamerton::configuration

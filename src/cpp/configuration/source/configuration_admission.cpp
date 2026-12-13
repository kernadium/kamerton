#include "configuration_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::configuration {
namespace {

void validate_identity_claim(std::span<const std::byte> bytes,
                             std::uint64_t expected_byte_count,
                             std::string_view expected_sha256) {
  if (!cryptography::is_lowercase_sha256(expected_sha256)) {
    throw ConfigurationError("expected_sha256 must be lowercase SHA-256");
  }
  if (bytes.size() > std::numeric_limits<std::uint64_t>::max() ||
      static_cast<std::uint64_t>(bytes.size()) != expected_byte_count) {
    throw ConfigurationError("configuration byte count mismatch");
  }
}

[[nodiscard]] std::string
authenticate_snapshot(std::span<const std::byte> snapshot,
                      std::string_view expected_sha256) {
  std::string observed_sha256 = detail::configuration_sha256(snapshot);
  if (!cryptography::constant_time_equal(observed_sha256, expected_sha256)) {
    throw ConfigurationError("configuration SHA-256 mismatch");
  }
  return observed_sha256;
}

} // namespace

ParsedConfiguration::ParsedConfiguration(std::vector<std::byte> canonical_bytes,
                                         std::string configuration_sha256)
    : canonical_bytes_(std::move(canonical_bytes)),
      configuration_sha256_(std::move(configuration_sha256)) {}

AdmittedConfiguration::AdmittedConfiguration(
    ConfigurationRecord record, std::vector<std::byte> canonical_bytes,
    std::string configuration_sha256)
    : record_(std::move(record)), canonical_bytes_(std::move(canonical_bytes)),
      configuration_sha256_(std::move(configuration_sha256)) {}

ParsedConfiguration parse_configuration(std::span<const std::byte> bytes,
                                        std::uint64_t expected_byte_count,
                                        std::string_view expected_sha256) {
  validate_identity_claim(bytes, expected_byte_count, expected_sha256);
  std::vector<std::byte> snapshot(bytes.begin(), bytes.end());
  std::string observed_sha256 =
      authenticate_snapshot(snapshot, expected_sha256);
  static_cast<void>(detail::parse_configuration_document(snapshot));
  return ParsedConfiguration(std::move(snapshot), std::move(observed_sha256));
}

AdmittedConfiguration
validate_configuration(ParsedConfiguration parsed_configuration) {
  const detail::JsonValue document = detail::parse_configuration_document(
      parsed_configuration.canonical_bytes_);
  ConfigurationRecord record =
      detail::validate_configuration_document(document);
  if (detail::serialize_configuration(record) !=
      parsed_configuration.canonical_bytes_) {
    throw ConfigurationError(
        "configuration typed values do not reproduce authenticated bytes");
  }
  return AdmittedConfiguration(
      std::move(record), std::move(parsed_configuration.canonical_bytes_),
      std::move(parsed_configuration.configuration_sha256_));
}

std::vector<std::byte>
serialize_configuration(const AdmittedConfiguration &configuration) {
  std::vector<std::byte> serialized =
      detail::serialize_configuration(configuration.record_);
  if (serialized != configuration.canonical_bytes_) {
    throw ConfigurationError(
        "configuration typed values no longer reproduce authenticated bytes");
  }
  return serialized;
}

std::string model_sha256(const ModelConfiguration &model) {
  return detail::configuration_sha256(
      detail::serialize_model_projection(model));
}

AuthenticatedInitializationInput
parse_initialization_input(std::span<const std::byte> bytes,
                           std::uint64_t expected_byte_count,
                           std::string_view expected_sha256) {
  validate_identity_claim(bytes, expected_byte_count, expected_sha256);
  const std::vector<std::byte> snapshot(bytes.begin(), bytes.end());
  auto digest = authenticate_snapshot(snapshot, expected_sha256);
  const auto document = detail::parse_canonical_document(snapshot);
  const auto seed = detail::validate_initialization_input_document(document);
  if (detail::serialize_initialization_input(seed) != snapshot) {
    throw ConfigurationError("initialization_input is not canonical");
  }
  return AuthenticatedInitializationInput(seed, std::move(digest));
}

} // namespace kamerton::configuration

namespace kamerton::configuration::detail {

std::string configuration_sha256(std::span<const std::byte> bytes) {
  return ::kamerton::cryptography::sha256_hex(bytes);
}

} // namespace kamerton::configuration::detail

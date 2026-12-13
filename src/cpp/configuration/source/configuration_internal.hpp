#pragma once

#include "kamerton/configuration/detail/json.hpp"

namespace kamerton::configuration::detail {

[[nodiscard]] JsonValue
parse_configuration_document(std::span<const std::byte> bytes);
[[nodiscard]] ConfigurationRecord
validate_configuration_document(const JsonValue &document);
[[nodiscard]] std::uint64_t
validate_initialization_input_document(const JsonValue &document);
[[nodiscard]] std::vector<std::byte>
serialize_initialization_input(std::uint64_t seed);
[[nodiscard]] std::vector<std::byte>
serialize_model_projection(const ModelConfiguration &model);
[[nodiscard]] std::vector<std::byte>
serialize_configuration(const ConfigurationRecord &record);
[[nodiscard]] std::string
configuration_sha256(std::span<const std::byte> bytes);

} // namespace kamerton::configuration::detail

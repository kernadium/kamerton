#include "kamerton/configuration/semantic_versions.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string_view>

#include "kamerton/configuration/detail/json.hpp"
#include "semantic_versions_build.hpp"

namespace kamerton::configuration {
namespace {
using detail::JsonObject;

const JsonObject &neutral_versions() {
  static const auto document = detail::parse_canonical_document(
      std::as_bytes(std::span(detail::neutral_semantic_versions)));
  return std::get<JsonObject>(document.storage);
}

const detail::JsonValue &member(const JsonObject &object,
                                std::string_view name) {
  const auto found = std::ranges::find(object.names, name);
  if (found == object.names.end()) {
    throw ConfigurationError("source-owned semantic meaning is missing");
  }
  return object.values[static_cast<std::size_t>(found - object.names.begin())];
}

const JsonObject &category_values(VersionCategory category) {
  std::string_view name;
  switch (category) {
  case VersionCategory::file_format:
    name = "file_format_versions";
    break;
  case VersionCategory::protocol:
    name = "protocol_versions";
    break;
  case VersionCategory::spec:
    name = "spec_versions";
    break;
  }
  return std::get<JsonObject>(member(neutral_versions(), name).storage);
}

std::string semantic_value(VersionCategory category, std::string_view key) {
  const auto &value = member(category_values(category), key);
  const auto *text = std::get_if<std::string>(&value.storage);
  if (text == nullptr || !is_semantic_version(*text) ||
      !std::ranges::all_of(*text, [](char item) {
        return (item >= 'a' && item <= 'z') || (item >= 'A' && item <= 'Z') ||
               (item >= '0' && item <= '9') || item == '_' || item == '-' ||
               item == ':' || item == '.' || item == '/';
      })) {
    throw ConfigurationError("source-owned semantic identity is invalid");
  }
  return *text;
}

std::span<const std::string_view> record_keys(SemanticRecord record,
                                              VersionCategory category) {
  static constexpr std::array<std::string_view, 3U> init_formats{
      "configuration",
      "initialization_record",
      "tensorpack",
  };
  static constexpr std::array<std::string_view, 8U> reset_formats{
      "configuration",      "initialization_record",
      "neuron_reset_event", "neuron_reset_generation_ledger",
      "optimizer_fp32",     "optimizer_q8",
      "optimizer_state",    "tensorpack",
  };
  static constexpr std::array<std::string_view, 1U> protocols{"engine"};
  static constexpr std::array<std::string_view, 3U> init_specs{
      "graph",
      "initialization",
      "parameter_roles",
  };
  static constexpr std::array<std::string_view, 6U> reset_specs{
      "graph",         "initialization",  "neuron_reset_prng",
      "optimizer_age", "parameter_roles", "update_cohorts",
  };
  switch (category) {
  case VersionCategory::file_format:
    return record == SemanticRecord::initialization
               ? std::span<const std::string_view>(init_formats)
               : std::span<const std::string_view>(reset_formats);
  case VersionCategory::protocol:
    return protocols;
  case VersionCategory::spec:
    return record == SemanticRecord::initialization
               ? std::span<const std::string_view>(init_specs)
               : std::span<const std::string_view>(reset_specs);
  }
  throw ConfigurationError("semantic version category is invalid");
}
} // namespace

bool is_semantic_version(std::string_view value) {
  const auto decimal = [](char digit) { return digit >= '0' && digit <= '9'; };
  const auto hex = [&](char digit) {
    return decimal(digit) || (digit >= 'a' && digit <= 'f');
  };
  return !value.empty() &&
         std::ranges::all_of(
             value, [](char item) { return item >= '!' && item <= '~'; }) &&
         !std::ranges::all_of(value, decimal) &&
         ((value.size() != 40U && value.size() != 64U) ||
          !std::ranges::all_of(value, hex));
}

std::string record_version_map_json(SemanticRecord record,
                                    VersionCategory category) {
  std::string output = "{";
  for (const auto key : record_keys(record, category)) {
    if (output.size() != 1U) {
      output += ',';
    }
    output += '"';
    output += key;
    output += "\":\"" + semantic_value(category, key) + '"';
  }
  return output + '}';
}

std::string initialization_semantics_id() {
  return semantic_value(VersionCategory::spec, "initialization");
}

std::string optimizer_reset_prng_semantics_id() {
  return semantic_value(VersionCategory::spec, "neuron_reset_prng");
}
} // namespace kamerton::configuration

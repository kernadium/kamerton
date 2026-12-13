#include "kamerton/contracts/protocol/consumed_versions.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <string_view>
#include <utility>

#include "consumed_versions_build.hpp"
#include "kamerton/configuration/semantic_versions.hpp"

namespace kamerton::contracts::protocol::detail {
namespace {
constexpr std::string_view generation_role = "selftest generation identity";

[[noreturn]] void invalid_generation() {
  throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                      "Selftest generation metadata is invalid. Reproducible "
                      "regeneration needs canonical generator/input "
                      "names and compatible consumed meanings. Correct the "
                      "current fields and sorted relative filenames; "
                      "do not restore static fingerprints, unknown fields or "
                      "compatibility aliases. This input-format "
                      "invariant is non-waivable.");
}

const std::string &generation_text(const JsonObject &object,
                                   std::string_view name) {
  return require_string(required(object, name, generation_role),
                        generation_role);
}

} // namespace

void require_source_input_files(const JsonValue &value) {
  const auto &inputs = require_array(value, generation_role);
  if (inputs.empty()) {
    invalid_generation();
  }
  std::string previous;
  for (const auto &entry : inputs) {
    const auto &path = require_string(entry, generation_role);
    if (path.empty() || path <= previous || path.contains('\\') ||
        path.contains('\0')) {
      invalid_generation();
    }
    std::size_t start = 0U;
    while (start <= path.size()) {
      const auto end = path.find('/', start);
      const auto part = path.substr(start, end - start);
      if (part.empty() || part == "." || part == "..") {
        invalid_generation();
      }
      if (end == std::string::npos) {
        break;
      }
      start = end + 1U;
    }
    previous = path;
  }
}

JsonObject consumed_versions() {
  const auto bytes = std::as_bytes(std::span(consumed_version_declaration));
  auto declaration = parse_protocol_json(bytes);
  return std::get<JsonObject>(std::move(declaration.storage));
}

bool consumed_versions_match(const JsonObject &record) {
  const auto expected = consumed_versions();
  const auto known_document =
      parse_protocol_json(std::as_bytes(std::span(known_version_keys)));
  const auto &known = require_object(known_document, "known semantic keys");
  for (const std::string_view field :
       {"spec_versions", "file_format_versions", "protocol_versions"}) {
    const auto &observed = require_object(required(record, field, "versions"),
                                          "consumed versions");
    const auto &accepted =
        require_object(required(expected, field, "versions"), "used versions");
    const auto &names =
        require_array(required(known, field, "known keys"), "known keys");
    for (std::size_t index = 0; index < observed.names.size(); ++index) {
      if (!std::ranges::any_of(names,
                               [&](const auto &name) {
                                 return require_string(name, "known meaning") ==
                                        observed.names[index];
                               }) ||
          !configuration::is_semantic_version(
              require_string(observed.values[index], "semantic version"))) {
        return false;
      }
    }
    for (std::size_t index = 0; index < accepted.names.size(); ++index) {
      const auto found =
          std::ranges::find(observed.names, accepted.names[index]);
      if (found == observed.names.end() ||
          canonicalize_protocol_json(observed.values[static_cast<std::size_t>(
              found - observed.names.begin())]) !=
              canonicalize_protocol_json(accepted.values[index])) {
        return false;
      }
    }
  }
  return true;
}

void require_generation_identity(const JsonValue &value) {
  const auto &generation = require_object(value, generation_role);
  constexpr auto fields = std::to_array<std::string_view>({
      "canonical_numerics_id",
      "generator_id",
      "input_files",
      "spec_versions",
      "file_format_versions",
      "protocol_versions",
  });
  require_exact_fields(generation, fields, generation_role);
  if (!consumed_versions_match(generation)) {
    invalid_generation();
  }
  for (const std::string_view name :
       {"generator_id", "canonical_numerics_id"}) {
    if (!is_ascii_protocol_identifier(generation_text(generation, name))) {
      invalid_generation();
    }
  }
  require_source_input_files(
      required(generation, "input_files", generation_role));
}

} // namespace kamerton::contracts::protocol::detail

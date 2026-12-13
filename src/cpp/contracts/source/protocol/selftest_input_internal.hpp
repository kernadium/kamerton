#pragma once

#include <algorithm>
#include <array>
#include <set>
#include <utility>

#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::contracts::protocol::selftest_input_internal {
namespace wire = detail;
inline constexpr std::string_view role = "retained route selftest input";

[[noreturn]] inline void invalid() {
  throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                      "retained route selftest input is invalid");
}

inline const std::string &text(const wire::JsonObject &object,
                               std::string_view field) {
  return wire::require_string(wire::required(object, field, role), role);
}

inline wire::JsonValue authenticated_json(std::span<const std::byte> bytes,
                                          const ArtifactReference &selected) {
  if (selected.byte_count() != std::to_string(bytes.size()) ||
      selected.media_type() != "application/json" ||
      cryptography::sha256_hex(bytes) != selected.sha256()) {
    invalid();
  }
  auto value = wire::parse_protocol_json(bytes);
  if (!std::ranges::equal(wire::canonicalize_protocol_json(value), bytes) ||
      text(wire::require_object(value, role), "contract_id") !=
          selected.contract_id()) {
    invalid();
  }
  return value;
}

inline ArtifactReference reference(const wire::JsonValue &value) {
  const auto &object = wire::require_object(value, role);
  constexpr std::array fields{
      std::string_view{"role"},       std::string_view{"contract_id"},
      std::string_view{"media_type"}, std::string_view{"path"},
      std::string_view{"byte_count"}, std::string_view{"sha256"},
      std::string_view{"provenance"},
  };
  wire::require_exact_fields(object, fields, role);
  const auto &digest = text(object, "sha256");
  if (!wire::is_lower_sha256(digest) ||
      !wire::is_canonical_positive_u64(text(object, "byte_count")) ||
      text(object, "path") !=
          "objects/sha256/" + digest.substr(0U, 2U) + "/" + digest) {
    invalid();
  }
  const auto &provenance =
      wire::require_object(wire::required(object, "provenance", role), role);
  constexpr std::array provenance_fields{
      std::string_view{"producer_id"},
      std::string_view{"input_files"},
      std::string_view{"input_sha256"},
  };
  wire::require_exact_fields(provenance, provenance_fields, role);
  if (!wire::is_artifact_name(text(provenance, "producer_id"))) {
    invalid();
  }
  wire::require_source_input_files(
      wire::required(provenance, "input_files", role));
  std::string previous;
  for (const auto &input : wire::require_array(
           wire::required(provenance, "input_sha256", role), role)) {
    const auto &identity = wire::require_string(input, role);
    if (!wire::is_lower_sha256(identity) || identity <= previous) {
      invalid();
    }
    previous = identity;
  }
  return {text(object, "role"),       text(object, "contract_id"),
          text(object, "media_type"), text(object, "path"),
          text(object, "byte_count"), digest};
}

// Admission names role, contract and media in the existing wire order. Owner:
// Owner: CPP shared. NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline ArtifactReference source(const wire::JsonValue::Array &artifacts,
                                std::string_view selected_role,
                                std::string_view contract,
                                std::string_view media) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (const auto &value : artifacts) {
    auto result = reference(value);
    if (result.name() == selected_role) {
      if (result.contract_id() != contract || result.media_type() != media) {
        invalid();
      }
      return result;
    }
  }
  invalid();
}

inline ArtifactReference case_manifest_reference(const wire::JsonValue &value) {
  auto manifest = reference(value);
  if (manifest.name() != "case_manifest" ||
      manifest.contract_id() != "kamerton:case_manifest:1.0" ||
      manifest.media_type() != "application/json") {
    invalid();
  }
  return manifest;
}

inline wire::JsonValue authenticated_template(std::span<const std::byte> bytes,
                                              const ArtifactReference &selected,
                                              std::string_view fixture_id) {
  if (selected.contract_id() != engine_protocol_contract_id) {
    invalid();
  }
  auto document = authenticated_json(bytes, selected);
  constexpr auto fields = std::to_array<std::string_view>(
      {"contract_id", "fixture_id", "numeric_mode", "source_case_manifests"});
  const auto &object = wire::require_exact_object(document, fields, role);
  if (text(object, "fixture_id") != fixture_id ||
      (text(object, "numeric_mode") != "fp32" &&
       text(object, "numeric_mode") != "bf16")) {
    invalid();
  }
  return document;
}

inline void require_case_manifest_fields(const wire::JsonObject &object) {
  constexpr auto fields = std::to_array<std::string_view>({
      "artifact_set_kind",
      "artifacts",
      "case_id",
      "comparison_sites",
      "contract_id",
      "generation_identity",
      "golden_status",
      "numeric_mode",
      "roster_id",
      "variant_id",
  });
  wire::require_exact_fields(object, fields, role);
  wire::require_generation_identity(
      wire::required(object, "generation_identity", role));
}

inline const wire::JsonValue::Array &
unique_artifacts(const wire::JsonObject &object) {
  const auto &artifacts =
      wire::require_array(wire::required(object, "artifacts", role), role);
  std::set<std::string> names;
  for (const auto &value : artifacts) {
    if (!names.insert(reference(value).name()).second) {
      invalid();
    }
  }
  return artifacts;
}

[[nodiscard]] inline bool
insert_nonempty_unique_case_id(std::set<std::string> &identities,
                               const std::string &case_id) {
  return !case_id.empty() && identities.insert(case_id).second;
}

template <std::size_t Count>
inline std::pair<std::string, std::array<ArtifactReference, Count>>
decode_selftest_template_manifests(std::span<const std::byte> bytes,
                                   const ArtifactReference &selected,
                                   std::string_view fixture_id) {
  const auto document = authenticated_template(bytes, selected, fixture_id);
  const auto &object = wire::require_object(document, role);
  const auto &manifests = wire::require_array(
      wire::required(object, "source_case_manifests", role), role);
  if (manifests.size() != Count) {
    invalid();
  }
  return [&]<std::size_t... Indices>(std::index_sequence<Indices...>) {
    std::array<ArtifactReference, Count> selected_manifests{
        case_manifest_reference(manifests[Indices])...};
    return std::pair{
        text(object, "numeric_mode"),
        std::move(selected_manifests),
    };
  }(std::make_index_sequence<Count>{});
}
} // namespace kamerton::contracts::protocol::selftest_input_internal

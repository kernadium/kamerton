#pragma once

#include "common_selftest_test_support.hpp"

namespace kamerton::current_golden_test_support {
namespace support = common_selftest_test_support;
namespace wire = contracts::protocol::detail;

inline artifacts::ArtifactPayload
read_reference(const std::filesystem::path &directory,
               const wire::JsonValue &value) {
  const auto &record = wire::require_object(value, "current golden reference");
  const contracts::protocol::ArtifactReference reference{
      support::text(record, "role"),       support::text(record, "contract_id"),
      support::text(record, "media_type"), support::text(record, "path"),
      support::text(record, "byte_count"), support::text(record, "sha256")};
  return support::read_payload(directory, reference);
}

inline artifacts::ArtifactPayload
case_manifest(const std::filesystem::path &repository,
              std::string_view roster_id, std::string_view numeric_mode) {
  const auto inventory = support::inventory_bytes(repository);
  const auto document = wire::parse_protocol_json(inventory);
  const auto &root = wire::require_object(document, "current inventory");
  const auto &retained = wire::require_object(
      wire::required(root, "retained_suite", "inventory"), "retained suite");
  const auto &locator = wire::require_object(
      wire::required(retained, "manifest", "suite"), "suite manifest");
  const auto &count = std::get<wire::JsonNumber>(
      wire::required(locator, "byte_count", "suite manifest").storage);
  const contracts::protocol::ArtifactReference identity{
      "suite_manifest",   "kamerton:suite_manifest:1.0",
      "application/json", support::text(locator, "path"),
      count.lexeme,       support::text(locator, "sha256")};
  const auto digest = identity.sha256();
  const auto relative = "objects/sha256/" + digest.substr(0, 2) + "/" + digest;
  if (identity.path() != support::text(retained, "root") + "/" + relative) {
    throw std::runtime_error(
        "Current golden suite locator differs from its logical CAS path.");
  }
  const auto directory = support::golden_directory(repository, inventory);
  const auto suite = artifacts::ArtifactPayload(
      identity, artifacts::read_bounded_file(
                    directory / relative,
                    support::artifact_byte_count(identity.byte_count())));
  const auto suite_document = wire::parse_protocol_json(suite.bytes());
  const auto &cases = wire::require_array(
      wire::required(wire::require_object(suite_document, "suite"), "cases",
                     "suite"),
      "cases");
  const wire::JsonValue *selected = nullptr;
  for (const auto &value : cases) {
    const auto &row = wire::require_object(value, "suite case");
    if (support::text(row, "roster_id") == roster_id &&
        support::text(row, "numeric_mode") == numeric_mode) {
      if (selected != nullptr) {
        throw std::runtime_error(
            "Current golden selector is ambiguous. Semantic selection must "
            "identify one case. Regenerate the suite; do not select the first "
            "match or restore a hash locator. This completeness invariant is "
            "non-waivable.");
      }
      selected = &wire::required(row, "manifest", "suite case");
    }
  }
  if (selected == nullptr) {
    throw std::runtime_error(
        "Current golden selector is absent. Tests must use declared scenarios. "
        "Correct the roster/mode and regenerate changed inputs; do not "
        "substitute another scenario or restore a hash locator. This "
        "completeness invariant is non-waivable.");
  }
  return read_reference(directory, *selected);
}

inline artifacts::ArtifactPayload
case_artifact(const std::filesystem::path &repository,
              const artifacts::ArtifactPayload &manifest,
              std::string_view role) {
  const auto document = wire::parse_protocol_json(manifest.bytes());
  const auto &members = wire::require_array(
      wire::required(wire::require_object(document, "case manifest"),
                     "artifacts", "case"),
      "case artifacts");
  const wire::JsonValue *selected = nullptr;
  for (const auto &value : members) {
    if (support::text(wire::require_object(value, "case artifact"), "role") ==
        role) {
      if (selected != nullptr) {
        throw std::runtime_error(
            "Current golden case repeats an artifact role. A role must select "
            "one payload. Regenerate the case; do not select the first match. "
            "This completeness invariant is non-waivable.");
      }
      selected = &value;
    }
  }
  if (selected == nullptr) {
    throw std::runtime_error(
        "Current golden case omits a required artifact role. A test cannot "
        "pass without its payload. Regenerate the case; do not skip the "
        "comparison. This completeness invariant is non-waivable.");
  }
  return read_reference(support::golden_directory(
                            repository, support::inventory_bytes(repository)),
                        *selected);
}
} // namespace kamerton::current_golden_test_support

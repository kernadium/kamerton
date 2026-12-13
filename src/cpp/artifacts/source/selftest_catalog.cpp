#include "kamerton/artifacts/selftest_catalog.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::artifacts {
namespace {
namespace wire = contracts::protocol::detail;

[[noreturn]] void invalid() {
  throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                      "selected selftest object is outside retained custody");
}

const std::string &text(const wire::JsonObject &record, std::string_view name) {
  return wire::require_string(wire::required(record, name, "selftest catalog"),
                              name);
}

ArtifactReference reference(const wire::JsonValue &value) {
  const auto &record = wire::require_object(value, "retained object");
  return {text(record, "role"),       text(record, "contract_id"),
          text(record, "media_type"), text(record, "path"),
          text(record, "byte_count"), text(record, "sha256")};
}

std::uint64_t byte_count(std::string_view value) {
  std::uint64_t result = 0U;
  const auto *end = std::to_address(value.end());
  const auto parsed =
      std::from_chars(std::to_address(value.begin()), end, result);
  if (!wire::is_canonical_positive_u64(value) || parsed.ec != std::errc{} ||
      parsed.ptr != end) {
    invalid();
  }
  return result;
}

bool same_object(const ArtifactReference &left,
                 const ArtifactReference &right) {
  return left.contract_id() == right.contract_id() &&
         left.media_type() == right.media_type() &&
         left.path() == right.path() &&
         left.byte_count() == right.byte_count() &&
         left.sha256() == right.sha256();
}

ArtifactPayload read(const std::filesystem::path &directory,
                     const ArtifactReference &selected) {
  // ArtifactPayload independently checks the complete count and digest. The
  // reader's generic publication failure is an input-custody failure here.
  try {
    return {selected, read_bounded_file(directory / selected.path(),
                                        byte_count(selected.byte_count()))};
  } catch (const ArtifactError &) {
    invalid();
  } catch (const std::filesystem::filesystem_error &) {
    invalid();
  }
}
} // namespace

ArtifactReference
selftest_inventory_reference(std::span<const std::byte> bytes) {
  return {"selftest_inventory",
          std::string(contracts::protocol::engine_protocol_contract_id),
          "application/json",
          "manifest.json",
          std::to_string(bytes.size()),
          cryptography::sha256_hex(bytes)};
}

ArtifactPayload read_selftest_inventory(const std::filesystem::path &path) {
  // Same finite metadata allocation cap as ordinary native control files.
  constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
  auto bytes = read_bounded_file(path, maximum_control_bytes);
  auto identity = selftest_inventory_reference(bytes);
  static_cast<void>(wire::declared_common_selftest_rows(bytes, identity));
  return {std::move(identity), std::move(bytes)};
}

std::string
authenticated_selftest_roster_sha256(const SelftestRosterInputs &inputs,
                                     ExpandSelftestRoster expand_roster,
                                     std::string_view mismatch_message) {
  const auto selected = selftest_inventory_reference(inputs.inventory);
  const auto expanded = expand_roster(inputs.inventory, selected);
  if (!std::ranges::equal(expanded, inputs.roster)) {
    throw std::runtime_error(std::string(mismatch_message));
  }
  return cryptography::sha256_hex(expanded);
}

std::string build_selftest_roster_sha256(std::string_view inventory_filename,
                                         ExpandSelftestRoster expand_roster) {
  const auto directory =
      std::filesystem::read_symlink("/proc/self/exe").parent_path();
  try {
    const auto inventory =
        read_selftest_inventory(directory / inventory_filename);
    const auto roster = expand_roster(inventory.bytes(), inventory.reference());
    return cryptography::sha256_hex(roster);
  } catch (const contracts::protocol::ProtocolError &error) {
    throw std::runtime_error(error.what());
  }
}

std::filesystem::path answer_directory(const std::filesystem::path &repository,
                                       std::string_view logical_root) {
  if (logical_root != "docs/evidence/goldens/v1" &&
      logical_root != "docs/evidence/goldens/tolerance-calibration") {
    invalid();
  }
  const char *configured = std::getenv("KAMERTON_ANSWERS_ROOT");
  const auto root = configured == nullptr
                        ? std::filesystem::canonical(repository)
                        : std::filesystem::path(configured);
  if (!root.is_absolute() || std::filesystem::canonical(root) != root) {
    invalid();
  }
  const auto directory = root / logical_root;
  if (!std::filesystem::is_directory(directory) ||
      std::filesystem::canonical(directory) != directory) {
    invalid();
  }
  return directory;
}

SelftestCatalog::SelftestCatalog(std::filesystem::path directory,
                                 std::filesystem::path member_directory,
                                 std::span<const std::byte> inventory,
                                 const ArtifactReference &selected_inventory)
    : directory_(std::move(directory)),
      member_directory_(std::move(member_directory)) {
  // Reuse the family codec's canonical bytes, inventory identity, ordered
  // object paths, unique digests and common declaration validation.
  static_cast<void>(
      wire::declared_common_selftest_rows(inventory, selected_inventory));
  const auto document = wire::parse_protocol_json(inventory);
  const auto &root = wire::require_object(document, "selftest inventory");
  for (const auto &value : wire::require_array(
           wire::required(root, "artifacts", "selftest inventory"),
           "objects")) {
    objects_.push_back(reference(value));
  }
}

ArtifactReference SelftestCatalog::object(std::string_view sha256,
                                          std::string name) const {
  const auto found = std::ranges::find_if(objects_, [&](const auto &candidate) {
    return candidate.sha256() == sha256;
  });
  if (found == objects_.end()) {
    invalid();
  }
  return {std::move(name), found->contract_id(), found->media_type(),
          found->path(),   found->byte_count(),  found->sha256()};
}

ArtifactPayload SelftestCatalog::load(const ArtifactReference &selected) const {
  const auto found = std::ranges::find_if(objects_, [&](const auto &candidate) {
    return same_object(candidate, selected);
  });
  if (found == objects_.end()) {
    invalid();
  }
  return read(directory_, selected);
}

ArtifactPayload
SelftestCatalog::load_member(const ArtifactReference &selected,
                             const ArtifactPayload &manifest) const {
  const auto &identity = manifest.reference();
  if (identity.contract_id() != "kamerton:case_manifest:1.0" ||
      identity.media_type() != "application/json" ||
      !std::ranges::any_of(objects_, [&](const auto &candidate) {
        return same_object(candidate, identity);
      })) {
    invalid();
  }
  const auto document = wire::parse_protocol_json(manifest.bytes());
  const auto &root = wire::require_object(document, "retained manifest");
  const auto &members = wire::require_array(
      wire::required(root, "artifacts", "retained manifest"), "members");
  if (!std::ranges::any_of(members, [&](const auto &value) {
        return reference(value) == selected;
      })) {
    invalid();
  }
  return read(member_directory_, selected);
}

} // namespace kamerton::artifacts

#pragma once

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/selftest_inventory.hpp"

namespace kamerton::artifacts {

/** Borrowed build declarations with explicit inventory and roster roles. */
struct SelftestRosterInputs final {
  std::span<const std::byte> inventory;
  std::span<const std::byte> roster;
};

using ExpandSelftestRoster =
    std::vector<std::byte> (*)(std::span<const std::byte> inventory_bytes,
                               const ArtifactReference &selected_inventory);

/** Authenticate build-owned selftest roster bytes against the engine's exact
 * route-expanded inventory and return the canonical roster SHA-256. */
[[nodiscard]] std::string
authenticated_selftest_roster_sha256(const SelftestRosterInputs &inputs,
                                     ExpandSelftestRoster expand_roster,
                                     std::string_view mismatch_message);

/** Resolve the running executable's sibling selftest inventory resource and
 * compute its canonical route-expanded roster SHA-256, converting malformed
 * build resources to std::runtime_error. */
[[nodiscard]] std::string
build_selftest_roster_sha256(std::string_view inventory_filename,
                             ExpandSelftestRoster expand_roster);

/** Runtime identity of current inventory bytes, not a compiled repository pin.
 */
[[nodiscard]] ArtifactReference
selftest_inventory_reference(std::span<const std::byte> bytes);

/** Read the current stable inventory under the ordinary control-file limit.
 * Inner artifacts retain their independently declared payload identities. */
[[nodiscard]] ArtifactPayload
read_selftest_inventory(const std::filesystem::path &path);

/** Locate current answer data without redirecting source registries or changing
 * logical CAS identities. Invalid explicit placement never falls back. */
[[nodiscard]] std::filesystem::path
answer_directory(const std::filesystem::path &repository,
                 std::string_view logical_root);

/** Build-owned retained sources. Inventory admission remains caller-owned;
 * this authenticates the selected inventory and every requested membership.
 * No observed engine output or mathematical execution enters this catalog. */
class SelftestCatalog final {
public:
  SelftestCatalog(std::filesystem::path directory,
                  std::filesystem::path member_directory,
                  std::span<const std::byte> inventory,
                  const ArtifactReference &selected_inventory);

  [[nodiscard]] ArtifactReference object(std::string_view sha256,
                                         std::string name) const;
  [[nodiscard]] ArtifactPayload load(const ArtifactReference &selected) const;
  [[nodiscard]] ArtifactPayload
  load_member(const ArtifactReference &selected,
              const ArtifactPayload &manifest) const;

private:
  std::filesystem::path directory_;
  std::filesystem::path member_directory_;
  std::vector<ArtifactReference> objects_;
};

} // namespace kamerton::artifacts

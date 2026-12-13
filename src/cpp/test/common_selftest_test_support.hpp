#pragma once

#include <charconv>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/artifacts/selftest_fixture.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "protocol_json_test_support.hpp"
#include "test_assertion_support.hpp"

namespace kamerton::common_selftest_test_support {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

inline std::vector<std::byte>
inventory_bytes(const std::filesystem::path &repository) {
  const auto resource = artifacts::read_selftest_inventory(
      repository / "tests/conformance/selftest-fixtures/manifest.json");
  return {resource.bytes().begin(), resource.bytes().end()};
}

struct Fixture final {
  artifacts::ArtifactPayload input;
  std::vector<std::byte> expected;
  std::vector<artifacts::ArtifactPayload> dependencies;
};

inline const std::string &text(const wire::JsonObject &object,
                               std::string_view field) {
  return wire::require_string(wire::required(object, field, "fixture"), field);
}

inline std::filesystem::path
golden_directory(const std::filesystem::path &repository,
                 std::span<const std::byte> inventory) {
  const auto document = wire::parse_protocol_json(inventory);
  const auto &root = wire::require_object(document, "inventory");
  const auto &retained =
      test::required_object(root, "retained_suite", "inventory");
  return artifacts::answer_directory(repository, text(retained, "root"));
}

inline std::uint64_t artifact_byte_count(std::string_view value) {
  std::uint64_t result = 0U;
  const auto *end = std::to_address(value.end());
  const auto parsed = std::from_chars(value.data(), end, result);
  if (!wire::is_canonical_positive_u64(value) || parsed.ec != std::errc{} ||
      parsed.ptr != end) {
    throw std::runtime_error("selected fixture byte count is invalid");
  }
  return result;
}

inline artifacts::ArtifactPayload
read_payload(const std::filesystem::path &directory,
             const protocol::ArtifactReference &reference) {
  return artifacts::ArtifactPayload(
      reference, artifacts::read_bounded_file(
                     directory / reference.path(),
                     artifact_byte_count(reference.byte_count())));
}

template <typename Operation>
inline auto with_open_catalog(const std::filesystem::path &repository,
                              Operation &&operation) {
  const auto directory = repository / "tests/conformance/selftest-fixtures";
  const auto bytes = inventory_bytes(repository);
  const auto goldens = golden_directory(repository, bytes);
  const auto selected_inventory =
      artifacts::selftest_inventory_reference(bytes);
  const artifacts::SelftestCatalog catalog{directory, goldens, bytes,
                                           selected_inventory};
  return operation(catalog, bytes, selected_inventory, goldens);
}

/** Loads every retained route-template fixture whose row has `purpose`
 * through the selected inventory's catalog, decodes its template with
 * `decode`, and returns `make(catalog, goldens, decoded, fixture)` for each
 * such row in inventory order. */
template <typename RouteFixture, typename Decode, typename Make>
std::vector<RouteFixture>
route_template_fixtures(const std::filesystem::path &repository,
                        std::string_view purpose, const Decode &decode,
                        const Make &make) {
  return with_open_catalog(repository, [&](const auto &catalog,
                                           const auto &bytes, const auto &,
                                           const auto &goldens) {
    const auto document = wire::parse_protocol_json(bytes);
    const auto &inventory = wire::require_object(document, "inventory");
    std::vector<RouteFixture> result;
    for (const auto &value :
         test::required_array(inventory, "route_templates", "inventory")) {
      const auto &record = wire::require_object(value, "route template");
      const auto &row = test::required_object(record, "row", "route template");
      if (text(row, "purpose") != purpose) {
        continue;
      }
      auto fixture = artifacts::load_selftest_fixture(
          catalog, wire::required(record, "row", "route template"));
      const auto decoded =
          decode(fixture.input.bytes(), fixture.input.reference());
      result.push_back(make(catalog, goldens, decoded, std::move(fixture)));
    }
    return result;
  });
}

inline std::vector<Fixture>
retained_fixtures(const std::filesystem::path &repository) {
  return with_open_catalog(
      repository,
      [&](const auto &catalog, const auto &bytes, const auto &, const auto &) {
        const auto document = wire::parse_protocol_json(bytes);
        const auto &inventory = wire::require_object(document, "inventory");
        std::vector<Fixture> result;
        for (const auto &value :
             test::required_array(inventory, "common_rows", "inventory")) {
          auto fixture = artifacts::load_selftest_fixture(catalog, value);
          result.push_back({std::move(fixture.input),
                            std::move(fixture.exact_expected),
                            std::move(fixture.dependencies)});
        }
        return result;
      });
}

template <typename Observation>
inline void
check_selftest_row_verdicts(const wire::JsonValue::Array &rows,
                            std::span<const Observation> observations,
                            std::size_t expected_member_count = 0U) {
  test::expect(rows.size() == observations.size(),
               "unexpected selftest row count");
  for (std::size_t index = 0U; index < rows.size(); ++index) {
    const auto &row = wire::require_object(rows[index], "selftest row");
    if (expected_member_count != 0U) {
      test::expect(row.names.size() == expected_member_count,
                   "unexpected selftest row width");
    }
    const bool exact = std::holds_alternative<std::vector<std::byte>>(
        observations[index].observation);
    test::expect(wire::require_string(wire::required(row, "verdict", "row"),
                                      "verdict") ==
                     (exact ? "passed" : "failed"),
                 "unexpected selftest verdict");
  }
}

[[nodiscard]] inline std::vector<std::byte>
with_trailing_space(std::span<const std::byte> source) {
  std::vector<std::byte> bytes(source.begin(), source.end());
  bytes.back() = std::byte{' '};
  return bytes;
}

} // namespace kamerton::common_selftest_test_support

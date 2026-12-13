#include "doctest/doctest.h"

#include "../../../../test/process_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "private_selftest_test_support.hpp"

namespace artifacts = kamerton::artifacts;
namespace protocol = kamerton::contracts::protocol;
namespace detail = kamerton::kokkos::runner::detail;
namespace support = kamerton::kokkos::runner::test_support;

namespace {
protocol::ArtifactReference
inventory_identity(std::span<const std::byte> bytes) {
  return artifacts::selftest_inventory_reference(bytes);
}

TEST_CASE("Should refuse changed retained bytes when a catalog member no "
          "longer matches its independent identity") {
  // Given: one retained input and an isolated filesystem custody directory.
  const auto inputs = support::private_selftest_inputs();
  const auto &input = inputs.fixtures.front().input;
  auto changed =
      std::vector<std::byte>(input.bytes().begin(), input.bytes().end());
  changed.front() ^= std::byte{1U};
  const auto directory =
      kamerton::test::process::case_directory("selftest-catalog-corruption");
  const auto destination = directory / input.reference().path();
  std::filesystem::create_directories(destination.parent_path());
  kamerton::test::process::write_fixture(destination, changed);
  const artifacts::SelftestCatalog corrupted{
      directory, "unused", inputs.inventory,
      inventory_identity(inputs.inventory)};
  // When: the file exists at the correct retained path but carries other bytes.
  try {
    static_cast<void>(corrupted.load(input.reference()));
    FAIL("changed retained input was admitted");
  } catch (const artifacts::ArtifactError &error) {
    // Then: exact SHA-256 authentication is an input failure, not a route
    // refusal.
    CHECK(error.code() == artifacts::ArtifactErrorCode::invalid_artifact);
  }
}

artifacts::SelftestCatalog catalog(std::span<const std::byte> inventory) {
  return {
      "tests/conformance/selftest-fixtures",
      kamerton::common_selftest_test_support::golden_directory(".", inventory),
      inventory, inventory_identity(inventory)};
}
} // namespace

TEST_CASE("Should load complete private custody when either selected route "
          "uses the production catalog") {
  // Given: both existing routes select the same authenticated full inventory.
  for (const auto mode : {"fp32", "bf16"}) {
    const auto inputs = support::private_selftest_inputs(mode);
    // When: production input-only closure loading supplies the coordinator.
    const auto bound =
        detail::private_selftest_callbacks()
            .driver(inputs.inventory, inputs.roster, inputs.execution)
            .bind(inputs.fixtures);
    // Then: six rows bind, with four independent exact expectations.
    CHECK(bound.size() == 6U);
    std::size_t exact_count = 0U;
    std::size_t graph_count = 0U;
    std::size_t optimizer_count = 0U;
    for (const auto &fixture : inputs.fixtures) {
      if (!fixture.exact_expected.empty()) {
        ++exact_count;
        CHECK(fixture.dependencies.size() <= 2U);
      } else if (fixture.input.reference().name() ==
                 "graph_case1a_forward_backward") {
        ++graph_count;
      } else if (fixture.input.reference().name() == "optimizer_apply_kat") {
        ++optimizer_count;
      }
    }
    CHECK(exact_count == 4U);
    CHECK(graph_count == 1U);
    CHECK(optimizer_count == 1U);
  }
}

TEST_CASE("Should refuse substituted catalog custody when inventory or an "
          "object identity changes") {
  // Given: independently retained bytes and their selected build identity.
  auto inputs = support::private_selftest_inputs();
  const auto retained = catalog(inputs.inventory);
  const auto &selected = inputs.fixtures.front().input.reference();
  // When: an unauthenticated digest, type, path or inventory is substituted.
  // Then: membership and identity refuse before engine execution.
  CHECK_THROWS_AS(
      static_cast<void>(retained.object(std::string(64U, '0'), "x")),
      artifacts::ArtifactError);
  const protocol::ArtifactReference wrong_media{
      selected.name(), selected.contract_id(), "application/octet-stream",
      selected.path(), selected.byte_count(),  selected.sha256()};
  CHECK_THROWS_AS(static_cast<void>(retained.load(wrong_media)),
                  artifacts::ArtifactError);
  const protocol::ArtifactReference wrong_path{
      selected.name(), selected.contract_id(), selected.media_type(),
      "objects/other", selected.byte_count(),  selected.sha256()};
  CHECK_THROWS_AS(static_cast<void>(retained.load(wrong_path)),
                  artifacts::ArtifactError);
  const auto selected_inventory =
      artifacts::selftest_inventory_reference(inputs.inventory);
  inputs.inventory.front() ^= std::byte{1U};
  CHECK_THROWS_AS(static_cast<void>(artifacts::SelftestCatalog(
                      "tests/conformance/selftest-fixtures", "unused",
                      inputs.inventory, selected_inventory)),
                  protocol::detail::SelftestInventoryError);
}

TEST_CASE("Should refuse foreign manifest members when the requested source "
          "is not in its authenticated closure") {
  // Given: a production-loaded graph manifest and its authenticated members.
  const auto inputs = support::private_selftest_inputs();
  const auto retained = catalog(inputs.inventory);
  const auto graph = std::ranges::find_if(inputs.fixtures, [](const auto &row) {
    return row.input.reference().name() == "graph_case1a_forward_backward";
  });
  REQUIRE(graph != inputs.fixtures.end());
  const auto &manifest = graph->dependencies.back();
  const auto &source = graph->dependencies.front().reference();
  // When: a correct payload is given an invented role or foreign owner.
  const protocol::ArtifactReference invented{
      "invented",    source.contract_id(), source.media_type(),
      source.path(), source.byte_count(),  source.sha256()};
  // Then: expected/observed lookalikes cannot become declared inputs.
  CHECK_THROWS_AS(static_cast<void>(retained.load_member(invented, manifest)),
                  artifacts::ArtifactError);
  CHECK_THROWS_AS(static_cast<void>(retained.load_member(
                      source, inputs.fixtures.front().input)),
                  artifacts::ArtifactError);
  CHECK(retained.load_member(source, manifest).reference() == source);
  const artifacts::SelftestCatalog unavailable{
      "tests/conformance/selftest-fixtures/absent", "unused", inputs.inventory,
      inventory_identity(inputs.inventory)};
  CHECK_THROWS_WITH_AS(
      static_cast<void>(unavailable.load(manifest.reference())),
      "selected selftest object is outside retained custody",
      artifacts::ArtifactError);
}

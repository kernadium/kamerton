#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "common_selftest_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/runner/selftest.hpp"

namespace {
namespace artifacts = kamerton::artifacts;
namespace wire = kamerton::contracts::protocol::detail;

struct Graph final {
  std::byte observed;
};
struct Optimizer final {
  std::byte observed;
};
class OwnerError final : public std::runtime_error {
public:
  explicit OwnerError(std::string_view reason)
      : std::runtime_error(std::string(reason)) {}
};
using Driver = kamerton::runner::SelftestDriver<Graph, Optimizer>;

std::vector<std::byte> bytes(std::string_view text) {
  std::vector<std::byte> result;
  for (const char character : text) {
    result.push_back(
        static_cast<std::byte>(static_cast<unsigned char>(character)));
  }
  return result;
}

artifacts::SelftestFixture fixture(std::byte input, bool exact) {
  std::vector<std::byte> payload{input};
  artifacts::ArtifactReference reference{
      "synthetic",
      "kamerton:test_input:1.0",
      "application/octet-stream",
      "input.bin",
      "1",
      kamerton::cryptography::sha256_hex(payload)};
  return {artifacts::ArtifactPayload(reference, payload),
          {},
          exact ? payload : std::vector<std::byte>{}};
}

struct Inputs final {
  std::vector<artifacts::SelftestFixture> fixtures{
      fixture(std::byte{1U}, true), fixture(std::byte{2U}, false),
      fixture(std::byte{3U}, false)};
  std::vector<std::byte> roster;

  Inputs() {
    std::string rows = "[";
    const auto append = [&](std::size_t index, std::string_view id,
                            std::string_view purpose, bool exact) {
      if (rows.size() > 1U) {
        rows += ',';
      }
      rows += "{\"fixture_id\":\"" + std::string(id) + "\",\"purpose\":\"" +
              std::string(purpose) + "\",\"input_sha256\":\"" +
              fixtures[index].input.reference().sha256() +
              "\",\"comparison\":{";
      rows += exact ? "\"kind\":\"exact_bytes\",\"expected_sha256\":\"" +
                          kamerton::cryptography::sha256_hex(
                              fixtures[index].exact_expected) +
                          "\""
                    : "\"kind\":\"numerical\",\"admitted_route\":{}";
      rows += "}}";
    };
    append(1U, "graph", "graph_case1a_forward_backward", false);
    append(0U, "exact", "common_unit_control", true);
    append(2U, "optimizer", "optimizer_apply_kat", false);
    roster = bytes(rows + ']');
  }
};

struct CaptureInputs final {
  const std::filesystem::path repository{
      KAMERTON_SHARED_RUNNER_TEST_REPOSITORY};
  const std::vector<std::byte> inventory =
      kamerton::common_selftest_test_support::inventory_bytes(repository);
  std::vector<std::byte> roster = wire::expand_selftest_inventory(
      inventory, artifacts::selftest_inventory_reference(inventory), {});
  const artifacts::SelftestCatalog catalog{
      repository / "tests/conformance/selftest-fixtures",
      kamerton::common_selftest_test_support::golden_directory(repository,
                                                               inventory),
      inventory, artifacts::selftest_inventory_reference(inventory)};
  std::vector<artifacts::SelftestFixture> fixtures;

  CaptureInputs() {
    for (const auto &selected :
         kamerton::common_selftest_test_support::retained_fixtures(
             repository)) {
      fixtures.push_back(
          {selected.input, selected.dependencies, selected.expected});
    }
  }
};

Driver::Callbacks callbacks() {
  return {
      .admission = {.authenticate =
                        [](const artifacts::SelftestRosterInputs &inputs) {
                          CHECK(inputs.inventory.empty());
                          CHECK_FALSE(inputs.roster.empty());
                          // Explicit synthetic admission, never engine
                          // evidence.
                          return kamerton::cryptography::sha256_hex(
                              inputs.roster);
                        },
                    .require_execution =
                        [](const wire::JsonValue &execution) {
                          static_cast<void>(
                              wire::require_object(execution, "unit route"));
                        },
                    .invalid_artifact =
                        [](std::string_view reason) {
                          throw OwnerError(reason);
                        }},
      .common =
          [](std::span<const std::byte> input,
             const artifacts::ArtifactReference &,
             std::span<const artifacts::ArtifactPayload>,
             const wire::JsonValue &) {
            return std::vector<std::byte>(input.begin(), input.end());
          },
      .graph = [](std::span<const std::byte> input,
                  const artifacts::ArtifactReference &,
                  std::span<const artifacts::ArtifactPayload>,
                  const wire::JsonValue &) { return Graph{input.front()}; },
      .optimizer =
          [](std::span<const std::byte> input,
             const artifacts::ArtifactReference &,
             std::span<const artifacts::ArtifactPayload>,
             const wire::JsonValue &) {
            return std::vector<Optimizer>{{input.front()}};
          },
      .project =
          [](std::span<const Driver::Result> results) {
            std::vector<artifacts::SelftestResult> projected;
            for (const auto &result : results) {
              const auto *observed =
                  std::get_if<std::vector<std::byte>>(&result.observation);
              if (observed == nullptr) {
                throw std::logic_error("unit projection expects exact bytes");
              }
              projected.push_back(
                  {result.fixture_id, result.disposition, *observed});
            }
            return projected;
          }};
}
} // namespace

TEST_CASE("Should preserve ordered outcomes when shared driver invokes "
          "synthetic owner callbacks") {
  // Given: synthetic, non-numerical inputs in a different order from the
  // declared rows.
  Inputs inputs;
  std::ranges::reverse(inputs.fixtures);
  // When: the real family driver authenticates/adopts only the supplied owner
  // callbacks.
  const Driver driver({{}, inputs.roster}, wire::JsonValue(wire::JsonObject{}),
                      callbacks());
  const auto results = driver.execute(inputs.fixtures);
  // Then: values/order survive, exact bytes compose once and numerical
  // completion stays no_evidence.
  REQUIRE(results.size() == 3U);
  CHECK(results[0U].fixture_id == "graph");
  CHECK(std::get<Graph>(results[0U].observation).observed == std::byte{2U});
  CHECK(results[0U].disposition == artifacts::SelftestDisposition::no_evidence);
  CHECK(results[1U].fixture_id == "exact");
  CHECK(results[1U].disposition == artifacts::SelftestDisposition::passed);
  CHECK(results[2U].fixture_id == "optimizer");
  CHECK(
      std::get<std::vector<Optimizer>>(results[2U].observation)[0U].observed ==
      std::byte{3U});
  CHECK(results[2U].disposition == artifacts::SelftestDisposition::no_evidence);
  CHECK_FALSE(driver.passed(results));
}

TEST_CASE("Should preserve dependency identity when shared admission finds "
          "the exact selected reference") {
  // Given: one real payload and an absent reference with different contents.
  const auto selected = fixture(std::byte{1U}, true);
  const auto absent = fixture(std::byte{9U}, true);
  const std::array dependencies{selected.input};
  const auto admission = callbacks().admission;
  // When: fixture producers ask the family owner for a selected dependency.
  // Then: it borrows the exact payload or preserves the caller's typed refusal.
  CHECK(&admission.require_dependency(dependencies, selected.input.reference(),
                                      "unit selected dependency is absent") ==
        &dependencies.front());
  CHECK_THROWS_WITH_AS(static_cast<void>(admission.require_dependency(
                           dependencies, absent.input.reference(),
                           "unit selected dependency is absent")),
                       "unit selected dependency is absent", OwnerError);
}

TEST_CASE("Should fail exact bytes when the owner callback returns different "
          "observations") {
  // Given: retained synthetic answers never enter the execution callback.
  Inputs inputs;
  auto owner = callbacks();
  owner.common =
      [](std::span<const std::byte>, const artifacts::ArtifactReference &,
         std::span<const artifacts::ArtifactPayload>, const wire::JsonValue &) {
        return std::vector<std::byte>{std::byte{9U}};
      };
  // When: actual callback output differs from the independent exact answer.
  const Driver driver({{}, inputs.roster}, wire::JsonValue(wire::JsonObject{}),
                      owner);
  const auto results = driver.execute(inputs.fixtures);
  // Then: only the existing exact comparison is evaluated; no numerical PASS
  // appears.
  CHECK(results[1U].disposition == artifacts::SelftestDisposition::failed);
  CHECK(results[0U].disposition == artifacts::SelftestDisposition::no_evidence);
  CHECK_FALSE(driver.passed(results));
}

TEST_CASE(
    "Should refuse incomplete fixtures when binding precedes owner execution") {
  // Given: a complete synthetic declaration but an incomplete supplied fixture
  // set.
  Inputs inputs;
  inputs.fixtures.pop_back();
  auto owner = callbacks();
  owner.common = [](std::span<const std::byte>,
                    const artifacts::ArtifactReference &,
                    std::span<const artifacts::ArtifactPayload>,
                    const wire::JsonValue &) -> std::vector<std::byte> {
    throw std::logic_error("execution must not run");
  };
  // When: the shared driver attempts to execute without a complete binding.
  const Driver driver({{}, inputs.roster}, wire::JsonValue(wire::JsonObject{}),
                      owner);
  // Then: the owner error adapter receives the existing invalid-artifact
  // refusal first.
  CHECK_THROWS_WITH_AS(static_cast<void>(driver.execute(inputs.fixtures)),
                       "private fixture set differs from complete declaration",
                       OwnerError);
}

TEST_CASE(
    "Should keep route admission owner-controlled when shared rows execute") {
  // Given: an owner that refuses its route, independent of the family row
  // orchestration.
  Inputs inputs;
  auto owner = callbacks();
  owner.admission.require_execution = [](const wire::JsonValue &) {
    throw OwnerError("unit owner route refusal");
  };
  // When: the real family driver attempts to adopt the owner-selected route.
  const auto refused = [&] {
    return Driver({{}, inputs.roster}, wire::JsonValue(wire::JsonObject{}),
                  owner);
  };
  // Then: the owning engine's refusal propagates without comparing or running
  // math.
  CHECK_THROWS_WITH_AS(static_cast<void>(refused()), "unit owner route refusal",
                       OwnerError);
}

TEST_CASE("Should retain admitted roster bytes when shared capture projects "
          "independent exact output identities") {
  // Given: retained protocol inputs/answers and a synthetic callback which
  // echoes input bytes, never reads the answer or qualifies engine math.
  CaptureInputs inputs;
  const auto driver = callbacks().driver({}, inputs.roster,
                                         wire::JsonValue(wire::JsonObject{}));
  const auto results = driver.execute(inputs.fixtures);
  // When: the caller releases the original declaration after admission.
  inputs.roster.clear();
  const auto identities =
      driver.capture(inputs.fixtures, results, inputs.catalog);
  // Then: ordered expected identities come from retained answers; observed
  // identities independently describe the actual echo bytes, not those answers.
  REQUIRE(identities.size() == 4U);
  for (std::size_t index = 0U; index < identities.size(); ++index) {
    REQUIRE(identities[index].expected.size() == 1U);
    REQUIRE(identities[index].observed.size() == 1U);
    CHECK(identities[index].fixture_id == results[index].fixture_id);
    CHECK(identities[index].expected.front().sha256 ==
          kamerton::cryptography::sha256_hex(
              inputs.fixtures[index].exact_expected));
    CHECK(identities[index].observed.front().sha256 ==
          inputs.fixtures[index].input.reference().sha256());
  }
}

TEST_CASE("Should preserve owner errors when shared capture rejects incomplete "
          "outputs or unbound fixtures") {
  // Given: retained exact declarations, but no completed observations.
  CaptureInputs inputs;
  const auto driver = callbacks().driver({}, inputs.roster,
                                         wire::JsonValue(wire::JsonObject{}));
  // When: binding succeeds and the artifact owner rejects missing outputs.
  // Then: its exact error is translated through the supplied owner leaf.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(driver.capture(inputs.fixtures, {}, inputs.catalog)),
      "private selftest output identities are incomplete", OwnerError);
  // Incomplete fixture binding must fail before projection is allowed to run.
  auto owner = callbacks();
  owner.project = [](std::span<const Driver::Result>)
      -> std::vector<artifacts::SelftestResult> {
    throw std::logic_error("projection must not run before binding");
  };
  const auto refusing =
      owner.driver({}, inputs.roster, wire::JsonValue(wire::JsonObject{}));
  inputs.fixtures.pop_back();
  CHECK_THROWS_WITH_AS(
      static_cast<void>(refusing.capture(inputs.fixtures, {}, inputs.catalog)),
      "private fixture set differs from complete declaration", OwnerError);
}

TEST_CASE("Should preserve JSON contents when an iterative clone owns every "
          "nested alternative") {
  // Given: scalar lexemes, arrays and objects in one admitted JSON tree.
  auto source = wire::parse_protocol_json(bytes(
      R"({"values":[null,true,false,1.25,"text",[],{},[1,{"leaf":"value"}]]})"));
  const auto expected = wire::canonicalize_protocol_json(source);
  // When: the tree is cloned and the original storage is replaced.
  const auto cloned = wire::clone_json_value(source);
  source.storage = nullptr;
  // Then: the clone retains its independent contents and number spelling.
  CHECK(wire::canonicalize_protocol_json(cloned) == expected);
  const auto &values = wire::require_array(
      wire::required(wire::require_object(cloned, "clone"), "values", "clone"),
      "values");
  CHECK(std::get<wire::JsonNumber>(values[3U].storage).lexeme == "1.25");
}

TEST_CASE("Should preserve owner errors when shared report composition lacks "
          "producer comparisons") {
  // Given: retained exact declarations and complete synthetic echo outputs.
  CaptureInputs inputs;
  const auto driver = callbacks().driver({}, inputs.roster,
                                         wire::JsonValue(wire::JsonObject{}));
  const auto results = driver.execute(inputs.fixtures);
  // When: identity capture succeeds but required comparison groups are absent.
  // Then: report composition preserves the artifact refusal through the owner.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(
          driver.compose_report(inputs.fixtures, results, inputs.catalog, {})),
      "private selftest report lacks complete ordered evidence", OwnerError);
}

TEST_CASE("Should refuse missing outputs when shared report capture precedes "
          "comparison composition") {
  // Given: retained declarations but no completed producer observations.
  CaptureInputs inputs;
  const auto driver = callbacks().driver({}, inputs.roster,
                                         wire::JsonValue(wire::JsonObject{}));
  // When: both outputs and comparison groups are missing.
  // Then: the original capture refusal wins before later report validation.
  CHECK_THROWS_WITH_AS(static_cast<void>(driver.compose_report(
                           inputs.fixtures, {}, inputs.catalog, {})),
                       "private selftest output identities are incomplete",
                       OwnerError);
}

TEST_CASE("Should preserve nested JSON ownership when cloning uses an explicit "
          "worklist") {
  // Given: a chain of arrays built by moving, not recursively copying nodes.
  wire::JsonValue source{.storage = std::string("leaf")};
  constexpr std::size_t depth = 64U;
  for (std::size_t index = 0U; index < depth; ++index) {
    wire::JsonValue::Array parent;
    parent.push_back(std::move(source));
    source.storage = std::move(parent);
  }
  // When: the clone is made and the original tree is destroyed.
  const auto cloned = wire::clone_json_value(source);
  source.storage = nullptr;
  const wire::JsonValue *leaf = &cloned;
  // Then: every level still contains exactly its original child.
  for (std::size_t index = 0U; index < depth; ++index) {
    const auto &children = wire::require_array(*leaf, "nested clone");
    REQUIRE(children.size() == 1U);
    leaf = &children.front();
  }
  CHECK(wire::require_string(*leaf, "leaf") == "leaf");
}

TEST_CASE("Should own the admitted execution when the caller replaces its "
          "JSON tree") {
  // Given: an admitted route and an owner callback that needs that route later.
  Inputs inputs;
  auto execution = wire::JsonValue(wire::JsonObject{});
  auto owner = callbacks();
  owner.common = [](std::span<const std::byte> input,
                    const artifacts::ArtifactReference &,
                    std::span<const artifacts::ArtifactPayload>,
                    const wire::JsonValue &route) {
    CHECK(wire::require_object(route, "owned route").names.empty());
    return std::vector<std::byte>(input.begin(), input.end());
  };
  const Driver driver({{}, inputs.roster}, execution, owner);
  // When: the caller replaces the original JSON before execution.
  execution.storage = false;
  const auto results = driver.execute(inputs.fixtures);
  // Then: the driver still passes its own original object to the owner.
  REQUIRE(results.size() == 3U);
  CHECK(results[1U].disposition == artifacts::SelftestDisposition::passed);
}

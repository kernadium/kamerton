#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "current_configuration_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/runner/selftest.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"
#include "optimizer_selftest_test_support.hpp"

namespace {
namespace artifacts = kamerton::artifacts;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace support = kamerton::common_selftest_test_support;
using Graph = artifacts::SelftestGraphObservation;
using Optimizer = artifacts::SelftestOptimizerObservation;
using Driver = kamerton::runner::SelftestDriver<Graph, Optimizer>;

class ReportOwnerError final : public std::runtime_error {
public:
  explicit ReportOwnerError(std::string_view reason)
      : std::runtime_error(std::string(reason)) {}
};

std::size_t authentication_calls = 0U;

Driver::Callbacks report_callbacks() {
  return {
      .admission =
          {
              .authenticate =
                  [](const artifacts::SelftestRosterInputs &inputs) {
                    ++authentication_calls;
                    return kamerton::cryptography::sha256_hex(inputs.roster);
                  },
              .require_execution =
                  [](const wire::JsonValue &execution) {
                    static_cast<void>(
                        wire::require_object(execution, "synthetic route"));
                  },
              .invalid_artifact =
                  [](std::string_view reason) {
                    throw ReportOwnerError(reason);
                  },
          },
      // Composition controls supply explicit synthetic observations below.
      // No numerical leaf or device may execute in this checking-only fixture.
      .common = [](std::span<const std::byte>,
                   const protocol::ArtifactReference &,
                   std::span<const artifacts::ArtifactPayload>,
                   const wire::JsonValue &) -> std::vector<std::byte> {
        throw std::logic_error(
            "composition control must not execute common math");
      },
      .graph = [](std::span<const std::byte>,
                  const protocol::ArtifactReference &,
                  std::span<const artifacts::ArtifactPayload>,
                  const wire::JsonValue &) -> Graph {
        throw std::logic_error(
            "composition control must not execute graph math");
      },
      .optimizer = [](std::span<const std::byte>,
                      const protocol::ArtifactReference &,
                      std::span<const artifacts::ArtifactPayload>,
                      const wire::JsonValue &) -> std::vector<Optimizer> {
        throw std::logic_error(
            "composition control must not execute optimizer math");
      },
      .project =
          [](std::span<const Driver::Result> results) {
            return artifacts::project_selftest_results<Graph, Optimizer>(
                results, [](const Graph &value) { return value; },
                [](const Optimizer &value) { return value; });
          },
  };
}

Graph synthetic_graph(const artifacts::ArtifactPayload &input,
                      const std::filesystem::path &repository) {
  for (const auto &fixture :
       kamerton::graph_selftest_test_support::retained_fixtures(repository)) {
    if (fixture.input.reference() == input.reference()) {
      return kamerton::graph_selftest_test_support::expected_observation(
          fixture);
    }
  }
  throw std::logic_error("synthetic graph source is absent");
}

std::vector<Optimizer>
synthetic_optimizer(const artifacts::ArtifactPayload &input,
                    const std::filesystem::path &repository) {
  for (const auto &fixture :
       kamerton::optimizer_selftest_test_support::retained_fixtures(
           repository)) {
    if (fixture.input.reference() != input.reference()) {
      continue;
    }
    return kamerton::optimizer_selftest_test_support::expected_observations(
        fixture);
  }
  throw std::logic_error("synthetic optimizer source is absent");
}

wire::JsonValue synthetic_execution() {
  const auto document =
      wire::parse_protocol_json(kamerton::configuration::test_support::bytes(
          kamerton::configuration::test_support::training_text));
  return wire::clone_json_value(
      wire::required(wire::require_object(document, "configuration"),
                     "execution_configuration", "configuration"));
}

struct ReportInputs final {
  const std::filesystem::path repository{
      KAMERTON_SHARED_RUNNER_TEST_REPOSITORY};
  const std::vector<std::byte> inventory = support::inventory_bytes(repository);
  const wire::JsonValue execution = synthetic_execution();
  std::vector<std::byte> roster = wire::expand_selftest_inventory(
      inventory, artifacts::selftest_inventory_reference(inventory),
      std::array{execution});
  const artifacts::SelftestCatalog catalog{
      repository / "tests/conformance/selftest-fixtures",
      support::golden_directory(repository, inventory), inventory,
      artifacts::selftest_inventory_reference(inventory)};
};

std::vector<Driver::Result>
synthetic_results(const ReportInputs &inputs,
                  std::span<const artifacts::SelftestFixture> fixtures) {
  const auto rows =
      artifacts::selected_selftest_rows(inputs.roster, inputs.execution);
  const auto indices = artifacts::bind_selftest_fixtures(rows, fixtures);
  std::vector<Driver::Result> results;
  for (std::size_t index = 0U; index < rows.size(); ++index) {
    const auto &row = wire::require_object(rows[index], "row");
    const auto &fixture = fixtures[indices[index]];
    const auto &id =
        wire::require_string(wire::required(row, "fixture_id", "row"), "id");
    const auto &purpose =
        wire::require_string(wire::required(row, "purpose", "row"), "purpose");
    Driver::Result result{.fixture_id = id,
                          .observation = std::vector<std::byte>{}};
    if (purpose == "graph_case1a_forward_backward") {
      result.observation = synthetic_graph(fixture.input, inputs.repository);
    } else if (purpose == "optimizer_apply_kat") {
      result.observation =
          synthetic_optimizer(fixture.input, inputs.repository);
    } else {
      result.observation = fixture.exact_expected;
      result.disposition = artifacts::SelftestDisposition::passed;
    }
    results.push_back(std::move(result));
  }
  return results;
}

std::vector<artifacts::SelftestComparisonRow>
missing_comparisons(std::span<const Driver::Result> results) {
  std::vector<artifacts::SelftestComparisonRow> rows;
  for (const auto &result : results) {
    if (std::holds_alternative<std::vector<std::byte>>(result.observation)) {
      continue;
    }
    const auto count =
        std::holds_alternative<Graph>(result.observation) ? 2U : 8U;
    rows.push_back({.fixture_id = result.fixture_id, .results = {}});
    for (std::size_t index = 0U; index < count; ++index) {
      rows.back().results.push_back(protocol::ComparisonNoEvidence{
          "comparison_role_closure", {"synthetic_composition_only"}});
    }
  }
  return rows;
}

// A closed selftest request naming `execution`; keys stay in canonical order.
protocol::RunnerRequest selftest_request(const wire::JsonValue &execution) {
  std::string text = R"({"allow_substitution":false,"configuration":{},)"
                     R"("contract_id":"kamerton:engine_protocol:1.0",)"
                     R"("expected_outputs":[],"inputs":[],)"
                     R"("output_directory":"outputs",)"
                     R"("request_id":"composition_control",)"
                     R"("requested_execution":)";
  for (const std::byte value : wire::canonicalize_protocol_json(execution)) {
    text.push_back(static_cast<char>(std::to_integer<unsigned char>(value)));
  }
  text += R"(,"verb":"selftest"})";
  return protocol::parse_request(
      kamerton::configuration::test_support::bytes(text));
}

/** Loaded fixtures, synthetic observations and explicit NoEvidence rows for
 * the selected-request composition controls; no engine executes. */
struct SelectedReportSources final {
  ReportInputs inputs;
  std::vector<artifacts::SelftestFixture> fixtures =
      report_callbacks()
          .driver(inputs.inventory, inputs.roster, inputs.execution)
          .load(inputs.catalog);
  std::vector<Driver::Result> results = synthetic_results(inputs, fixtures);
  std::vector<artifacts::SelftestComparisonRow> comparisons =
      missing_comparisons(results);

  [[nodiscard]] kamerton::runner::SelftestReportInputs<Graph, Optimizer>
  report_inputs() const {
    return {.inventory = inputs.inventory,
            .roster = inputs.roster,
            .execution = &inputs.execution,
            .fixtures = fixtures,
            .observations = results,
            .catalog = &inputs.catalog,
            .comparisons = comparisons};
  }
};

TEST_CASE("Should retain one authenticated roster when default shared report "
          "composition outlives mutated caller declarations") {
  // Given: complete retained representations, synthetic copied observations and
  // explicit NoEvidence comparisons, never execution or qualification evidence.
  ReportInputs inputs;
  authentication_calls = 0U;
  const auto digest = kamerton::cryptography::sha256_hex(inputs.roster);
  const auto driver = report_callbacks().driver(inputs.inventory, inputs.roster,
                                                inputs.execution);
  const auto fixtures = driver.load(inputs.catalog);
  const auto results = synthetic_results(inputs, fixtures);
  const auto comparisons = missing_comparisons(results);
  REQUIRE(results.size() == 6U);
  // When: the original roster is replaced and its allocation is released.
  inputs.roster = {};
  inputs.roster.shrink_to_fit();
  const auto report =
      driver.compose_report(fixtures, results, inputs.catalog, comparisons);
  // Then: the constructor's authenticated pair still owns capture/composition;
  // no second authentication or vacuous numerical PASS is introduced.
  CHECK(authentication_calls == 1U);
  CHECK_FALSE(report.passed);
  const auto &record = wire::require_object(report.provenance, "report");
  CHECK(wire::require_string(
            wire::required(record, "fixture_roster_sha256", "report"),
            "digest") == digest);
  CHECK(wire::require_array(wire::required(record, "results", "report"),
                            "results")
            .size() == results.size());
}

TEST_CASE("Should refuse mismatched evidence when default shared report "
          "composition preserves capture and comparison ownership") {
  // Given: the same admitted complete representation and synthetic
  // observations.
  ReportInputs inputs;
  const auto driver = report_callbacks().driver(inputs.inventory, inputs.roster,
                                                inputs.execution);
  const auto fixtures = driver.load(inputs.catalog);
  const auto results = synthetic_results(inputs, fixtures);
  auto comparisons = missing_comparisons(results);
  // When: only the producer-comparison fixture identity is substituted.
  comparisons.front().fixture_id = "other-fixture";
  // Then: the original owner error remains, and output mismatch fails earlier.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(driver.compose_report(fixtures, results, inputs.catalog,
                                              comparisons)),
      "private selftest report lacks complete ordered evidence",
      ReportOwnerError);
  auto changed = results;
  changed.front().fixture_id = "other-fixture";
  CHECK_THROWS_WITH_AS(static_cast<void>(driver.compose_report(
                           fixtures, changed, inputs.catalog, comparisons)),
                       "private selftest output identities are incomplete",
                       ReportOwnerError);
}

TEST_CASE("Should refuse before roster admission when the report request is "
          "not the selected selftest request") {
  // Given: complete synthetic report sources, a request naming the selected
  // execution and a second request naming another execution.
  const SelectedReportSources sources{};
  const auto selected = selftest_request(sources.inputs.execution);
  const auto other = selftest_request(
      wire::parse_protocol_json(kamerton::configuration::test_support::bytes(
          R"({"accumulation_dtype":"fp32","backend_id":"none",)"
          R"("compute_dtype":"fp32","configuration_id":"other",)"
          R"("device_id":"none","engine_id":"none","master_dtype":"fp32",)"
          R"("materialization_permission":"none","provider_id":"none",)"
          R"("storage_dtype":"fp32","target_id":"none"})")));
  const auto completion = [](const protocol::RunnerRequest &, wire::JsonValue,
                             bool) -> bool {
    throw std::logic_error("completion must not run for an unselected request");
  };
  authentication_calls = 0U;
  // When: the owner's dispatch did not select selftest, or the request names
  // an execution other than the selected one.
  // Then: the owner error refuses both before any roster admission.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(report_callbacks().compose_selected_report(
          false, selected, sources.report_inputs(), completion)),
      "private selftest report lacks its selected request", ReportOwnerError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(report_callbacks().compose_selected_report(
          true, other, sources.report_inputs(), completion)),
      "private selftest report lacks its selected request", ReportOwnerError);
  CHECK(authentication_calls == 0U);
}

TEST_CASE("Should hand the composed provenance to the owner completion when "
          "the selected request names the admitted execution") {
  // Given: complete synthetic report sources and their selected request.
  const SelectedReportSources sources{};
  const auto request = selftest_request(sources.inputs.execution);
  const auto roster_digest =
      kamerton::cryptography::sha256_hex(sources.inputs.roster);
  bool completed_passed = true;
  const auto completion = [&completed_passed](const protocol::RunnerRequest &,
                                              wire::JsonValue provenance,
                                              bool passed) {
    completed_passed = passed;
    return provenance;
  };
  authentication_calls = 0U;
  // When: the owner's dispatch selected selftest for this exact execution.
  const auto published = report_callbacks().compose_selected_report(
      true, request, sources.report_inputs(), completion);
  // Then: one admission composes the report and the owner completion receives
  // its provenance and its non-passing outcome unchanged.
  CHECK(authentication_calls == 1U);
  CHECK_FALSE(completed_passed);
  const auto &record = wire::require_object(published, "report");
  CHECK(wire::require_string(
            wire::required(record, "fixture_roster_sha256", "report"),
            "digest") == roster_digest);
}

TEST_CASE("Should translate a completion artifact refusal through the owner "
          "error when publication rejects the composed report") {
  // Given: complete synthetic report sources, their selected request and a
  // completion that refuses the report as an invalid artifact.
  const SelectedReportSources sources{};
  const auto request = selftest_request(sources.inputs.execution);
  const auto completion = [](const protocol::RunnerRequest &, wire::JsonValue,
                             bool) -> bool {
    throw artifacts::ArtifactError(
        artifacts::ArtifactErrorCode::invalid_artifact,
        "synthetic completion refusal");
  };
  // When: the composed report reaches that completion.
  // Then: the owner error carries the completion's exact reason.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(report_callbacks().compose_selected_report(
          true, request, sources.report_inputs(), completion)),
      "synthetic completion refusal", ReportOwnerError);
}
} // namespace

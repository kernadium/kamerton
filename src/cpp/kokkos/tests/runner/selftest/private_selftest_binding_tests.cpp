#include "doctest/doctest.h"

#include <algorithm>

#include "kamerton/kokkos/runner/runner_error.hpp"
#include "private_selftest_test_support.hpp"

namespace runner = kamerton::kokkos::runner;
namespace detail = runner::detail;
namespace wire = kamerton::contracts::protocol::detail;
namespace artifacts = kamerton::artifacts;

TEST_CASE("Should preserve Kokkos observation bytes when shared selftest "
          "custody projects without device allocation") {
  // Given: synthetic producer representations, not numerical or device
  // evidence.
  const std::vector<std::byte> gradient{std::byte{0x12}},
      parameters{std::byte{0x34}}, state{std::byte{0x56}},
      exact{std::byte{0x78}};
  const std::vector<detail::PrivateSelftestResult> results{
      {"graph", artifacts::SelftestDisposition::no_evidence,
       detail::GraphSelftestObservations{{}, {}, gradient}},
      {"optimizer", artifacts::SelftestDisposition::failed,
       std::vector<detail::OptimizerApplyObservation>{
           {"variant",
            2U,
            9U,
            parameters,
            {{}, state, {}, {1U, std::string(64U, '0')}}}}},
      {"bytes", artifacts::SelftestDisposition::passed, exact},
  };
  // When: the real producer adapter and shared status projection copy fields.
  const detail::PrivateSelftestResult unobserved;
  const auto projected = detail::project_private_selftest_results(results);
  const auto statuses = artifacts::selftest_result_statuses(
      std::span<const detail::PrivateSelftestResult>(results));
  // Then: existing bytes, IDs and dispositions survive without a new verdict.
  CHECK(unobserved.disposition == artifacts::SelftestDisposition::no_evidence);
  REQUIRE(projected.size() == 3U);
  REQUIRE(statuses.size() == projected.size());
  CHECK(std::get<artifacts::SelftestGraphObservation>(projected[0U].observation)
            .gradients == gradient);
  const auto &applies =
      std::get<std::vector<artifacts::SelftestOptimizerObservation>>(
          projected[1U].observation);
  REQUIRE(applies.size() == 1U);
  CHECK(applies[0U].optimizer_variant == "variant");
  CHECK(applies[0U].apply_index == 2U);
  CHECK(applies[0U].parameters == parameters);
  CHECK(applies[0U].state_tensorpack == state);
  CHECK(std::get<std::vector<std::byte>>(projected[2U].observation) == exact);
  for (std::size_t index = 0U; index < results.size(); ++index) {
    CHECK(projected[index].fixture_id == results[index].fixture_id);
    CHECK(projected[index].disposition == results[index].disposition);
    CHECK(statuses[index].fixture_id == results[index].fixture_id);
    CHECK(statuses[index].disposition == results[index].disposition);
    CHECK(
        std::get<std::vector<std::byte>>(statuses[index].observation).empty());
  }
}

TEST_CASE(
    "Should bind every private declaration when fixture input order differs") {
  // Given: actual retained inputs and the engine's authenticated full roster.
  auto inputs = runner::test_support::private_selftest_inputs();
  std::ranges::reverse(inputs.fixtures);
  // When: backend-free admission binds declarations, without executing math.
  const auto indices =
      detail::private_selftest_callbacks()
          .driver(inputs.inventory, inputs.roster, inputs.execution)
          .bind(inputs.fixtures);
  // Then: every fixture is consumed once in declared order, not caller order.
  CHECK(indices.size() == inputs.fixtures.size());
  const auto document = wire::parse_protocol_json(inputs.roster);
  const auto &rows = wire::require_array(document, "roster");
  CHECK(indices.size() == 6U);
  for (const auto index : indices) {
    CHECK(std::ranges::any_of(rows, [&](const auto &value) {
      const auto &row = wire::require_object(value, "row");
      return inputs.fixtures[index].input.reference().sha256() ==
             wire::require_string(wire::required(row, "input_sha256", "row"),
                                  "digest");
    }));
  }
}

TEST_CASE("Should refuse incomplete private custody when a declared source is "
          "absent") {
  // Given: the unchanged selected inventory and build-owned declaration.
  auto inputs = runner::test_support::private_selftest_inputs();
  // When: a missing or duplicate source would otherwise hide a planned row.
  const auto removed = inputs.fixtures.back();
  inputs.fixtures.pop_back();
  // Then: the whole set refuses before any engine execution is entered.
  CHECK_THROWS_AS(static_cast<void>(detail::private_selftest_callbacks()
                                        .driver(inputs.inventory, inputs.roster,
                                                inputs.execution)
                                        .bind(inputs.fixtures)),
                  runner::RunnerError);
  inputs.fixtures.push_back(inputs.fixtures.front());
  CHECK_THROWS_AS(static_cast<void>(detail::private_selftest_callbacks()
                                        .driver(inputs.inventory, inputs.roster,
                                                inputs.execution)
                                        .bind(inputs.fixtures)),
                  runner::RunnerError);
  inputs.fixtures.back() = removed;
  inputs.fixtures.front().exact_expected.front() ^= std::byte{1U};
  CHECK_THROWS_AS(static_cast<void>(detail::private_selftest_callbacks()
                                        .driver(inputs.inventory, inputs.roster,
                                                inputs.execution)
                                        .bind(inputs.fixtures)),
                  runner::RunnerError);
}

TEST_CASE("Should deny aggregate PASS when private results are missing or "
          "unqualified") {
  // Given: the full authenticated declaration and diagnostic-only results.
  const auto inputs = runner::test_support::private_selftest_inputs();
  std::vector<detail::PrivateSelftestResult> results;
  for (const auto &entry : runner::test_support::active_roster_rows(inputs)) {
    results.push_back({entry.fixture_id, artifacts::SelftestDisposition::passed,
                       std::vector<std::byte>{std::byte{1U}}});
  }
  // When: every declared identity is accounted for in the aggregate predicate.
  // Then: only that complete passing set passes; no evidence never passes.
  CHECK(detail::private_selftest_callbacks()
            .driver(inputs.inventory, inputs.roster, inputs.execution)
            .passed(results));
  results.front().disposition = artifacts::SelftestDisposition::no_evidence;
  CHECK_FALSE(detail::private_selftest_callbacks()
                  .driver(inputs.inventory, inputs.roster, inputs.execution)
                  .passed(results));
  results.front().disposition = artifacts::SelftestDisposition::failed;
  CHECK_FALSE(detail::private_selftest_callbacks()
                  .driver(inputs.inventory, inputs.roster, inputs.execution)
                  .passed(results));
  results.clear();
  CHECK_FALSE(detail::private_selftest_callbacks()
                  .driver(inputs.inventory, inputs.roster, inputs.execution)
                  .passed(results));
}

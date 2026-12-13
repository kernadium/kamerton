#include "doctest/doctest.h"

#include "../../../../test/optimizer_selftest_test_support.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/selftest/private_selftest.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"

namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace support = runner::test_support;
namespace wire = kamerton::contracts::protocol::detail;
namespace artifacts = kamerton::artifacts;
namespace codec = kamerton::tensorpack;

TEST_CASE("Should preserve native observation identities when HIP projects "
          "private selftest outputs without executing a device") {
  // Given: representation-only native records and serialized apply payloads,
  // not KAT outputs or numerical accuracy evidence.
  const std::vector<runner::detail::PrivateSelftestResult> results{
      {"graph", artifacts::SelftestDisposition::no_evidence,
       detail::GraphSelftestObservations{
           {{"output",
             kamerton::dtypes::ElementDataType::binary32,
             {1U},
             support::bytes("bits")}},
           {},
           {{"input_gradient",
             kamerton::dtypes::ElementDataType::binary32,
             {1U},
             support::bytes("grad")}}}},
      {"optimizer", artifacts::SelftestDisposition::no_evidence,
       std::vector<detail::OptimizerApplyObservation>{
           {"adamw32",
            1U,
            1U,
            {support::bytes("parameters"), support::bytes("descriptor"),
             support::bytes("state"), support::bytes("ledger")}}}},
      {"bytes", artifacts::SelftestDisposition::failed,
       support::bytes("exact_observation")},
  };
  // When: only names, dtype, shape and storage bytes cross the codec boundary.
  const auto projected = detail::project_private_selftest_results(results);
  // Then: no execution or numerical verdict is invented by that projection.
  REQUIRE(projected.size() == 3U);
  CHECK(projected.front().disposition ==
        artifacts::SelftestDisposition::no_evidence);
  const auto &graph = std::get<artifacts::SelftestGraphObservation>(
      projected.front().observation);
  REQUIRE(graph.activation_cache.size() == 1U);
  CHECK(graph.activation_cache.front().name() == "output");
  CHECK(graph.activation_cache.front().element_data_type() ==
        kamerton::dtypes::ElementDataType::binary32);
  CHECK(std::ranges::equal(graph.activation_cache.front().shape(),
                           std::vector<std::uint64_t>{1U}));
  CHECK(std::ranges::equal(graph.activation_cache.front().payload(),
                           support::bytes("bits")));
  const auto gradients = codec::read_tensor_pack(
      graph.gradients, kamerton::cryptography::sha256_hex(graph.gradients),
      {graph.gradients.size(), 1U, graph.gradients.size()});
  REQUIRE(gradients.records().size() == 1U);
  CHECK(std::ranges::equal(gradients.records().front().payload(),
                           support::bytes("grad")));
  const auto &applies =
      std::get<std::vector<artifacts::SelftestOptimizerObservation>>(
          projected[1U].observation);
  REQUIRE(applies.size() == 1U);
  CHECK(applies.front().optimizer_variant == "adamw32");
  CHECK(applies.front().apply_index == 1U);
  CHECK(applies.front().parameters == support::bytes("parameters"));
  CHECK(applies.front().state_tensorpack == support::bytes("state"));
  CHECK(projected[1U].disposition ==
        artifacts::SelftestDisposition::no_evidence);
  CHECK(std::get<std::vector<std::byte>>(projected.back().observation) ==
        support::bytes("exact_observation"));
  CHECK(projected.back().disposition == artifacts::SelftestDisposition::failed);
}

TEST_CASE("Should retain failed private selftest provenance when HIP composes "
          "the ordinary private selftest report") {
  // Given: a closed selftest request and parser-only projection payload.
  // The empty array is not a claimed numerical execution or admitted roster.
  const auto request = support::valid_request("selftest");
  const auto payload = wire::parse_protocol_json(
      support::bytes("{\"fixture_roster_sha256\":\"" + std::string(64U, 'a') +
                     "\",\"results\":[]}"));
  // When: a private nonpassing outcome uses the existing report writer.
  const auto result =
      runner::completed_private_selftest_result(request, payload, false);
  // Then: failure and actual supplied provenance survive, with no artifacts.
  const auto checked = kamerton::test::expect_failed_execution_report(
      result, 1, "selftest_failed");
  const auto &provenance =
      kamerton::test::required_object(checked.root, "provenance", "report");
  CHECK(wire::canonicalize_protocol_json(
            wire::required(provenance, "selftest", "provenance")) ==
        wire::canonicalize_protocol_json(payload));
  CHECK(wire::is_null(
      wire::required(provenance, "update_evidence", "provenance")));
}

TEST_CASE("Should reject unrelated request shapes when HIP composes private "
          "selftest provenance") {
  // Given: a parser-only private payload and three requests outside that shape.
  const auto payload = wire::parse_protocol_json(support::bytes("{}"));
  const auto forward = support::valid_request("forward");
  const auto outputs = support::valid_request("selftest", true);
  const auto configured = kamerton::contracts::protocol::parse_request(
      support::bytes(support::request_json("selftest", false, false,
                                           "{\"unexpected\":true}")));
  // When: the completed private writer sees a wrong verb, output or config.
  // Then: it refuses each shape instead of installing selftest provenance.
  CHECK_THROWS_AS(static_cast<void>(runner::completed_private_selftest_result(
                      forward, payload, false)),
                  runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(runner::completed_private_selftest_result(
                      outputs, payload, false)),
                  runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(runner::completed_private_selftest_result(
                      configured, payload, false)),
                  runner::RunnerError);
}

TEST_CASE("Should preserve retained representation identities when shared "
          "selftest custody projects host supplied packs") {
  // Given: retained answer packs used ONLY as codec/projection controls.
  // No engine executes, no numerical comparator runs, and numerical outcomes
  // remain NoEvidence even when these supplied bytes equal retained answers.
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  kamerton::common_selftest_test_support::with_open_catalog(
      repository, [&](const auto &catalog, const auto &inventory,
                      const auto &reference, const auto &) {
        const auto roster =
            detail::declared_selftest_roster(inventory, reference);
        REQUIRE_FALSE(roster.empty());
        const auto execution = wire::parse_protocol_json(
            support::bytes(support::execution_json()));
        const auto rows = artifacts::selected_selftest_rows(roster, execution);
        const auto graph_fixtures =
            kamerton::graph_selftest_test_support::retained_fixtures(
                repository);
        const auto optimizer_fixtures =
            kamerton::optimizer_selftest_test_support::retained_fixtures(
                repository);
        std::vector<artifacts::SelftestFixture> fixtures;
        std::vector<artifacts::SelftestResult> observations;
        std::vector<artifacts::SelftestComparisonRow> comparisons;
        for (const auto &value : rows) {
          const auto &row = wire::require_object(value, "row");
          const auto &id = wire::require_string(
              wire::required(row, "fixture_id", "row"), "id");
          fixtures.push_back(artifacts::load_selftest_fixture(catalog, value));
          auto &fixture = fixtures.back();
          const auto &comparison =
              kamerton::test::required_object(row, "comparison", "row");
          const auto &kind = wire::require_string(
              wire::required(comparison, "kind", "comparison"), "kind");
          if (kind == "exact_bytes") {
            observations.push_back({id, artifacts::SelftestDisposition::passed,
                                    fixture.exact_expected});
            continue;
          }
          const auto &purpose = wire::require_string(
              wire::required(row, "purpose", "row"), "purpose");
          const bool graph = purpose == "graph_case1a_forward_backward";
          const auto find_fixture = [&](const auto &pool) -> const auto & {
            const auto found =
                std::ranges::find_if(pool, [&](const auto &candidate) {
                  return candidate.input.reference().sha256() ==
                         fixture.input.reference().sha256();
                });
            REQUIRE(found != pool.end());
            return *found;
          };
          if (graph) {
            observations.push_back(
                {id, artifacts::SelftestDisposition::no_evidence,
                 kamerton::graph_selftest_test_support::expected_observation(
                     find_fixture(graph_fixtures))});
          } else {
            observations.push_back(
                {id, artifacts::SelftestDisposition::no_evidence,
                 kamerton::optimizer_selftest_test_support::
                     expected_observations(find_fixture(optimizer_fixtures))});
          }
          artifacts::SelftestComparisonRow supplied{id, {}};
          for (std::size_t index = 0U; index < (graph ? 2U : 8U); ++index) {
            supplied.results.push_back(
                kamerton::contracts::protocol::ComparisonNoEvidence{
                    "comparison_role_closure", {"projection_control_only"}});
          }
          comparisons.push_back(std::move(supplied));
        }
        const auto indices = artifacts::bind_selftest_fixtures(rows, fixtures);
        const auto capture = [&] {
          return artifacts::capture_selftest_identities(
              roster, fixtures, indices, observations, catalog);
        };
        // When: production identity custody and report composition receive
        // those representations, not a native numerical execution or evaluator
        // verdict.
        const auto identities = capture();
        REQUIRE(identities.size() == 6U);
        std::size_t count = 0U;
        for (const auto &identity : identities) {
          CHECK(identity.expected == identity.observed);
          count += identity.expected.size();
        }
        CHECK(count == 22U);
        const auto compose = [&] {
          return artifacts::compose_selftest_report(
              roster, kamerton::cryptography::sha256_hex(roster), observations,
              identities, comparisons);
        };
        const auto report = compose();
        // Then: content identity equality cannot promote numerical NoEvidence.
        CHECK_FALSE(report.passed);
        const auto &reported_rows = kamerton::test::required_array(
            wire::require_object(report.provenance, "selftest"), "results",
            "selftest");
        REQUIRE(reported_rows.size() == observations.size());
        CHECK_NOTHROW((
            kamerton::common_selftest_test_support::check_selftest_row_verdicts(
                reported_rows,
                std::span<const artifacts::SelftestResult>(observations))));
        // Independent mutations retain expected identities and refuse
        // incomplete representation custody or misordered producer-supplied
        // result groups.
        auto &bytes =
            std::get<std::vector<std::byte>>(observations.front().observation);
        const auto original_bytes = bytes;
        bytes.front() ^= std::byte{1U};
        const auto changed = capture();
        CHECK(changed.front().expected == identities.front().expected);
        CHECK(changed.front().observed != identities.front().observed);
        bytes = original_bytes;
        const auto graph = std::ranges::find_if(observations, [](const auto
                                                                     &value) {
          return std::holds_alternative<artifacts::SelftestGraphObservation>(
              value.observation);
        });
        REQUIRE(graph != observations.end());
        auto &cache =
            std::get<artifacts::SelftestGraphObservation>(graph->observation)
                .activation_cache;
        const auto complete = cache;
        cache.push_back(cache.front());
        CHECK_THROWS_AS(static_cast<void>(capture()), artifacts::ArtifactError);
        cache = complete;
        const auto missing_role = cache.back();
        cache.back() = codec::TensorRecord{
            "unrelated_role", missing_role.element_data_type(),
            std::vector<std::uint64_t>(missing_role.shape().begin(),
                                       missing_role.shape().end()),
            std::vector<std::byte>(missing_role.payload().begin(),
                                   missing_role.payload().end())};
        CHECK_THROWS_AS(static_cast<void>(capture()), artifacts::ArtifactError);
        cache = complete;
        const auto optimizer =
            std::ranges::find_if(observations, [](const auto &value) {
              return std::holds_alternative<
                  std::vector<artifacts::SelftestOptimizerObservation>>(
                  value.observation);
            });
        REQUIRE(optimizer != observations.end());
        auto &applies =
            std::get<std::vector<artifacts::SelftestOptimizerObservation>>(
                optimizer->observation);
        ++applies.front().apply_index;
        CHECK_THROWS_AS(static_cast<void>(capture()), artifacts::ArtifactError);
        --applies.front().apply_index;
        std::swap(comparisons.front(), comparisons.back());
        CHECK_THROWS_AS(static_cast<void>(compose()), artifacts::ArtifactError);
        std::swap(comparisons.front(), comparisons.back());
        comparisons.front().results.pop_back();
        CHECK_THROWS_AS(static_cast<void>(compose()), artifacts::ArtifactError);
      });
}

#include "doctest/doctest.h"

#include <algorithm>

#include "../../../../test/graph_selftest_test_support.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/selftest/graph_selftest_execution.hpp"

namespace detail = kamerton::hip::runner::detail;
namespace protocol = kamerton::contracts::protocol;
namespace graph_support = kamerton::graph_selftest_test_support;

TEST_CASE("Should refuse graph fixture authority mismatches before private "
          "native selftest execution when given exact selected bundle, "
          "manifest and four source payloads") {
  // Given: exact selected bundle, manifest and four source payloads.
  const auto fixtures =
      graph_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  const auto routes = detail::declared_execution_routes();
  // When: detail::execute_graph_selftest exercises defect mutations on them.
  // Then: changed source identity, missing manifest/source, extra
  // payload or wrong route mode cannot reach the graph.
  graph_support::check_dependency_authority_refusals<
      kamerton::hip::runner::RunnerError>(
      routes, fixtures, detail::parse_requested_execution,
      protocol::decode_graph_selftest_template, detail::execute_graph_selftest,
      [](auto &dependencies) { dependencies.back() = dependencies.front(); });
  std::size_t matched_count = 0U;
  for (const auto &fixture : fixtures) {
    const auto decoded = protocol::decode_graph_selftest_template(
        fixture.input.bytes(), fixture.input.reference());
    const auto matching = std::ranges::find_if(routes, [&](const auto &route) {
      return detail::parse_requested_execution(route).data_types().compute ==
             decoded.numeric_mode;
    });
    if (matching != routes.end()) {
      ++matched_count;
      const auto changed =
          kamerton::common_selftest_test_support::with_trailing_space(
              fixture.input.bytes());
      CHECK_THROWS_AS(static_cast<void>(detail::execute_graph_selftest(
                          changed, fixture.input.reference(),
                          fixture.dependencies, *matching)),
                      protocol::ProtocolError);
    }
    const auto changed_manifest =
        kamerton::common_selftest_test_support::with_trailing_space(
            fixture.dependencies.front().bytes());
    CHECK_THROWS_AS(static_cast<void>(protocol::decode_graph_selftest_sources(
                        changed_manifest, decoded)),
                    protocol::ProtocolError);
  }
  CHECK(matched_count == routes.size());
}

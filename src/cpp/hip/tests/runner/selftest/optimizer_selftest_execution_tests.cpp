#include "doctest/doctest.h"

#include "../../../../test/optimizer_selftest_test_support.hpp"
#include "../../../source/runner/selftest/optimizer_selftest_execution.hpp"

namespace detail = kamerton::hip::runner::detail;
namespace protocol = kamerton::contracts::protocol;
namespace graph_support = kamerton::graph_selftest_test_support;
namespace optimizer_support = kamerton::optimizer_selftest_test_support;

TEST_CASE(
    "Should refuse optimizer fixture authority defects before private native "
    "selftest math when selected optimizer fixture authority is altered") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixtures =
      // When: kamerton::optimizer_selftest_test_support::retained_fixtures
      // exercises the stated case inputs.
      optimizer_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  // Then: the checks verify refuse optimizer fixture authority defects before
  // private native selftest math.
  graph_support::check_dependency_authority_refusals<
      kamerton::hip::runner::RunnerError>(
      detail::declared_execution_routes(), fixtures,
      detail::parse_requested_execution,
      protocol::decode_optimizer_selftest_template,
      detail::execute_optimizer_selftest,
      [](auto &incomplete) { incomplete[1U] = incomplete.front(); });
  for (const auto &fixture : fixtures) {
    const auto decoded = protocol::decode_optimizer_selftest_template(
        fixture.input.bytes(), fixture.input.reference());
    const auto &manifest = fixture.dependencies.front();
    CHECK_THROWS_AS(
        static_cast<void>(protocol::decode_optimizer_selftest_sources(
            manifest.bytes(), decoded, 1U)),
        protocol::ProtocolError);
  }
}

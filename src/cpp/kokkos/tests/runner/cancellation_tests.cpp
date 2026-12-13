#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <concepts>

#include "kamerton/kokkos/runner/cancellation.hpp"

namespace runner = kamerton::kokkos::runner;

static_assert(!std::copy_constructible<runner::OrderedBatchCancellationSource>);
static_assert(!std::movable<runner::OrderedBatchCancellationSource>);

TEST_CASE("Should publish cancellation once when repeated cancellation is "
          "requested") {
  // Given: a fresh caller-owned cancellation authority.
  runner::OrderedBatchCancellationSource cancellation;
  REQUIRE_FALSE(cancellation.is_cancellation_requested());

  // When: the caller requests cancellation twice.
  const auto first = runner::cancel(cancellation);
  const auto second = runner::cancel(cancellation);

  // Then: the first request changes state and every later request is
  // idempotent.
  CHECK(first == runner::OrderedBatchCancellationReceipt::newly_requested);
  CHECK(second == runner::OrderedBatchCancellationReceipt::already_requested);
  CHECK(cancellation.is_cancellation_requested());
}

TEST_CASE(
    "Should keep cancellation isolated when only one authority is cancelled") {
  // Given: two independently owned cancellation authorities.
  runner::OrderedBatchCancellationSource first;
  runner::OrderedBatchCancellationSource second;

  // When: cancellation is requested for only one authority.
  const auto receipt = runner::cancel(first);

  // Then: cancellation has no process-global or sibling-source state.
  CHECK(receipt == runner::OrderedBatchCancellationReceipt::newly_requested);
  CHECK(first.is_cancellation_requested());
  CHECK_FALSE(second.is_cancellation_requested());
}

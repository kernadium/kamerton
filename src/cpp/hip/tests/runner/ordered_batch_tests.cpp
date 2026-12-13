#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "runner_test_support.hpp"

namespace runner = kamerton::hip::runner;
namespace support = kamerton::hip::runner::test_support;

namespace {

[[nodiscard]] std::vector<runner::OrderedBatchItem>
batch_items(std::span<const std::string_view> verbs) {
  std::vector<runner::OrderedBatchItem> items;
  for (std::size_t index = 0U; index < verbs.size(); ++index) {
    items.emplace_back("item-" + std::to_string(index + 1U),
                       support::valid_request(verbs[index]));
  }
  return items;
}

} // namespace

TEST_CASE("Should retain exact order when a resident batch succeeds") {
  // Given: three admitted ordinary requests with stable item identities.
  constexpr std::array<std::string_view, 3U> verbs{"forward", "backward",
                                                   "train-step"};
  const auto items = batch_items(verbs);
  const runner::OrderedBatchCancellationSource cancellation;
  std::vector<std::string> reached;

  // When: the resident executor completes every item successfully.
  const runner::OrderedBatchResult observed = runner::run_ordered_batch(
      items, cancellation,
      [&](const ::kamerton::contracts::protocol::RunnerRequest &request,
          const runner::DispatchSelection &) {
        reached.push_back(request.verb());
        return runner::SingleRequestResult(0U, support::bytes("{}"));
      });

  // Then: execution and result rows preserve exact input order.
  CHECK(reached ==
        std::vector<std::string>{"forward", "backward", "train-step"});
  CHECK(observed.items().size() == items.size());
  CHECK(observed.items()[2].item_id() == "item-3");
  CHECK(observed.items()[2].disposition() ==
        runner::OrderedBatchItemDisposition::executed_success);
}

TEST_CASE("Should retain tail identities when one batch item fails") {
  // Given: three admitted requests and an executor that fails its second item.
  constexpr std::array<std::string_view, 3U> verbs{"forward", "backward",
                                                   "train-step"};
  const auto items = batch_items(verbs);
  const runner::OrderedBatchCancellationSource cancellation;
  std::size_t call_count = 0U;

  // When: execution returns a closed non-success on the second item.
  const runner::OrderedBatchResult observed = runner::run_ordered_batch(
      items, cancellation,
      [&](const ::kamerton::contracts::protocol::RunnerRequest &,
          const runner::DispatchSelection &) {
        ++call_count;
        return runner::SingleRequestResult(call_count == 2U ? 4U : 0U,
                                           support::bytes("{}"));
      });

  // Then: no later operation runs and the complete tail identity remains.
  CHECK(call_count == 2U);
  CHECK(observed.items()[1].disposition() ==
        runner::OrderedBatchItemDisposition::executed_failure);
  CHECK(observed.items()[2].item_id() == "item-3");
  CHECK(observed.items()[2].disposition() ==
        runner::OrderedBatchItemDisposition::not_run_after_failure);
}

TEST_CASE(
    "Should cancel idempotently when cancellation precedes a batch item") {
  // Given: an admitted batch and a separate cancellation source.
  constexpr std::array<std::string_view, 2U> verbs{"forward", "backward"};
  const auto items = batch_items(verbs);
  runner::OrderedBatchCancellationSource cancellation;

  // When: cancellation is requested twice before execution begins.
  const auto first = runner::cancel(cancellation);
  const auto second = runner::cancel(cancellation);
  const runner::OrderedBatchResult observed = runner::run_ordered_batch(
      items, cancellation,
      [](const ::kamerton::contracts::protocol::RunnerRequest &,
         const runner::DispatchSelection &) -> runner::SingleRequestResult {
        throw std::runtime_error("cancelled item reached the executor");
      });

  // Then: the receipt is idempotent and every identity is retained as
  // cancelled.
  CHECK(first == runner::OrderedBatchCancellationReceipt::newly_requested);
  CHECK(second == runner::OrderedBatchCancellationReceipt::already_requested);
  CHECK(observed.items()[0].disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
  CHECK(observed.items()[1].disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
}

TEST_CASE("Should finish the current item when cancellation is requested "
          "during execution") {
  // Given: two admitted items and a cancellation source shared with the
  // executor.
  constexpr std::array<std::string_view, 2U> verbs{"forward", "backward"};
  const auto items = batch_items(verbs);
  runner::OrderedBatchCancellationSource cancellation;
  std::size_t call_count = 0U;

  // When: the first operation requests cancellation before returning success.
  const runner::OrderedBatchResult observed = runner::run_ordered_batch(
      items, cancellation,
      [&](const ::kamerton::contracts::protocol::RunnerRequest &,
          const runner::DispatchSelection &) {
        ++call_count;
        static_cast<void>(runner::cancel(cancellation));
        return runner::SingleRequestResult(0U, support::bytes("{}"));
      });

  // Then: the current operation completes and cancellation stops only the tail.
  CHECK(call_count == 1U);
  CHECK(observed.items()[0].disposition() ==
        runner::OrderedBatchItemDisposition::executed_success);
  CHECK(observed.items()[1].disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
}

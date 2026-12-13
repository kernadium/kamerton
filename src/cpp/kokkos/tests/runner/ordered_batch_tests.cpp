#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/test_assertion_support.hpp"
#include "kamerton/kokkos/runner/cancellation.hpp"
#include "kamerton/kokkos/runner/ordered_batch.hpp"

namespace runner = kamerton::kokkos::runner;

namespace {

static_assert(!std::copy_constructible<runner::SingleRequestResult>);
static_assert(std::movable<runner::SingleRequestResult>);
static_assert(!std::copy_constructible<runner::OrderedBatchItemResult>);
static_assert(std::movable<runner::OrderedBatchResult>);

[[nodiscard]] std::vector<std::byte> bytes(std::string_view value) {
  return kamerton::test::bytes_of(value);
}

[[nodiscard]] bool equal(std::span<const std::byte> actual,
                         std::string_view expected) {
  return std::ranges::equal(actual, kamerton::test::bytes_of(expected));
}

template <typename Operation>
void require_error(Operation &&operation,
                   runner::OrderedBatchErrorCode expected) {
  CHECK_NOTHROW((kamerton::test::expect_error_code<runner::OrderedBatchError>(
      std::forward<Operation>(operation), expected,
      "ordered batch did not return the expected typed refusal",
      "ordered batch did not return the expected typed refusal")));
}

class TestItem final : public runner::OrderedBatchItemPort {
public:
  explicit TestItem(std::string item_id) : item_id_(std::move(item_id)) {}

  [[nodiscard]] std::string_view item_id() const noexcept override {
    return item_id_;
  }

  void replace_identity(std::string item_id) { item_id_ = std::move(item_id); }

private:
  std::string item_id_;
};

struct PlannedResult final {
  std::uint8_t exit_code;
  bool report_published;
  std::vector<std::byte> report_bytes;
  bool cancel_after_execution = false;
  TestItem *mutate_after_execution = nullptr;
};

class TestExecutor final : public runner::OrderedBatchExecutorPort {
public:
  TestExecutor(std::vector<PlannedResult> plans,
               runner::OrderedBatchCancellationSource *cancellation = nullptr)
      : plans_(std::move(plans)), cancellation_(cancellation) {}

  [[nodiscard]] runner::SingleRequestResult
  execute(const runner::OrderedBatchItemPort &item) override {
    if (reached_.size() >= plans_.size()) {
      throw runner::OrderedBatchError(
          runner::OrderedBatchErrorCode::executor_contract_violation,
          "test executor reached an unplanned item");
    }
    reached_.emplace_back(item.item_id());
    PlannedResult &plan = plans_[reached_.size() - 1U];
    if (plan.cancel_after_execution) {
      if (cancellation_ == nullptr) {
        throw runner::OrderedBatchError(
            runner::OrderedBatchErrorCode::executor_contract_violation,
            "test executor has no cancellation source");
      }
      static_cast<void>(runner::cancel(*cancellation_));
    }
    if (plan.mutate_after_execution != nullptr) {
      plan.mutate_after_execution->replace_identity("changed");
    }
    return runner::SingleRequestResult(plan.exit_code, plan.report_published,
                                       plan.report_bytes);
  }

  [[nodiscard]] std::span<const std::string> reached() const noexcept {
    return reached_;
  }

private:
  std::vector<PlannedResult> plans_;
  runner::OrderedBatchCancellationSource *cancellation_;
  std::vector<std::string> reached_;
};

class PointerSlotMutatingExecutor final
    : public runner::OrderedBatchExecutorPort {
public:
  explicit PointerSlotMutatingExecutor(
      std::array<const runner::OrderedBatchItemPort *, 2U> &caller_items)
      : caller_items_(caller_items) {}

  [[nodiscard]] runner::SingleRequestResult
  execute(const runner::OrderedBatchItemPort &item) override {
    reached_.emplace_back(item.item_id());
    if (reached_.size() == 1U) {
      caller_items_[1U] = nullptr;
    }
    return runner::SingleRequestResult(0U, true,
                                       bytes("{\"status\":\"success\"}"));
  }

  [[nodiscard]] std::span<const std::string> reached() const noexcept {
    return reached_;
  }

private:
  std::array<const runner::OrderedBatchItemPort *, 2U> &caller_items_;
  std::vector<std::string> reached_;
};

class MovedFromResultExecutor final : public runner::OrderedBatchExecutorPort {
public:
  MovedFromResultExecutor()
      : result_(0U, true, bytes("{\"status\":\"success\"}")) {
    runner::SingleRequestResult consumed(std::move(result_));
    CHECK(equal(consumed.report_bytes(), "{\"status\":\"success\"}"));
    CHECK(result_.report_bytes().empty());
  }

  [[nodiscard]] runner::SingleRequestResult
  execute(const runner::OrderedBatchItemPort &item) override {
    reached_.emplace_back(item.item_id());
    return std::move(result_);
  }

  [[nodiscard]] std::span<const std::string> reached() const noexcept {
    return reached_;
  }

private:
  runner::SingleRequestResult result_;
  std::vector<std::string> reached_;
};

template <std::size_t Size>
[[nodiscard]] std::span<const runner::OrderedBatchItemPort *const>
items(const std::array<const runner::OrderedBatchItemPort *, Size> &values) {
  return {values.data(), values.size()};
}

} // namespace

TEST_CASE("Should preserve exact rows when every batch item succeeds") {
  // Given: two consumer-owned items and exact published result bytes.
  TestItem first("first");
  TestItem second("second:item");
  const std::array<const runner::OrderedBatchItemPort *, 2U> batch{&first,
                                                                   &second};
  TestExecutor executor({
      {0U, true, bytes("{\"item\":\"first\"}")},
      {0U, true, bytes("{\"item\":\"second\"}")},
  });
  runner::OrderedBatchCancellationSource cancellation;

  // When: the finite resident batch executes.
  const runner::OrderedBatchResult result =
      runner::run_ordered_batch(items(batch), cancellation, executor);

  // Then: execution and owned output rows preserve exact order and bytes.
  REQUIRE(executor.reached().size() == 2U);
  CHECK(executor.reached()[0U] == "first");
  CHECK(executor.reached()[1U] == "second:item");
  REQUIRE(result.items().size() == 2U);
  CHECK(result.items()[0U].item_id() == "first");
  CHECK(result.items()[0U].disposition() ==
        runner::OrderedBatchItemDisposition::executed_success);
  REQUIRE(result.items()[0U].single_request_result().has_value());
  CHECK(equal(result.items()[0U].single_request_result()->report_bytes(),
              "{\"item\":\"first\"}"));
  CHECK(result.items()[1U].item_id() == "second:item");
}

TEST_CASE("Should retain the unexecuted tail when a batch item fails") {
  // Given: success, execution-nonfinite failure, and a forbidden third call.
  TestItem first("first");
  TestItem failing("failing");
  TestItem later("later");
  const std::array<const runner::OrderedBatchItemPort *, 3U> batch{
      &first, &failing, &later};
  TestExecutor executor({
      {0U, true, bytes("{\"status\":\"success\"}")},
      {3U, true, bytes("{\"status\":\"non_finite\"}")},
  });
  runner::OrderedBatchCancellationSource cancellation;

  // When: the second consumer execution reports failure.
  const runner::OrderedBatchResult result =
      runner::run_ordered_batch(items(batch), cancellation, executor);

  // Then: that result is retained and every later identity is explicitly
  // unexecuted.
  CHECK(executor.reached().size() == 2U);
  REQUIRE(result.items().size() == 3U);
  CHECK(result.items()[1U].disposition() ==
        runner::OrderedBatchItemDisposition::executed_failure);
  REQUIRE(result.items()[1U].single_request_result().has_value());
  CHECK(result.items()[1U].single_request_result()->exit_code() == 3U);
  CHECK(result.items()[2U].item_id() == "later");
  CHECK(result.items()[2U].disposition() ==
        runner::OrderedBatchItemDisposition::not_run_after_failure);
  CHECK_FALSE(result.items()[2U].single_request_result().has_value());
}

TEST_CASE(
    "Should observe cancellation between items when an executor requests it") {
  // Given: a first item that requests cancellation while it executes.
  TestItem active("active");
  TestItem queued("queued");
  const std::array<const runner::OrderedBatchItemPort *, 2U> batch{&active,
                                                                   &queued};
  runner::OrderedBatchCancellationSource cancellation;
  TestExecutor executor({{0U, true, bytes("{\"status\":\"success\"}"), true}},
                        &cancellation);

  // When: the signal becomes visible during the first execution.
  const runner::OrderedBatchResult result =
      runner::run_ordered_batch(items(batch), cancellation, executor);

  // Then: the active item completes and only the queued tail is cancelled.
  CHECK(executor.reached().size() == 1U);
  CHECK(result.items()[0U].disposition() ==
        runner::OrderedBatchItemDisposition::executed_success);
  CHECK(result.items()[1U].item_id() == "queued");
  CHECK(result.items()[1U].disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
  CHECK_FALSE(result.items()[1U].single_request_result().has_value());
}

TEST_CASE("Should retain every admitted item when a maximum-size batch is "
          "pre-cancelled") {
  // Given: the exact finite upper bound and cancellation before execution.
  std::vector<std::unique_ptr<TestItem>> owned_items;
  std::vector<const runner::OrderedBatchItemPort *> batch;
  owned_items.reserve(1024U);
  batch.reserve(1024U);
  for (std::size_t index = 0U; index < 1024U; ++index) {
    owned_items.push_back(
        std::make_unique<TestItem>("item-" + std::to_string(index)));
    batch.push_back(owned_items.back().get());
  }
  TestExecutor executor({});
  runner::OrderedBatchCancellationSource cancellation;
  static_cast<void>(runner::cancel(cancellation));

  // When: the upper-bound envelope crosses the batch boundary.
  const runner::OrderedBatchResult result = runner::run_ordered_batch(
      {batch.data(), batch.size()}, cancellation, executor);

  // Then: the envelope is admitted, no consumer runs, and every identity is
  // retained as cancelled.
  CHECK(executor.reached().empty());
  REQUIRE(result.items().size() == 1024U);
  CHECK(result.items().front().item_id() == "item-0");
  CHECK(result.items().back().item_id() == "item-1023");
  CHECK(result.items().front().disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
  CHECK(result.items().back().disposition() ==
        runner::OrderedBatchItemDisposition::cancelled_before_execution);
}

TEST_CASE("Should refuse before consumer execution when a batch envelope is "
          "invalid") {
  // Given: an executor with no admitted calls and each invalid envelope class.
  TestItem first("first");
  TestItem duplicate("first");
  TestItem invalid("not valid");
  const std::array<const runner::OrderedBatchItemPort *, 2U> duplicates{
      &first, &duplicate};
  const std::array<const runner::OrderedBatchItemPort *, 1U> invalid_identity{
      &invalid};
  const std::array<const runner::OrderedBatchItemPort *, 1U> missing{nullptr};
  std::vector<const runner::OrderedBatchItemPort *> oversized(1025U, &first);
  TestExecutor executor({});
  runner::OrderedBatchCancellationSource cancellation;

  // When: require_error exercises the stated case inputs.
  // Then: size, presence, identity, and uniqueness are all preflighted.
  require_error(
      [&] {
        static_cast<void>(
            runner::run_ordered_batch({}, cancellation, executor));
      },
      runner::OrderedBatchErrorCode::empty_batch);
  require_error(
      [&] {
        static_cast<void>(runner::run_ordered_batch(
            {oversized.data(), oversized.size()}, cancellation, executor));
      },
      runner::OrderedBatchErrorCode::item_limit_exceeded);
  require_error(
      [&] {
        static_cast<void>(
            runner::run_ordered_batch(items(missing), cancellation, executor));
      },
      runner::OrderedBatchErrorCode::missing_item);
  require_error(
      [&] {
        static_cast<void>(runner::run_ordered_batch(items(invalid_identity),
                                                    cancellation, executor));
      },
      runner::OrderedBatchErrorCode::noncanonical_item_id);
  require_error(
      [&] {
        static_cast<void>(runner::run_ordered_batch(items(duplicates),
                                                    cancellation, executor));
      },
      runner::OrderedBatchErrorCode::duplicate_item_id);
  CHECK(executor.reached().empty());
}

TEST_CASE(
    "Should refuse before classification when consumer results are malformed") {
  // Given: unknown exit, missing success report, and inconsistent publication.
  // When: require_error exercises the stated case inputs.
  // Then: none can become an executed result row.
  require_error(
      [] { static_cast<void>(runner::SingleRequestResult(6U, false, {})); },
      runner::OrderedBatchErrorCode::invalid_single_request_result);
  require_error(
      [] { static_cast<void>(runner::SingleRequestResult(0U, false, {})); },
      runner::OrderedBatchErrorCode::invalid_single_request_result);
  require_error(
      [] {
        static_cast<void>(runner::SingleRequestResult(
            2U, false, bytes("{\"status\":\"usage_error\"}")));
      },
      runner::OrderedBatchErrorCode::invalid_single_request_result);
}

TEST_CASE("Should refuse when a consumer mutates an admitted item identity") {
  // Given: one item whose executor violates the immutable identity contract.
  TestItem item("stable");
  const std::array<const runner::OrderedBatchItemPort *, 1U> batch{&item};
  TestExecutor executor(
      {{0U, true, bytes("{\"status\":\"success\"}"), false, &item}});
  runner::OrderedBatchCancellationSource cancellation;

  // When: require_error exercises the stated case inputs.
  // Then: post-execution authentication prevents misattributed output.
  require_error(
      [&] {
        static_cast<void>(
            runner::run_ordered_batch(items(batch), cancellation, executor));
      },
      runner::OrderedBatchErrorCode::item_identity_changed);
  CHECK(executor.reached().size() == 1U);
}

TEST_CASE(
    "Should retain captured associations when caller pointer slots change") {
  // Given: two borrowed items and an executor that mutates the caller's second
  // pointer slot while the first item executes.
  TestItem first("first");
  TestItem second("second");
  std::array<const runner::OrderedBatchItemPort *, 2U> caller_items{&first,
                                                                    &second};
  PointerSlotMutatingExecutor executor(caller_items);
  runner::OrderedBatchCancellationSource cancellation;

  // When: execution crosses the consumer callback boundary.
  const runner::OrderedBatchResult result =
      runner::run_ordered_batch(items(caller_items), cancellation, executor);

  // Then: the already-admitted association, rather than the mutable caller
  // span, selects the second item.
  CHECK(caller_items[1U] == nullptr);
  REQUIRE(executor.reached().size() == 2U);
  CHECK(executor.reached()[0U] == "first");
  CHECK(executor.reached()[1U] == "second");
  REQUIRE(result.items().size() == 2U);
  CHECK(result.items()[1U].item_id() == "second");
  CHECK(result.items()[1U].disposition() ==
        runner::OrderedBatchItemDisposition::executed_success);
}

TEST_CASE("Should reauthenticate consumer results when the executor returns a "
          "moved-from value") {
  // Given: an executor that returns a formerly successful result after its
  // report storage has already moved elsewhere.
  TestItem item("item");
  const std::array<const runner::OrderedBatchItemPort *, 1U> batch{&item};
  MovedFromResultExecutor executor;
  runner::OrderedBatchCancellationSource cancellation;

  // When: require_error exercises the stated case inputs.
  // Then: boundary authentication refuses the stale scalar fields and
  // empty report before an executed result row can be returned.
  require_error(
      [&] {
        static_cast<void>(
            runner::run_ordered_batch(items(batch), cancellation, executor));
      },
      runner::OrderedBatchErrorCode::invalid_single_request_result);
  CHECK(executor.reached().size() == 1U);
}

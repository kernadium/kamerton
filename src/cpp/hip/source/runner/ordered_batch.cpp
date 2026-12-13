#include "kamerton/hip/runner/ordered_batch.hpp"

#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/runner/ordered_batch_support.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "runner_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::runner {
namespace {

[[nodiscard]] bool valid_exit_code(std::uint8_t exit_code) noexcept {
  return detail::protocol_exit_status(exit_code).has_value();
}

[[nodiscard]] bool
valid_batch_row(OrderedBatchItemDisposition disposition,
                const std::optional<SingleRequestResult> &single_request_result,
                const std::optional<RunnerErrorCode> &runner_error) {
  return ::kamerton::runner::valid_ordered_batch_row({
      .is_executed_success =
          disposition == OrderedBatchItemDisposition::executed_success,
      .is_executed_failure =
          disposition == OrderedBatchItemDisposition::executed_failure,
      .is_retained =
          disposition == OrderedBatchItemDisposition::not_run_after_failure ||
          disposition ==
              OrderedBatchItemDisposition::cancelled_before_execution,
      .has_single_result = single_request_result.has_value(),
      .single_result_succeeded = single_request_result.has_value() &&
                                 single_request_result->succeeded(),
      .has_runner_error = runner_error.has_value(),
  });
}

void validate_batch(std::span<const OrderedBatchItem> items) {
  if (items.empty() ||
      items.size() > ::kamerton::runner::maximum_ordered_batch_size) {
    throw RunnerError(RunnerErrorCode::batch_admission_failed,
                      "ordered batch must contain 1 through 1024 items");
  }
  std::set<std::string_view, std::less<>> identities;
  for (const OrderedBatchItem &item : items) {
    if (!identities.insert(item.item_id()).second) {
      throw RunnerError(RunnerErrorCode::batch_admission_failed,
                        "ordered batch item identities must be unique");
    }
  }
}

[[nodiscard]] OrderedBatchItemResult
retained_result(const OrderedBatchItem &item,
                OrderedBatchItemDisposition disposition) {
  return OrderedBatchItemResult(item.item_id(), disposition, std::nullopt,
                                std::nullopt);
}

} // namespace

SingleRequestResult::SingleRequestResult(std::uint8_t exit_code,
                                         std::vector<std::byte> report_bytes)
    : exit_code_(exit_code), report_bytes_(std::move(report_bytes)) {
  if (!valid_exit_code(exit_code_) || report_bytes_.empty()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "single-request result is not protocol-complete");
  }
}

OrderedBatchItem::OrderedBatchItem(
    std::string item_id, ::kamerton::contracts::protocol::RunnerRequest request)
    : item_id_(std::move(item_id)), request_(std::move(request)) {
  if (!::kamerton::runner::is_canonical_batch_item_id(item_id_)) {
    throw RunnerError(RunnerErrorCode::batch_admission_failed,
                      "batch item identity is not canonical");
  }
}

OrderedBatchItemResult::OrderedBatchItemResult(
    std::string item_id, OrderedBatchItemDisposition disposition,
    std::optional<SingleRequestResult> single_request_result,
    std::optional<RunnerErrorCode> runner_error)
    : item_id_(std::move(item_id)), disposition_(disposition),
      single_request_result_(std::move(single_request_result)),
      runner_error_(runner_error) {
  if (!valid_batch_row(disposition_, single_request_result_, runner_error_)) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "batch row disposition does not match its outcome");
  }
}

OrderedBatchResult::OrderedBatchResult(
    std::vector<OrderedBatchItemResult> items)
    : items_(std::move(items)) {}

bool OrderedBatchCancellationSource::is_cancellation_requested()
    const noexcept {
  return cancellation_requested_.load(std::memory_order_seq_cst);
}

OrderedBatchCancellationReceipt
cancel(OrderedBatchCancellationSource &source) noexcept {
  const bool already_requested =
      source.cancellation_requested_.exchange(true, std::memory_order_seq_cst);
  return already_requested ? OrderedBatchCancellationReceipt::already_requested
                           : OrderedBatchCancellationReceipt::newly_requested;
}

OrderedBatchResult
run_ordered_batch(std::span<const OrderedBatchItem> items,
                  const OrderedBatchCancellationSource &cancellation,
                  const std::function<SingleRequestResult(
                      const ::kamerton::contracts::protocol::RunnerRequest &,
                      const DispatchSelection &)> &execute) {
  validate_batch(items);
  if (!execute) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "ordered batch executor must be present");
  }
  std::vector<OrderedBatchItemResult> results;
  results.reserve(items.size());
  ::kamerton::runner::run_ordered_batch_loop(
      items.size(), [&] { return cancellation.is_cancellation_requested(); },
      [&](std::size_t index) {
        const OrderedBatchItem &item = items[index];
        try {
          const DispatchSelection selection = dispatch(item.request());
          SingleRequestResult outcome = execute(item.request(), selection);
          const bool succeeded = outcome.succeeded();
          results.emplace_back(
              item.item_id(),
              succeeded ? OrderedBatchItemDisposition::executed_success
                        : OrderedBatchItemDisposition::executed_failure,
              std::move(outcome), std::nullopt);
          return succeeded;
        } catch (const ::kamerton::contracts::protocol::ProtocolError &error) {
          results.emplace_back(
              item.item_id(), OrderedBatchItemDisposition::executed_failure,
              std::nullopt, detail::protocol_error_code(error.code()));
          return false;
        } catch (const RunnerError &error) {
          results.emplace_back(item.item_id(),
                               OrderedBatchItemDisposition::executed_failure,
                               std::nullopt, error.code());
          return false;
        }
      },
      [&](std::size_t index) {
        results.push_back(retained_result(
            items[index],
            OrderedBatchItemDisposition::cancelled_before_execution));
      },
      [&](std::size_t index) {
        results.push_back(retained_result(
            items[index], OrderedBatchItemDisposition::not_run_after_failure));
      });
  return OrderedBatchResult(std::move(results));
}

} // namespace kamerton::hip::runner

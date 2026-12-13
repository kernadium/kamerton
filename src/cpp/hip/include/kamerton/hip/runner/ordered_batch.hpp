#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/hip/runner/runner_error.hpp"

namespace kamerton::hip::runner {

class SingleRequestResult final {
public:
  SingleRequestResult(std::uint8_t exit_code,
                      std::vector<std::byte> report_bytes);

  [[nodiscard]] std::uint8_t exit_code() const noexcept { return exit_code_; }
  [[nodiscard]] bool succeeded() const noexcept { return exit_code_ == 0U; }
  [[nodiscard]] std::span<const std::byte> report_bytes() const noexcept {
    return report_bytes_;
  }

  friend bool operator==(const SingleRequestResult &,
                         const SingleRequestResult &) = default;

private:
  std::uint8_t exit_code_;
  std::vector<std::byte> report_bytes_;
};

class OrderedBatchItem final {
public:
  OrderedBatchItem(std::string item_id,
                   ::kamerton::contracts::protocol::RunnerRequest request);

  [[nodiscard]] const std::string &item_id() const noexcept { return item_id_; }
  [[nodiscard]] const ::kamerton::contracts::protocol::RunnerRequest &
  request() const noexcept {
    return request_;
  }

private:
  std::string item_id_;
  ::kamerton::contracts::protocol::RunnerRequest request_;
};

enum class OrderedBatchItemDisposition : std::uint8_t {
  executed_success,
  executed_failure,
  not_run_after_failure,
  cancelled_before_execution,
};

class OrderedBatchItemResult final {
public:
  OrderedBatchItemResult(
      std::string item_id, OrderedBatchItemDisposition disposition,
      std::optional<SingleRequestResult> single_request_result,
      std::optional<RunnerErrorCode> runner_error);

  [[nodiscard]] const std::string &item_id() const noexcept { return item_id_; }
  [[nodiscard]] OrderedBatchItemDisposition disposition() const noexcept {
    return disposition_;
  }
  [[nodiscard]] const std::optional<SingleRequestResult> &
  single_request_result() const noexcept {
    return single_request_result_;
  }
  [[nodiscard]] std::optional<RunnerErrorCode> runner_error() const noexcept {
    return runner_error_;
  }

private:
  std::string item_id_;
  OrderedBatchItemDisposition disposition_;
  std::optional<SingleRequestResult> single_request_result_;
  std::optional<RunnerErrorCode> runner_error_;
};

class OrderedBatchResult final {
public:
  explicit OrderedBatchResult(std::vector<OrderedBatchItemResult> items);

  [[nodiscard]] std::span<const OrderedBatchItemResult> items() const noexcept {
    return items_;
  }

private:
  std::vector<OrderedBatchItemResult> items_;
};

enum class OrderedBatchCancellationReceipt : std::uint8_t {
  newly_requested,
  already_requested,
};

class OrderedBatchCancellationSource final {
public:
  [[nodiscard]] bool is_cancellation_requested() const noexcept;

private:
  friend OrderedBatchCancellationReceipt
  cancel(OrderedBatchCancellationSource &source) noexcept;
  friend OrderedBatchResult
  run_ordered_batch(std::span<const OrderedBatchItem> items,
                    const OrderedBatchCancellationSource &cancellation,
                    const std::function<SingleRequestResult(
                        const ::kamerton::contracts::protocol::RunnerRequest &,
                        const DispatchSelection &)> &execute);
  std::atomic_bool cancellation_requested_{false};
};

/** Atomically and idempotently requests between-item cancellation. */
[[nodiscard]] OrderedBatchCancellationReceipt
cancel(OrderedBatchCancellationSource &source) noexcept;

/** Executes a finite batch in order and retains every unexecuted identity. */
[[nodiscard]] OrderedBatchResult
run_ordered_batch(std::span<const OrderedBatchItem> items,
                  const OrderedBatchCancellationSource &cancellation,
                  const std::function<SingleRequestResult(
                      const ::kamerton::contracts::protocol::RunnerRequest &,
                      const DispatchSelection &)> &execute);

} // namespace kamerton::hip::runner

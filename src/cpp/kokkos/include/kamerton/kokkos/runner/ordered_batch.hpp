#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/runner/cancellation.hpp"

namespace kamerton::kokkos::runner {

class OrderedBatchExecutorPort;
class OrderedBatchItemPort;
class OrderedBatchResult;

enum class OrderedBatchErrorCode : std::uint8_t {
  empty_batch,
  item_limit_exceeded,
  missing_item,
  noncanonical_item_id,
  duplicate_item_id,
  item_identity_changed,
  invalid_single_request_result,
  invalid_disposition,
  executor_contract_violation,
};

[[nodiscard]] std::string_view identifier(OrderedBatchErrorCode code);

class OrderedBatchError final : public std::runtime_error {
public:
  OrderedBatchError(OrderedBatchErrorCode code, std::string_view message);

  [[nodiscard]] OrderedBatchErrorCode code() const noexcept { return code_; }

private:
  OrderedBatchErrorCode code_;
};

/** Exact exit and report publication returned by one consumer execution. */
class SingleRequestResult final {
public:
  SingleRequestResult(std::uint8_t exit_code, bool report_published,
                      std::vector<std::byte> report_bytes);
  SingleRequestResult(const SingleRequestResult &) = delete;
  SingleRequestResult &operator=(const SingleRequestResult &) = delete;
  SingleRequestResult(SingleRequestResult &&source) noexcept;
  SingleRequestResult &operator=(SingleRequestResult &&source) noexcept;
  ~SingleRequestResult() = default;

  [[nodiscard]] std::uint8_t exit_code() const noexcept { return exit_code_; }
  [[nodiscard]] bool succeeded() const noexcept { return exit_code_ == 0U; }
  [[nodiscard]] bool report_published() const noexcept {
    return report_published_;
  }
  [[nodiscard]] std::span<const std::byte> report_bytes() const & noexcept {
    return report_bytes_;
  }
  [[nodiscard]] std::span<const std::byte> report_bytes() const && = delete;

private:
  friend OrderedBatchResult
  run_ordered_batch(std::span<const OrderedBatchItemPort *const> items,
                    const OrderedBatchCancellationSource &cancellation,
                    OrderedBatchExecutorPort &executor);

  void authenticate() const;

  std::uint8_t exit_code_;
  bool report_published_;
  std::vector<std::byte> report_bytes_;
};

/** Consumer-owned immutable association between an item and ordinary work. */
class OrderedBatchItemPort
    : public ::kamerton::configuration::PolymorphicPortBase {
public:
  [[nodiscard]] virtual std::string_view item_id() const noexcept = 0;
};

/** Consumer-owned execution boundary; route realization stays outside batch. */
class OrderedBatchExecutorPort
    : public ::kamerton::configuration::PolymorphicPortBase {
public:
  [[nodiscard]] virtual SingleRequestResult
  execute(const OrderedBatchItemPort &item) = 0;
};

enum class OrderedBatchItemDisposition : std::uint8_t {
  executed_success,
  executed_failure,
  not_run_after_failure,
  cancelled_before_execution,
};

class OrderedBatchItemResult final {
public:
  OrderedBatchItemResult(const OrderedBatchItemResult &) = delete;
  OrderedBatchItemResult &operator=(const OrderedBatchItemResult &) = delete;
  OrderedBatchItemResult(OrderedBatchItemResult &&) noexcept = default;
  OrderedBatchItemResult &
  operator=(OrderedBatchItemResult &&) noexcept = default;
  ~OrderedBatchItemResult() = default;

  [[nodiscard]] const std::string &item_id() const & noexcept {
    return item_id_;
  }
  [[nodiscard]] const std::string &item_id() const && = delete;
  [[nodiscard]] OrderedBatchItemDisposition disposition() const noexcept {
    return disposition_;
  }
  [[nodiscard]] const std::optional<SingleRequestResult> &
  single_request_result() const & noexcept {
    return single_request_result_;
  }
  [[nodiscard]] const std::optional<SingleRequestResult> &
  single_request_result() const && = delete;

private:
  friend class OrderedBatchResult;
  friend OrderedBatchResult
  run_ordered_batch(std::span<const OrderedBatchItemPort *const> items,
                    const OrderedBatchCancellationSource &cancellation,
                    OrderedBatchExecutorPort &executor);

  OrderedBatchItemResult(
      std::string item_id, OrderedBatchItemDisposition disposition,
      std::optional<SingleRequestResult> single_request_result);

  std::string item_id_;
  OrderedBatchItemDisposition disposition_;
  std::optional<SingleRequestResult> single_request_result_;
};

class OrderedBatchResult final {
public:
  OrderedBatchResult(const OrderedBatchResult &) = delete;
  OrderedBatchResult &operator=(const OrderedBatchResult &) = delete;
  OrderedBatchResult(OrderedBatchResult &&) noexcept = default;
  OrderedBatchResult &operator=(OrderedBatchResult &&) noexcept = default;
  ~OrderedBatchResult() = default;

  [[nodiscard]] std::span<const OrderedBatchItemResult>
  items() const & noexcept {
    return items_;
  }
  [[nodiscard]] std::span<const OrderedBatchItemResult>
  items() const && = delete;

private:
  friend OrderedBatchResult
  run_ordered_batch(std::span<const OrderedBatchItemPort *const> items,
                    const OrderedBatchCancellationSource &cancellation,
                    OrderedBatchExecutorPort &executor);

  explicit OrderedBatchResult(std::vector<OrderedBatchItemResult> items);

  std::vector<OrderedBatchItemResult> items_;
};

/** Executes a finite admitted batch in order through one consumer port. */
[[nodiscard]] OrderedBatchResult
run_ordered_batch(std::span<const OrderedBatchItemPort *const> items,
                  const OrderedBatchCancellationSource &cancellation,
                  OrderedBatchExecutorPort &executor);

} // namespace kamerton::kokkos::runner

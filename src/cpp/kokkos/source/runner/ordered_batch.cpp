#include "kamerton/kokkos/runner/ordered_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/runner/ordered_batch_support.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner {
namespace {

struct ValidatedBatch final {
  std::vector<const OrderedBatchItemPort *> items;
  std::vector<std::string> identities;
};

[[nodiscard]] ValidatedBatch
validate_batch(std::span<const OrderedBatchItemPort *const> items) {
  if (items.empty()) {
    throw OrderedBatchError(OrderedBatchErrorCode::empty_batch,
                            "ordered batch must be nonempty");
  }
  if (items.size() > ::kamerton::runner::maximum_ordered_batch_size) {
    throw OrderedBatchError(OrderedBatchErrorCode::item_limit_exceeded,
                            "ordered batch item limit was exceeded");
  }
  ValidatedBatch batch{
      .items =
          std::vector<const OrderedBatchItemPort *>(items.begin(), items.end()),
      .identities = {},
  };
  std::set<std::string, std::less<>> unique_identities;
  batch.identities.reserve(batch.items.size());
  for (const OrderedBatchItemPort *const item : batch.items) {
    if (item == nullptr) {
      throw OrderedBatchError(OrderedBatchErrorCode::missing_item,
                              "ordered batch item port is missing");
    }
    const std::string_view identity = item->item_id();
    if (!::kamerton::runner::is_canonical_batch_item_id(identity)) {
      throw OrderedBatchError(OrderedBatchErrorCode::noncanonical_item_id,
                              "ordered batch item identity is not canonical");
    }
    if (!unique_identities.emplace(identity).second) {
      throw OrderedBatchError(OrderedBatchErrorCode::duplicate_item_id,
                              "ordered batch item identities are not unique");
    }
    batch.identities.emplace_back(identity);
  }
  return batch;
}

void authenticate_identity(const OrderedBatchItemPort &item,
                           std::string_view frozen_identity) {
  if (item.item_id() != frozen_identity) {
    throw OrderedBatchError(
        OrderedBatchErrorCode::item_identity_changed,
        "ordered batch item identity changed after admission");
  }
}

} // namespace

std::string_view identifier(OrderedBatchErrorCode code) {
  static constexpr auto names = std::to_array<std::string_view>({
      "empty_batch",
      "item_limit_exceeded",
      "missing_item",
      "noncanonical_item_id",
      "duplicate_item_id",
      "item_identity_changed",
      "invalid_single_request_result",
      "invalid_disposition",
      "executor_contract_violation",
  });
  return ::kamerton::configuration::enum_name<
      OrderedBatchErrorCode::executor_contract_violation>(
      code, names, "ordered-batch error code is outside the registry");
}

OrderedBatchError::OrderedBatchError(OrderedBatchErrorCode code,
                                     std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {
  static_cast<void>(identifier(code));
}

SingleRequestResult::SingleRequestResult(std::uint8_t exit_code,
                                         bool report_published,
                                         std::vector<std::byte> report_bytes)
    : exit_code_(exit_code), report_published_(report_published),
      report_bytes_(std::move(report_bytes)) {
  authenticate();
}

SingleRequestResult::SingleRequestResult(SingleRequestResult &&source) noexcept
    : exit_code_(source.exit_code_),
      report_published_(source.report_published_),
      report_bytes_(std::move(source.report_bytes_)) {
  source.exit_code_ = 6U;
  source.report_published_ = false;
  source.report_bytes_.clear();
}

SingleRequestResult &
SingleRequestResult::operator=(SingleRequestResult &&source) noexcept {
  if (this != &source) {
    exit_code_ = source.exit_code_;
    report_published_ = source.report_published_;
    report_bytes_ = std::move(source.report_bytes_);
    source.exit_code_ = 6U;
    source.report_published_ = false;
    source.report_bytes_.clear();
  }
  return *this;
}

void SingleRequestResult::authenticate() const {
  const bool has_report = !report_bytes_.empty();
  if (exit_code_ > 5U || report_published_ != has_report ||
      (exit_code_ == 0U && !report_published_)) {
    throw OrderedBatchError(
        OrderedBatchErrorCode::invalid_single_request_result,
        "single-request result is not an admitted process outcome");
  }
}

OrderedBatchItemResult::OrderedBatchItemResult(
    std::string item_id, OrderedBatchItemDisposition disposition,
    std::optional<SingleRequestResult> single_request_result)
    : item_id_(std::move(item_id)), disposition_(disposition),
      single_request_result_(std::move(single_request_result)) {
  const bool valid_row = ::kamerton::runner::valid_ordered_batch_row({
      .is_executed_success =
          disposition_ == OrderedBatchItemDisposition::executed_success,
      .is_executed_failure =
          disposition_ == OrderedBatchItemDisposition::executed_failure,
      .is_retained =
          disposition_ == OrderedBatchItemDisposition::not_run_after_failure ||
          disposition_ ==
              OrderedBatchItemDisposition::cancelled_before_execution,
      .has_single_result = single_request_result_.has_value(),
      .single_result_succeeded = single_request_result_.has_value() &&
                                 single_request_result_->succeeded(),
      .has_runner_error = false,
  });
  if (!::kamerton::runner::is_canonical_batch_item_id(item_id_) || !valid_row) {
    throw OrderedBatchError(OrderedBatchErrorCode::invalid_disposition,
                            "ordered batch result row is inconsistent");
  }
}

OrderedBatchResult::OrderedBatchResult(
    std::vector<OrderedBatchItemResult> items)
    : items_(std::move(items)) {}

OrderedBatchResult
run_ordered_batch(std::span<const OrderedBatchItemPort *const> items,
                  const OrderedBatchCancellationSource &cancellation,
                  OrderedBatchExecutorPort &executor) {
  const ValidatedBatch batch = validate_batch(items);
  std::vector<OrderedBatchItemResult> results;
  results.reserve(batch.items.size());
  ::kamerton::runner::run_ordered_batch_loop(
      batch.items.size(),
      [&] { return cancellation.is_cancellation_requested(); },
      [&](std::size_t index) {
        const OrderedBatchItemPort &item = *batch.items[index];
        authenticate_identity(item, batch.identities[index]);
        SingleRequestResult single = executor.execute(item);
        single.authenticate();
        authenticate_identity(item, batch.identities[index]);
        const bool succeeded = single.succeeded();
        results.push_back(OrderedBatchItemResult(
            batch.identities[index],
            succeeded ? OrderedBatchItemDisposition::executed_success
                      : OrderedBatchItemDisposition::executed_failure,
            std::optional<SingleRequestResult>(std::move(single))));
        return succeeded;
      },
      [&](std::size_t index) {
        results.push_back(OrderedBatchItemResult(
            batch.identities[index],
            OrderedBatchItemDisposition::cancelled_before_execution,
            std::nullopt));
      },
      [&](std::size_t index) {
        results.push_back(OrderedBatchItemResult(
            batch.identities[index],
            OrderedBatchItemDisposition::not_run_after_failure, std::nullopt));
      });
  return OrderedBatchResult(std::move(results));
}

} // namespace kamerton::kokkos::runner

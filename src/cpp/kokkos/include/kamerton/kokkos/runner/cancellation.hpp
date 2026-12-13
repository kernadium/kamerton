#pragma once

#include <atomic>
#include <cstdint>

namespace kamerton::kokkos::runner {

enum class OrderedBatchCancellationReceipt : std::uint8_t {
  newly_requested,
  already_requested,
};

/** One-way cancellation authority shared by an ordered runner and its caller.
 */
class OrderedBatchCancellationSource final {
public:
  OrderedBatchCancellationSource() = default;

  [[nodiscard]] bool is_cancellation_requested() const noexcept;

private:
  friend OrderedBatchCancellationReceipt
  cancel(OrderedBatchCancellationSource &source) noexcept;

  std::atomic_bool cancellation_requested_{false};
};

/** Atomically and idempotently requests cancellation between batch items. */
[[nodiscard]] OrderedBatchCancellationReceipt
cancel(OrderedBatchCancellationSource &source) noexcept;

} // namespace kamerton::kokkos::runner

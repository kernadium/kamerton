#include "kamerton/kokkos/runner/cancellation.hpp"

#include <atomic>

namespace kamerton::kokkos::runner {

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

} // namespace kamerton::kokkos::runner

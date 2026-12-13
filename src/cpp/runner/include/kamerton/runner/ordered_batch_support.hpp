#pragma once

#include <cstddef>

namespace kamerton::runner {

/** Closed PROTOCOL-001 maximum item count for one ordered batch request. */
inline constexpr std::size_t maximum_ordered_batch_size = 1024U;

/** Normalized outcome flags for checking ordered-batch row disposition
 * invariants. */
struct OrderedBatchRowFlags final {
  bool is_executed_success = false;
  bool is_executed_failure = false;
  bool is_retained = false;
  bool has_single_result = false;
  bool single_result_succeeded = false;
  bool has_runner_error = false;
};

/** Returns true iff an ordered-batch row's disposition matches its retained
 * single-request or runner-error outcome. */
[[nodiscard]] constexpr bool
valid_ordered_batch_row(const OrderedBatchRowFlags &flags) noexcept {
  const bool executed = flags.is_executed_success || flags.is_executed_failure;
  const bool has_outcome = flags.has_single_result || flags.has_runner_error;
  const bool outcomes_are_exclusive =
      !flags.has_single_result || !flags.has_runner_error;
  const bool result_succeeded =
      flags.has_single_result && flags.single_result_succeeded;
  const bool success_matches = flags.is_executed_success == result_succeeded;
  return executed == has_outcome && outcomes_are_exclusive && success_matches &&
         (executed || flags.is_retained);
}

/** Execute an admitted ordered batch sequentially with monotonic
 * cancellation-before-execution and fail-stop tail retention. */
template <typename IsCancelled, typename ExecuteItem, typename OnCancelled,
          typename OnNotRunAfterFailure>
void run_ordered_batch_loop(
    std::size_t count, const IsCancelled &is_cancelled,
    const ExecuteItem &execute_item, const OnCancelled &on_cancelled,
    const OnNotRunAfterFailure &on_not_run_after_failure) {
  bool stopped = false;
  bool cancelled = false;
  for (std::size_t index = 0U; index < count; ++index) {
    if (stopped) {
      on_not_run_after_failure(index);
      continue;
    }
    if (cancelled || is_cancelled()) {
      cancelled = true;
      on_cancelled(index);
      continue;
    }
    stopped = !execute_item(index);
  }
}

} // namespace kamerton::runner

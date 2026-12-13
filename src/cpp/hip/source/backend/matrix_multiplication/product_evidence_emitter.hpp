#pragma once

#include <cstddef>
#include <functional>
#include <mutex>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <syncstream>
#include <utility>

#include "../hip_device/hip_device_types.hpp"

namespace kamerton::hip::backend::detail {

/** Exact non-contract product lines, once per process. Derived resource
 * allowance: 512 KiB is half the harness's 1 MiB stream-capture
 * bound, leaving room for other diagnostics. Reconsider this resource allowance
 * if that capture bound or the distinct-product inventory changes; never
 * silently drop unseen evidence. */
class ProductEvidenceEmitter final {
public:
  static constexpr std::size_t maximum_unique_bytes = std::size_t{512U} * 1024U;

  /** Synchronizes and writes a distinct product record only until its exact
   * formatted line is committed by a successful write. Completion runs outside
   * the mutex so concurrent callers do not serialize on a device wait. */
  template <typename Complete>
  bool emit_once(std::string_view line, std::ostream &destination,
                 Complete &&complete) {
    {
      const std::scoped_lock lock(mutex_);
      if (lines_.contains(line)) {
        return false;
      }
    }
    std::forward<Complete>(complete)();
    const std::scoped_lock lock(mutex_);
    if (lines_.contains(line)) {
      return false;
    }
    write_and_commit_locked(line, destination);
    return true;
  }

private:
  void write_and_commit_locked(std::string_view line,
                               std::ostream &destination) {
    if (line.size() > maximum_unique_bytes - unique_bytes_) {
      throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                               "BF16 product evidence byte budget exhausted");
    }
    if (!destination) {
      throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                               "BF16 product evidence stream failed");
    }
    try {
      std::osyncstream output(destination);
      output << line;
      output.emit();
      if (!output) {
        throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                                 "BF16 product evidence stream failed");
      }
    } catch (const std::ios_base::failure &) {
      throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                               "BF16 product evidence stream failed");
    }
    // Failed writes are not remembered: a later healthy destination must still
    // receive this distinct line. The lock covers emission and retention.
    lines_.emplace(line);
    unique_bytes_ += line.size();
  }

  std::mutex mutex_;
  std::set<std::string, std::less<>> lines_;
  std::size_t unique_bytes_ = 0U;
};

} // namespace kamerton::hip::backend::detail

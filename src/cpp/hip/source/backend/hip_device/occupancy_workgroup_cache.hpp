#pragma once

#include <cstdint>
#include <optional>
#include <utility>

namespace kamerton::hip::backend::detail {

/** One cached device-specific workgroup size. The typed launcher owns one
 * thread-local instance per kernel; every lookup authenticates the current
 * device and returns a validated size or throws.
 */
class OccupancyWorkgroupCache final {
public:
  template <typename OccupancyQuery>
  [[nodiscard]] std::uint32_t workgroup_size_for(int device_ordinal,
                                                 OccupancyQuery &&query) {
    if (entry_ && entry_->device_ordinal == device_ordinal) {
      return entry_->workgroup_size;
    }
    const std::uint32_t workgroup_size = std::forward<OccupancyQuery>(query)();
    entry_ = Entry{
        .device_ordinal = device_ordinal,
        .workgroup_size = workgroup_size,
    };
    return workgroup_size;
  }

private:
  struct Entry final {
    int device_ordinal;
    std::uint32_t workgroup_size;
  };
  std::optional<Entry> entry_;
};

} // namespace kamerton::hip::backend::detail

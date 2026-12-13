#include "roof_probe/statistics.hpp"

#include "common.hpp"
#include "roof_probe/errors.hpp"

namespace kamerton::roof_probe {

std::uint64_t checked_product(const std::span<const std::uint64_t> factors) {
  return ::kamerton::hardware_limits::checked_product(
      std::vector<std::uint64_t>(factors.begin(), factors.end()));
}

std::uint64_t
elapsed_monotonic_raw_nanoseconds(const std::uint64_t start_nanoseconds,
                                  const std::uint64_t stop_nanoseconds) {
  if (stop_nanoseconds <= start_nanoseconds) {
    throw ProbeError(
        "host monotonic raw clock produced a non-positive duration");
  }
  return stop_nanoseconds - start_nanoseconds;
}

} // namespace kamerton::roof_probe

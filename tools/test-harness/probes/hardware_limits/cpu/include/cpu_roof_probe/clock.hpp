#pragma once
#include "cpu_roof_probe/errors.hpp"
#include <cstdint>
#include <time.h>
namespace kamerton::cpu_roof_probe {
[[nodiscard]] inline std::uint64_t monotonic_raw_nanoseconds() {
  struct timespec value{};
  if (::clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0) {
    throw ProbeError("cannot read CLOCK_MONOTONIC_RAW");
  }
  return (static_cast<std::uint64_t>(value.tv_sec) * 1'000'000'000U) +
         static_cast<std::uint64_t>(value.tv_nsec);
}

} // namespace kamerton::cpu_roof_probe

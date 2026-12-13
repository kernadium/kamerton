#pragma once

#include <cstdint>
#include <span>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

[[nodiscard]] std::uint64_t
checked_product(std::span<const std::uint64_t> factors);
[[nodiscard]] std::uint64_t
elapsed_monotonic_raw_nanoseconds(std::uint64_t start_nanoseconds,
                                  std::uint64_t stop_nanoseconds);
using hardware_limits::derive_sample_series;
using hardware_limits::sgemm_operations_per_iteration;

} // namespace kamerton::roof_probe

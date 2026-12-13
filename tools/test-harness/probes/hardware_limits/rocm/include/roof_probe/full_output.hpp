#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

// Independent analytic oracle: dense all-one operands, FP32 accumulation.
[[nodiscard]] std::vector<std::byte>
expected_compute_output(const ProbeSettings &settings);
[[nodiscard]] std::vector<std::byte>
poisoned_compute_output(const ProbeSettings &settings);
[[nodiscard]] std::string
require_complete_output(std::span<const std::byte> observed,
                        std::span<const std::byte> expected);

} // namespace kamerton::roof_probe

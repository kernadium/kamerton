#pragma once

#include "roof_probe/types.hpp"

namespace kamerton::roof_probe {

[[nodiscard]] ComputeMeasurement
measure_compute_roof(const ProbeSettings &settings);
[[nodiscard]] BandwidthMeasurement
measure_bandwidth_roof(const ProbeSettings &settings);

} // namespace kamerton::roof_probe

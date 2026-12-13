#pragma once

#include "cpu_roof_probe/types.hpp"

namespace kamerton::cpu_roof_probe {

using hardware_limits::checked_product;
using hardware_limits::derive_sample_series;
using hardware_limits::sgemm_operations_per_iteration;
[[nodiscard]] ComputeMeasurement
measure_compute(const ProbeSettings &settings,
                RuntimeIdentity &runtime_identity);
[[nodiscard]] BandwidthMeasurement
measure_memory_bandwidth(const ProbeSettings &settings,
                         const CpuIdentity &cpu_identity);

namespace testing {
using MemoryAdvice = int (*)(void *, std::size_t, int);
// Exercise the actual allocation/cleanup guard without a timed copy workload.
void allocate_bandwidth_buffer(std::uint64_t byte_count, MemoryAdvice advice);
} // namespace testing
} // namespace kamerton::cpu_roof_probe

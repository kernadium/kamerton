#pragma once

#include <cstdint>
#include <utility>

#include "roof_probe/gpu_errors.hpp"
#include "roof_probe/gpu_resources.hpp"
#include "roof_probe/sha256.hpp"
#include "roof_probe/statistics.hpp"

namespace kamerton::roof_probe {

// Measure host elapsed time through completion across native GEMM and copy
// samples. On gfx1151 / ROCm 10.1 / kernel 7.3.6, HIP event durations read
// 0 ms; bracketing synchronized stream work with CLOCK_MONOTONIC_RAW uses the
// same host clock as the CPU probe.
template <typename Operation>
[[nodiscard]] std::uint64_t time_completed_work(const HipStream &stream,
                                                const std::uint32_t iterations,
                                                Operation operation) {
  check_hip(hipDeviceSynchronize(), "synchronize before probe sample");
  const std::uint64_t start_nanoseconds = monotonic_raw_nanoseconds();
  for (std::uint32_t iteration = 0; iteration < iterations; ++iteration) {
    operation();
  }
  check_hip(hipStreamSynchronize(stream.get()),
            "synchronize after probe sample");
  const std::uint64_t stop_nanoseconds = monotonic_raw_nanoseconds();
  return elapsed_monotonic_raw_nanoseconds(start_nanoseconds, stop_nanoseconds);
}

struct VerifiedGpuSamples final {
  RawSampleSeries samples;
  CompleteOutputWitness witness;
};

// Both probes poison, execute and verify every warmup and every full sample.
template <typename Poison, typename Operation>
[[nodiscard]] VerifiedGpuSamples measure_verified_gpu_samples(
    const ProbeSettings &settings, const HipStream &stream,
    const DeviceBuffer &output, const std::vector<std::byte> &expected,
    const std::uint32_t iterations, const std::uint64_t work_per_iteration,
    Poison poison, Operation operation) {
  for (std::uint32_t iteration = 0; iteration < settings.warmup_iterations;
       ++iteration) {
    poison();
    operation();
    static_cast<void>(validate_device_output(stream, output, expected));
  }
  std::vector<std::uint64_t> durations;
  std::vector<std::string> hashes;
  durations.reserve(settings.sample_count);
  hashes.reserve(settings.sample_count);
  for (std::uint32_t sample = 0; sample < settings.sample_count; ++sample) {
    poison();
    durations.push_back(time_completed_work(stream, iterations, operation));
    hashes.push_back(validate_device_output(stream, output, expected));
  }
  return {
      .samples = derive_sample_series(settings.warmup_iterations, iterations,
                                      work_per_iteration, std::move(durations)),
      .witness =
          {
              .validated_sample_count = settings.sample_count,
              .expected_output_sha256 = sha256_bytes(expected),
              .observed_output_sha256 = std::move(hashes),
          },
  };
}

} // namespace kamerton::roof_probe

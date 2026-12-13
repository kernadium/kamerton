#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "roof_probe/errors.hpp"
#include "roof_probe/full_output.hpp"
#include "roof_probe/gpu_errors.hpp"
#include "roof_probe/gpu_resources.hpp"
#include "roof_probe/gpu_sampling.hpp"
#include "roof_probe/measurements.hpp"
#include "roof_probe/sha256.hpp"
#include "roof_probe/statistics.hpp"

namespace kamerton::roof_probe {
namespace {

void enqueue_copy(const HipStream &stream, const DeviceBuffer &source,
                  const DeviceBuffer &destination) {
  check_hip(hipMemcpyAsync(destination.data(), source.data(),
                           source.byte_count(), hipMemcpyDeviceToDevice,
                           stream.get()),
            "hipMemcpyAsync device-to-device");
}

void poison_destination(const HipStream &stream,
                        DeviceBuffer const &destination) {
  // A partial copy, including one that preserves the endpoints, must fail.
  check_hip(hipMemsetAsync(destination.data(), 0xa5, destination.byte_count(),
                           stream.get()),
            "poison every destination byte");
  check_hip(hipStreamSynchronize(stream.get()),
            "finish complete destination poisoning");
}

} // namespace

BandwidthMeasurement measure_bandwidth_roof(const ProbeSettings &settings) {
  if (settings.bandwidth_buffer_bytes >
      std::numeric_limits<std::size_t>::max()) {
    throw ProbeError("full-copy witness exceeds the host address range");
  }
  DeviceBuffer source(settings.bandwidth_buffer_bytes);
  DeviceBuffer destination(settings.bandwidth_buffer_bytes);
  const std::vector<std::byte> expected(
      static_cast<std::size_t>(settings.bandwidth_buffer_bytes),
      std::byte{0x5a});
  HipStream stream;
  check_hip(
      hipMemsetAsync(source.data(), 0x5a, source.byte_count(), stream.get()),
      "initialize complete copy source");
  const std::uint64_t traffic_factors[] = {2, settings.bandwidth_buffer_bytes};
  auto measured = measure_verified_gpu_samples(
      settings, stream, destination, expected,
      settings.bandwidth_iterations_per_sample,
      checked_product(traffic_factors),
      [&] { poison_destination(stream, destination); },
      [&] { enqueue_copy(stream, source, destination); });
  return BandwidthMeasurement{
      .samples = std::move(measured.samples),
      .witness = std::move(measured.witness),
  };
}

} // namespace kamerton::roof_probe

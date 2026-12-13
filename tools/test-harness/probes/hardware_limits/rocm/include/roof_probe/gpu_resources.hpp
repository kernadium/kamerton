#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "roof_probe/gpu_errors.hpp"

namespace kamerton::roof_probe {

class DeviceBuffer final {
public:
  explicit DeviceBuffer(std::uint64_t byte_count);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer(DeviceBuffer &&) = delete;
  DeviceBuffer &operator=(DeviceBuffer &&) = delete;

  [[nodiscard]] void *data() const noexcept;
  [[nodiscard]] std::size_t byte_count() const noexcept;

private:
  void *pointer_ = nullptr;
  std::size_t byte_count_ = 0;
};

class HipStream final {
public:
  HipStream();
  ~HipStream();
  HipStream(const HipStream &) = delete;
  HipStream &operator=(const HipStream &) = delete;
  HipStream(HipStream &&) = delete;
  HipStream &operator=(HipStream &&) = delete;

  [[nodiscard]] hipStream_t get() const noexcept;

private:
  hipStream_t stream_ = nullptr;
};

// Host monotonic raw clock reading used to measure host elapsed time through
// stream completion. On gfx1151 / ROCm 10.1 / kernel 7.3.6, HIP event durations
// read 0 ms.
[[nodiscard]] std::uint64_t monotonic_raw_nanoseconds();

class RocblasHandle final {
public:
  explicit RocblasHandle(hipStream_t stream);
  ~RocblasHandle();
  RocblasHandle(const RocblasHandle &) = delete;
  RocblasHandle &operator=(const RocblasHandle &) = delete;
  RocblasHandle(RocblasHandle &&) = delete;
  RocblasHandle &operator=(RocblasHandle &&) = delete;

  [[nodiscard]] rocblas_handle get() const noexcept;

private:
  rocblas_handle handle_ = nullptr;
};

// Complete post-sample readback is shared by compute and copy, outside timing.
[[nodiscard]] std::string
validate_device_output(const HipStream &stream, const DeviceBuffer &output,
                       const std::vector<std::byte> &expected);

} // namespace kamerton::roof_probe

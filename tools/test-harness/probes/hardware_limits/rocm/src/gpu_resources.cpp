#include "roof_probe/gpu_resources.hpp"

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <limits>

#include "roof_probe/errors.hpp"
#include "roof_probe/full_output.hpp"
#include "roof_probe/gpu_errors.hpp"

namespace kamerton::roof_probe {

DeviceBuffer::DeviceBuffer(const std::uint64_t byte_count) {
  if (byte_count == 0 || byte_count > std::numeric_limits<std::size_t>::max()) {
    throw ProbeError(
        "device allocation byte count is outside the host address range");
  }
  byte_count_ = static_cast<std::size_t>(byte_count);
  check_hip(hipMalloc(&pointer_, byte_count_), "hipMalloc");
}

DeviceBuffer::~DeviceBuffer() {
  if (pointer_ != nullptr) {
    static_cast<void>(hipFree(pointer_));
  }
}

void *DeviceBuffer::data() const noexcept { return pointer_; }

std::size_t DeviceBuffer::byte_count() const noexcept { return byte_count_; }

HipStream::HipStream() {
  check_hip(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
            "hipStreamCreateWithFlags");
}

HipStream::~HipStream() {
  if (stream_ != nullptr) {
    static_cast<void>(hipStreamDestroy(stream_));
  }
}

hipStream_t HipStream::get() const noexcept { return stream_; }

std::uint64_t monotonic_raw_nanoseconds() {
  struct timespec value{};
  if (::clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0) {
    throw ProbeError("cannot read CLOCK_MONOTONIC_RAW");
  }
  return (static_cast<std::uint64_t>(value.tv_sec) * 1'000'000'000U) +
         static_cast<std::uint64_t>(value.tv_nsec);
}

RocblasHandle::RocblasHandle(hipStream_t stream) {
  check_rocblas(rocblas_create_handle(&handle_), "rocblas_create_handle");
  try {
    check_rocblas(rocblas_set_stream(handle_, stream), "rocblas_set_stream");
  } catch (...) {
    static_cast<void>(rocblas_destroy_handle(handle_));
    handle_ = nullptr;
    throw;
  }
}

RocblasHandle::~RocblasHandle() {
  if (handle_ != nullptr) {
    static_cast<void>(rocblas_destroy_handle(handle_));
  }
}

rocblas_handle RocblasHandle::get() const noexcept { return handle_; }

std::string validate_device_output(const HipStream &stream,
                                   const DeviceBuffer &output,
                                   const std::vector<std::byte> &expected) {
  std::vector<std::byte> observed(expected.size());
  check_hip(hipMemcpyAsync(observed.data(), output.data(), observed.size(),
                           hipMemcpyDeviceToHost, stream.get()),
            "read complete probe output");
  check_hip(hipStreamSynchronize(stream.get()),
            "finish complete probe readback");
  return require_complete_output(observed, expected);
}

} // namespace kamerton::roof_probe

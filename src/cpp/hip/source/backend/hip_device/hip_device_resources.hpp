#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "../device_storage/device_compute_pointer.hpp"
#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../optimizer_device/optimizer_device_port.hpp"
#include "hip_device_executor.hpp"

namespace kamerton::hip::backend::detail {

// The actual graph buffer boundary, not a caller's declared transfer label.
// Thread-local because each sequence issues its host calls on one thread;
// concurrently running executors on other threads cannot contaminate it.
[[nodiscard]] inline DeviceTransferLedger &graph_transfer_ledger() {
  static thread_local DeviceTransferLedger ledger;
  return ledger;
}

inline void record_graph_transfer(DeviceTransferKind kind, std::size_t bytes) {
  const auto index = std::to_underlying(kind);
  ++graph_transfer_ledger().transfer_count.at(index);
  graph_transfer_ledger().byte_count.at(index) += bytes;
}

inline void require_hip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                             std::string("HIP failure in ") +
                                 std::string(operation) + ": " +
                                 hipGetErrorString(status));
  }
}

template <typename Element> class DeviceBuffer final {
public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    if (count == 0U ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "device-buffer extent is invalid");
    }
    void *allocation = nullptr;
    require_hip(hipMalloc(&allocation, byte_count()), "hipMalloc");
    ++graph_transfer_ledger().allocations;
    pointer_ = static_cast<Element *>(allocation);
  }

  ~DeviceBuffer() {
    if (pointer_ != nullptr) {
      static_cast<void>(hipFree(pointer_));
    }
  }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  DeviceBuffer(DeviceBuffer &&other) noexcept
      : pointer_(std::exchange(other.pointer_, nullptr)),
        count_(std::exchange(other.count_, 0U)) {}

  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      if (pointer_ != nullptr) {
        static_cast<void>(hipFree(pointer_));
      }
      pointer_ = std::exchange(other.pointer_, nullptr);
      count_ = std::exchange(other.count_, 0U);
    }
    return *this;
  }

  [[nodiscard]] Element *data() noexcept { return pointer_; }
  [[nodiscard]] const Element *data() const noexcept { return pointer_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }

  /** Enqueue byte-zeroing while retaining the caller's exact failure label. */
  void zero(hipStream_t stream, std::string_view operation) {
    require_hip(hipMemsetAsync(pointer_, 0, byte_count(), stream), operation);
  }

  void upload(std::span<const Element> values, hipStream_t stream) {
    if (values.size() != count_) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "device upload extent differs from buffer");
    }
    require_hip(hipMemcpyAsync(pointer_, values.data(), byte_count(),
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync host-to-device");
    record_graph_transfer(DeviceTransferKind::state_admission_upload,
                          byte_count());
  }

  void download(std::span<Element> values, hipStream_t stream) const {
    if (values.size() != count_) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "device download extent differs from buffer");
    }
    require_hip(hipMemcpyAsync(values.data(), pointer_, byte_count(),
                               hipMemcpyDeviceToHost, stream),
                "hipMemcpyAsync device-to-host");
    record_graph_transfer(DeviceTransferKind::diagnostic_download,
                          byte_count());
  }

  /** Downloads a single-element buffer with caller-specific extent errors. */
  void download_scalar(std::span<Element> values, hipStream_t stream,
                       std::string_view mismatch_message) const {
    if (values.size() != 1U) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               mismatch_message);
    }
    download(values, stream);
  }

private:
  [[nodiscard]] std::size_t byte_count() const noexcept {
    return count_ * sizeof(Element);
  }

  Element *pointer_ = nullptr;
  std::size_t count_ = 0U;
};

template <auto Destroy> struct DeviceHandleDeleter final {
  template <typename Handle> void operator()(Handle handle) const noexcept {
    static_cast<void>(Destroy(handle));
  }
};

template <typename Handle, auto Destroy>
using OwnedDeviceHandle = std::unique_ptr<std::remove_pointer_t<Handle>,
                                          DeviceHandleDeleter<Destroy>>;

enum class StreamWaitKind : std::uint8_t {
  general,
  prediction_readback,
};

using DirectStreamWait = void (*)(hipStream_t);
using StreamCompletionWait = void (*)(hipStream_t, StreamWaitKind,
                                      DirectStreamWait);

[[nodiscard]] std::atomic<StreamCompletionWait> &
stream_completion_wait_slot() noexcept;

class Stream final {
public:
  Stream() {
    hipStream_t created = nullptr;
    require_hip(hipStreamCreate(&created), "hipStreamCreate");
    handle_.reset(created);
  }

  ~Stream() = default;
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  Stream(Stream &&) = delete;
  Stream &operator=(Stream &&) = delete;

  [[nodiscard]] hipStream_t get() const noexcept { return handle_.get(); }

  void synchronize(StreamWaitKind kind = StreamWaitKind::general) const {
    const auto direct = [](hipStream_t target) {
      require_hip(hipStreamSynchronize(target), "hipStreamSynchronize");
    };
    if (const auto wait =
            stream_completion_wait_slot().load(std::memory_order_acquire);
        wait != nullptr) {
      wait(handle_.get(), kind, direct);
    } else {
      direct(handle_.get());
    }
    ++graph_transfer_ledger().stream_completions;
  }

private:
  OwnedDeviceHandle<hipStream_t, hipStreamDestroy> handle_;
};

class DeviceContext final {
public:
  explicit DeviceContext(std::size_t injected_workspace_bytes = 0U)
      : device_index_(acquire_device()),
        properties_(query_properties(device_index_)),
        injected_workspace_bytes_(injected_workspace_bytes) {}

  [[nodiscard]] hipStream_t stream() const noexcept { return stream_.get(); }
  [[nodiscard]] const HipBlasLtHandle &hipblaslt_handle() const {
    if (!hipblaslt_) {
      hipblaslt_ = std::make_unique<HipBlasLtHandle>(injected_workspace_bytes_);
    }
    return *hipblaslt_;
  }
  [[nodiscard]] std::size_t prepared_matrix_problem_count() const noexcept {
    return hipblaslt_ ? hipblaslt_->prepared_product_count() : 0U;
  }
  [[nodiscard]] PreparedMatrixResources matrix_resources() const noexcept {
    return hipblaslt_ ? hipblaslt_->resources() : PreparedMatrixResources{};
  }
  void select_compute_storage(ComputeStorage storage) noexcept {
    compute_storage_ = storage;
  }
  [[nodiscard]] ComputeStorage compute_storage() const noexcept {
    return compute_storage_;
  }
  [[nodiscard]] std::string device_name() const {
    return trim_c_string(properties_.name);
  }
  [[nodiscard]] std::string architecture() const {
    return trim_c_string(properties_.gcnArchName);
  }
  [[nodiscard]] std::int32_t compute_unit_count() const noexcept {
    return properties_.multiProcessorCount;
  }
  /** runtime_query: the selected device's wave width (hipDeviceProp_t). */
  [[nodiscard]] std::int32_t warp_size() const noexcept {
    return properties_.warpSize;
  }
  /** runtime_query: the largest workgroup the device launches. */
  [[nodiscard]] std::int32_t max_threads_per_block() const noexcept {
    return properties_.maxThreadsPerBlock;
  }
  /** runtime_query: LDS bytes available to one workgroup. */
  [[nodiscard]] std::size_t shared_memory_per_block() const noexcept {
    return properties_.sharedMemPerBlock;
  }
  [[nodiscard]] std::int32_t device_index() const noexcept {
    return device_index_;
  }
  /** runtime_query: physical device LIMIT, not sampled free bytes. */
  [[nodiscard]] std::size_t total_memory_bytes() const noexcept {
    return properties_.totalGlobalMem;
  }
  /** runtime_query: shared-memory devices use the host domain exactly once. */
  [[nodiscard]] bool is_integrated() const noexcept {
    return properties_.integrated != 0;
  }
  void synchronize(StreamWaitKind kind = StreamWaitKind::general) const {
    stream_.synchronize(kind);
  }

  static void require_successful_launch(std::string_view operation) {
    require_hip(hipGetLastError(), operation);
  }

private:
  [[nodiscard]] static std::string
  trim_c_string(std::span<const char> characters) {
    return {characters.begin(), std::ranges::find(characters, '\0')};
  }

  [[nodiscard]] static std::int32_t acquire_device() {
    std::int32_t count = 0;
    const hipError_t count_status = hipGetDeviceCount(&count);
    if (count_status == hipErrorNoDevice ||
        (count_status == hipSuccess && count == 0)) {
      const std::string detail = count_status == hipSuccess
                                     ? "device count is zero"
                                     : hipGetErrorString(count_status);
      throw DeviceBackendError(DeviceBackendErrorCode::no_device,
                               "no HIP device is available: " + detail);
    }
    require_hip(count_status, "hipGetDeviceCount");
    std::int32_t device_index = 0;
    const hipError_t device_status = hipGetDevice(&device_index);
    if (device_status == hipErrorNoDevice) {
      throw DeviceBackendError(DeviceBackendErrorCode::no_device,
                               "HIP cannot resolve the current device");
    }
    require_hip(device_status, "hipGetDevice");
    return device_index;
  }

  [[nodiscard]] static hipDeviceProp_t
  query_properties(std::int32_t device_index) {
    hipDeviceProp_t properties{};
    require_hip(hipGetDeviceProperties(&properties, device_index),
                "hipGetDeviceProperties");
    return properties;
  }

  std::int32_t device_index_;
  hipDeviceProp_t properties_;
  Stream stream_;
  ComputeStorage compute_storage_ = ComputeStorage::binary32;
  mutable std::unique_ptr<HipBlasLtHandle> hipblaslt_;
  const std::size_t injected_workspace_bytes_;
};

/** Enqueue a device-to-host buffer download on the caller context's stream. */
template <typename Buffer, typename Element>
inline void download_buffer(const Buffer &buffer,
                            std::span<Element> destination,
                            const DeviceContext &context) {
  buffer.download(destination, context.stream());
}

} // namespace kamerton::hip::backend::detail

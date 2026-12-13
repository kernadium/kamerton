#pragma once

#include <memory>
#include <span>
#include <variant>
#include <vector>

#include "../dtype_conversion/dtype_conversion_kernel.hpp"
#include "../hip_device/hip_device_resources.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "device_compute_pointer.hpp"

namespace kamerton::hip::backend::detail {

/** Graph-owned compute storage. Masters never live in this object. */
class DeviceComputeBuffer final {
public:
  explicit DeviceComputeBuffer(
      std::size_t count, ComputeStorage storage = ComputeStorage::binary32)
      : count_(count), storage_(storage) {
    if (storage_ == ComputeStorage::binary32) {
      values_.emplace<DeviceBuffer<float>>(count);
    } else {
      values_.emplace<DeviceBuffer<std::uint16_t>>(count);
    }
  }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }
  [[nodiscard]] ComputeStorage storage() const noexcept { return storage_; }
  [[nodiscard]] DeviceComputeWritePointer data() noexcept {
    return {raw(), storage_};
  }
  [[nodiscard]] DeviceComputeReadPointer data() const noexcept {
    return {raw(), storage_};
  }
  [[nodiscard]] void *raw() noexcept {
    if (auto *buffer = std::get_if<DeviceBuffer<float>>(&values_)) {
      return buffer->data();
    }
    auto *buffer = std::get_if<DeviceBuffer<std::uint16_t>>(&values_);
    return buffer == nullptr ? nullptr : buffer->data();
  }
  [[nodiscard]] const void *raw() const noexcept {
    if (const auto *buffer = std::get_if<DeviceBuffer<float>>(&values_)) {
      return buffer->data();
    }
    const auto *buffer = std::get_if<DeviceBuffer<std::uint16_t>>(&values_);
    return buffer == nullptr ? nullptr : buffer->data();
  }
  [[nodiscard]] std::size_t byte_count() const noexcept {
    return count_ * (storage_ == ComputeStorage::bfloat16
                         ? sizeof(std::uint16_t)
                         : sizeof(float));
  }
  /** All retained allocations, including BF16 conversion's FP32 staging and
   * status. */
  [[nodiscard]] std::size_t resident_byte_count() const noexcept {
    return byte_count() + (staging_ ? count_ * sizeof(float) : 0U) +
           (status_ ? sizeof(std::uint32_t) : 0U);
  }

  void upload(std::span<const float> values, hipStream_t stream) {
    if (storage_ == ComputeStorage::binary32) {
      std::get<DeviceBuffer<float>>(values_).upload(values, stream);
      return;
    }
    staging().upload(values, stream);
    materialize(stream);
  }
  /** Prepare reusable conversion buffers outside the resident predict loop. */
  void prepare_upload_storage() {
    if (storage_ == ComputeStorage::bfloat16) {
      static_cast<void>(staging());
    }
  }
  void copy_master(const optimizer::device_port::DeviceView &source,
                   HipOptimizerDevicePort &port, hipStream_t stream) {
    if (storage_ == ComputeStorage::binary32) {
      port.copy_binary32_to(source, std::get<DeviceBuffer<float>>(values_));
      return;
    }
    port.copy_binary32_to(source, staging());
    materialize(stream);
  }

  /** Explicit publication only; widening the actual stored BF16 is exact. */
  void download(std::span<float> values, hipStream_t stream) const {
    if (storage_ == ComputeStorage::binary32) {
      std::get<DeviceBuffer<float>>(values_).download(values, stream);
      return;
    }
    if (values.size() != count_) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "compute publication extent differs");
    }
    std::vector<std::uint16_t> codes(count_);
    download(values, codes, stream);
  }

  /** Borrow caller-owned BF16 publication scratch until the completed widening.
   * Returned float storage remains independent of this reusable code buffer. */
  void download(std::span<float> values, std::span<std::uint16_t> codes,
                hipStream_t stream) const {
    if (values.size() != count_) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "compute publication extent differs");
    }
    if (storage_ != ComputeStorage::bfloat16 || codes.size() != count_) {
      throw DeviceBackendError(DeviceBackendErrorCode::invalid_extent,
                               "BF16 publication scratch differs");
    }
    std::get<DeviceBuffer<std::uint16_t>>(values_).download(codes, stream);
    require_hip(hipStreamSynchronize(stream), "compute publication completion");
    for (std::size_t index = 0U; index < count_; ++index) {
      values[index] =
          std::bit_cast<float>(static_cast<std::uint32_t>(codes[index]) << 16U);
    }
  }

private:
  [[nodiscard]] DeviceBuffer<float> &staging() {
    if (!staging_) {
      staging_ = std::make_unique<DeviceBuffer<float>>(count_);
      status_ = std::make_unique<DeviceBuffer<std::uint32_t>>(1U);
    }
    return *staging_;
  }
  void materialize(hipStream_t stream) {
    status_->zero(stream, "compute conversion status initialization");
    DeviceTensorView source{
        .values = staging_->data(),
        .offset = 0U,
        .dimensions = {},
        .strides = {},
        .rank = 1U,
    };
    source.dimensions[0U] = count_;
    source.strides[0U] = 1U;
    launch_device_bf16_dtype_conversion(
        source, count_, std::get<DeviceBuffer<std::uint16_t>>(values_).data(),
        status_->data(), stream);
    DeviceContext::require_successful_launch(
        "compute parameter materialization");
    std::array<std::uint32_t, 1U> status{};
    status_->download(status, stream);
    require_hip(hipStreamSynchronize(stream),
                "compute conversion status completion");
    require_clean_nonfinite_device_status(status.front());
  }

  std::size_t count_;
  ComputeStorage storage_;
  std::variant<std::monostate, DeviceBuffer<float>, DeviceBuffer<std::uint16_t>>
      values_;
  std::unique_ptr<DeviceBuffer<float>> staging_;
  std::unique_ptr<DeviceBuffer<std::uint32_t>> status_;
};

} // namespace kamerton::hip::backend::detail

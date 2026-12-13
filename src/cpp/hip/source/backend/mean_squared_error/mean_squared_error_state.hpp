#pragma once

#include <cstdint>
#include <span>

#include "../device_storage/device_tensor_views.hpp"
#include "../hip_device/hip_device_resources.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

struct MeanSquaredErrorDimensions final {
  ::kamerton::configuration::TensorShape shape;
  std::uint64_t element_count;
};

/** Borrows MSE inputs and owns only the scalar loss and ordinary status. */
class DeviceMeanSquaredErrorActivationCache final {
public:
  struct Inputs final {
    DeviceTensorView prediction;
    DeviceTensorView target;
  };

  ~DeviceMeanSquaredErrorActivationCache() = default;

  DeviceMeanSquaredErrorActivationCache(MeanSquaredErrorDimensions dimensions,
                                        const Inputs &inputs,
                                        DeviceContext &owner_context);

  DeviceMeanSquaredErrorActivationCache(
      const DeviceMeanSquaredErrorActivationCache &) = delete;
  DeviceMeanSquaredErrorActivationCache &
  operator=(const DeviceMeanSquaredErrorActivationCache &) = delete;
  DeviceMeanSquaredErrorActivationCache(
      DeviceMeanSquaredErrorActivationCache &&) = delete;
  DeviceMeanSquaredErrorActivationCache &
  operator=(DeviceMeanSquaredErrorActivationCache &&) = delete;

  void execute_forward(DeviceContext &context);
  void execute_backward(DeviceTensorView loss_gradient,
                        DeviceComputeWritePointer prediction_gradient,
                        DeviceContext &context);
  void download_loss(std::span<float> loss, DeviceContext &context) const {
    download_buffer(loss_, loss, context);
  }
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const {
    download_buffer(nonfinite_status_, nonfinite_status, context);
  }

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] const MeanSquaredErrorDimensions &dimensions() const noexcept;

private:
  void reset_nonfinite_status(DeviceContext &context);

  MeanSquaredErrorDimensions dimensions_;
  DeviceTensorView prediction_;
  DeviceTensorView target_;
  const DeviceContext *owner_context_;
  DeviceBuffer<float> loss_;
  DeviceBuffer<std::uint32_t> nonfinite_status_;
};

} // namespace kamerton::hip::backend::detail

#pragma once

#include <cstddef>

#include "../hip_device/hip_device_resources.hpp"
#include "kamerton/configuration/tensor_shape.hpp"

namespace kamerton::hip::backend::detail {

/** One-use owner for a device-resident softmax forward activation cache. */
class DeviceSoftmaxCrossEntropyActivationCache final {
public:
  DeviceSoftmaxCrossEntropyActivationCache(
      ::kamerton::configuration::TensorShape shape,
      std::size_t probability_count, DeviceContext &context)
      : context_(&context), shape_(shape), probability_(probability_count) {}

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept {
    return context_ == &context;
  }
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] float *probability_data() noexcept {
    return probability_.data();
  }
  [[nodiscard]] const float *probability_data() const noexcept {
    return probability_.data();
  }
  [[nodiscard]] const DeviceBuffer<float> &probability_buffer() const noexcept {
    return probability_;
  }

private:
  DeviceContext *context_;
  ::kamerton::configuration::TensorShape shape_;
  DeviceBuffer<float> probability_;
};

} // namespace kamerton::hip::backend::detail

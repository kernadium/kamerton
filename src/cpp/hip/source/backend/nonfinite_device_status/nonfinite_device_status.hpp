#pragma once

#include <cstdint>
#include <utility>

namespace kamerton::hip::backend::detail {

enum class NonFiniteDeviceStatusBit : std::uint32_t {
  input_nonfinite = 1U << 0U,
  rms_square_nonfinite = 1U << 1U,
  rms_sum_nonfinite = 1U << 2U,
  rms_mean_nonfinite = 1U << 3U,
  rms_root_nonfinite = 1U << 4U,
  rms_inverse_nonfinite = 1U << 5U,
  rms_normalized_nonfinite = 1U << 6U,
  forward_projection_nonfinite = 1U << 7U,
  gate_projection_nonfinite = 1U << 8U,
  silu_nonfinite = 1U << 9U,
  swiglu_nonfinite = 1U << 10U,
  down_projection_nonfinite = 1U << 11U,
  residual_nonfinite = 1U << 12U,
  backward_input_nonfinite = 1U << 13U,
  residual_backward_nonfinite = 1U << 14U,
  down_input_gradient_nonfinite = 1U << 15U,
  down_weight_gradient_nonfinite = 1U << 16U,
  swiglu_up_gradient_nonfinite = 1U << 17U,
  swiglu_gate_gradient_nonfinite = 1U << 18U,
  silu_gradient_nonfinite = 1U << 19U,
  projection_input_gradient_nonfinite = 1U << 20U,
  projection_parameter_gradient_nonfinite = 1U << 21U,
  gate_input_gradient_nonfinite = 1U << 22U,
  gate_weight_gradient_nonfinite = 1U << 23U,
  normalized_gradient_nonfinite = 1U << 24U,
  rms_backward_projection_nonfinite = 1U << 25U,
  rms_backward_input_gradient_nonfinite = 1U << 26U,
  rms_backward_scale_gradient_nonfinite = 1U << 27U,
  final_residual_gradient_nonfinite = 1U << 28U,
  loss_forward_nonfinite = 1U << 29U,
  loss_backward_nonfinite = 1U << 30U,
  dtype_conversion_nonfinite = 1U << 31U,
};

[[nodiscard]] constexpr std::uint32_t
status_mask(NonFiniteDeviceStatusBit bit) noexcept {
  return std::to_underlying(bit);
}

void require_clean_nonfinite_device_status(std::uint32_t status);

} // namespace kamerton::hip::backend::detail

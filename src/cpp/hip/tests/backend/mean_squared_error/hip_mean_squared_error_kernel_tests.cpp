#include "doctest/doctest.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/mean_squared_error/mean_squared_error_kernel.hpp"

namespace {
namespace device = kamerton::hip::backend::detail;

[[nodiscard]] device::DeviceTensorView
bf16_vector_view(const std::uint16_t *values, std::uint64_t count) noexcept {
  device::DeviceTensorView view{
      .values = {values, device::ComputeStorage::bfloat16},
      .offset = 0U,
      .dimensions = {},
      .strides = {},
      .rank = 1U,
  };
  view.dimensions[0U] = count;
  view.strides[0U] = 1U;
  return view;
}

[[nodiscard]] std::uint64_t past_one_workgroup() {
  hipDeviceProp_t properties{};
  device::require_hip(hipGetDeviceProperties(&properties, 0),
                      "hipGetDeviceProperties for MSE span test");
  return std::max<std::uint64_t>(
      static_cast<std::uint64_t>(properties.maxThreadsPerBlock) + 17U, 1041U);
}

TEST_CASE("Should preserve finite subnormals when BF16 device MSE forward and "
          "backward run") {
  // Given: a BF16 forward residual whose square is FP32 subnormal (2^-64 ->
  // 2^-128) and backward inputs producing BF16 and FP32 subnormal gradients.
  const device::DeviceContext context;
  const std::array<std::uint16_t, 1U> forward_prediction{0x1f80U};
  const std::array<std::uint16_t, 1U> half_prediction{0x3f00U};
  const std::array<std::uint16_t, 1U> zero_target{0x0000U};
  const std::array<float, 1U> bf16_subnormal_upstream{
      std::bit_cast<float>(0x0002'0000U)};
  const std::array<float, 1U> fp32_subnormal_upstream{
      std::numeric_limits<float>::denorm_min()};

  device::DeviceBuffer<std::uint16_t> d_pred(1U);
  device::DeviceBuffer<std::uint16_t> d_target(1U);
  device::DeviceBuffer<float> d_loss(1U);
  device::DeviceBuffer<float> d_upstream(1U);
  device::DeviceBuffer<std::uint16_t> d_grad_bf16(1U);
  device::DeviceBuffer<float> d_grad_fp32(1U);
  device::DeviceBuffer<std::uint32_t> status(1U);

  d_target.upload(zero_target, context.stream());
  const auto pred_view = bf16_vector_view(d_pred.data(), 1U);
  const auto target_view = bf16_vector_view(d_target.data(), 1U);
  const device::DeviceTensorView upstream_view{
      .values = d_upstream.data(),
      .offset = 0U,
      .dimensions = {},
      .strides = {},
      .rank = 0U,
  };

  // When: the producing MSE forward and backward kernels execute on gfx1151.
  d_pred.upload(forward_prediction, context.stream());
  status.zero(context.stream(), "mse forward subnormal status");
  device::launch_device_mean_squared_error_forward(pred_view, target_view, 1U,
                                                   d_loss.data(), status.data(),
                                                   context.stream());
  device::DeviceContext::require_successful_launch(
      "mse forward subnormal launch");
  std::array<float, 1U> observed_loss{};
  std::array<std::uint32_t, 1U> forward_status{};
  d_loss.download(observed_loss, context.stream());
  status.download(forward_status, context.stream());

  d_pred.upload(half_prediction, context.stream());
  d_upstream.upload(bf16_subnormal_upstream, context.stream());
  status.zero(context.stream(), "mse backward bf16 subnormal status");
  device::launch_device_mean_squared_error_backward(
      pred_view, target_view, upstream_view, 1U,
      {d_grad_bf16.data(), device::ComputeStorage::bfloat16}, status.data(),
      context.stream());
  device::DeviceContext::require_successful_launch(
      "mse backward bf16 subnormal launch");
  std::array<std::uint16_t, 1U> observed_bf16_grad{};
  std::array<std::uint32_t, 1U> bf16_status{};
  d_grad_bf16.download(observed_bf16_grad, context.stream());
  status.download(bf16_status, context.stream());

  d_upstream.upload(fp32_subnormal_upstream, context.stream());
  status.zero(context.stream(), "mse backward fp32 subnormal status");
  device::launch_device_mean_squared_error_backward(
      pred_view, target_view, upstream_view, 1U, d_grad_fp32.data(),
      status.data(), context.stream());
  device::DeviceContext::require_successful_launch(
      "mse backward fp32 subnormal launch");
  std::array<float, 1U> observed_fp32_grad{};
  std::array<std::uint32_t, 1U> fp32_status{};
  d_grad_fp32.download(observed_fp32_grad, context.stream());
  status.download(fp32_status, context.stream());
  context.synchronize();

  // Then: neither the subnormal square nor chained subnormal gradients flush
  // to zero.
  CHECK(forward_status.front() == 0U);
  CHECK(std::bit_cast<std::uint32_t>(observed_loss.front()) == 0x0020'0000U);
  CHECK(bf16_status.front() == 0U);
  CHECK(observed_bf16_grad.front() == 0x0002U);
  CHECK(fp32_status.front() == 0U);
  CHECK(std::bit_cast<std::uint32_t>(observed_fp32_grad.front()) == 1U);
}

TEST_CASE("Should sum MSE squares in ascending element order when BF16 "
          "elements span several workgroup chunks") {
  // Given: BF16 residuals 4096 then ones across more than one workgroup.
  // Ascending, 2^24 + 1 ties to even 2^24 at every step so the sum stays 2^24;
  // any other reduction order adds the ones first.
  const device::DeviceContext context;
  const std::uint64_t element_count = past_one_workgroup();
  constexpr float large_error = 4096.0F;
  constexpr std::uint16_t bf16_large = 0x4580U;
  constexpr std::uint16_t bf16_one = 0x3f80U;
  std::vector<std::uint16_t> prediction(element_count, bf16_one);
  const std::vector<std::uint16_t> target(element_count, 0x0000U);
  prediction.front() = bf16_large;

  device::DeviceBuffer<std::uint16_t> d_pred(prediction.size());
  device::DeviceBuffer<std::uint16_t> d_target(target.size());
  device::DeviceBuffer<float> d_loss(1U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  d_pred.upload(prediction, context.stream());
  d_target.upload(target, context.stream());
  status.zero(context.stream(), "mse ascending order status");

  // When: the producing BF16 device MSE forward kernel sums all elements.
  device::launch_device_mean_squared_error_forward(
      bf16_vector_view(d_pred.data(), element_count),
      bf16_vector_view(d_target.data(), element_count), element_count,
      d_loss.data(), status.data(), context.stream());
  device::DeviceContext::require_successful_launch(
      "mse ascending order launch");
  std::array<float, 1U> observed_loss{};
  std::array<std::uint32_t, 1U> observed_status{};
  d_loss.download(observed_loss, context.stream());
  status.download(observed_status, context.stream());
  context.synchronize();

  // Then: the loss equals fp32(2^24 / element_count), proving ascending order.
  CHECK(observed_status.front() == 0U);
  const float expected =
      (large_error * large_error) / static_cast<float>(element_count);
  CHECK(std::bit_cast<std::uint32_t>(observed_loss.front()) ==
        std::bit_cast<std::uint32_t>(expected));
}

} // namespace

#include "doctest/doctest.h"

#include <type_traits>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_block_backward_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace backward_support = kamerton::hip::backend::backward_test_support;
namespace support = kamerton::hip::backend::test_support;

namespace {

static_assert(
    !std::is_copy_constructible_v<backend::DeviceResidualBlockForwardResult>);
static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceResidualBlockForwardResult>);

TEST_CASE("Should execute device-resident block backward when positive-stride "
          "views run") {
  // Given: a strided forward block and a separately strided result gradient,
  // paired with contiguous copies of their exact logical inputs.
  const backward_support::PositiveStrideBlock block;
  const auto request = block.request();
  const auto result_gradient = block.result_gradient();
  const auto contiguous_block =
      backward_support::ContiguousResidualBlockCopy::from_request(request);
  const auto contiguous_gradient =
      support::materialize_contiguous(result_gradient);
  const auto execution = support::bf16_device_execution();

  // When: two independent device caches execute the strided reverse block and
  // one reference device cache executes on the contiguous logical copies.
  const auto [first_forward, second_forward, first, second] =
      support::execute_repeated_forward_backward(
          request, result_gradient,
          &backend::HipDeviceExecutor::residual_block_forward,
          &backend::HipDeviceExecutor::residual_block_backward);
  auto &executor = support::device_executor();
  auto contiguous_forward =
      executor.residual_block_forward(contiguous_block.request(), execution);
  const auto contiguous_backward = executor.residual_block_backward(
      contiguous_forward, contiguous_gradient.view(), execution);

  // Then: the strided forward output and all five backward gradients are
  // finite, match the contiguous-copy GPU run bitwise, carry exact operand
  // shapes, and self-repeat bitwise on the HIP device route.
  support::require_finite_and_repeats(
      first_forward.next_residual_stream().values(),
      second_forward.next_residual_stream().values(),
      "residual-block forward output");
  support::require_bitwise_repeat(
      first_forward.next_residual_stream().values(),
      contiguous_forward.next_residual_stream().values(),
      "residual-block forward strided vs contiguous");
  backward_support::require_repeat(first, second);
  backward_support::require_repeat(first, contiguous_backward);
  CHECK(first.residual_stream_gradient.shape() ==
        request.residual_stream.descriptor().shape());
  CHECK(first.normalization_scale_gradient.shape() ==
        request.normalization_scale.descriptor().shape());
  CHECK(first.up_projection_weight_gradient.shape() ==
        request.up_projection_weight.descriptor().shape());
  CHECK(first.gate_projection_weight_gradient.shape() ==
        request.gate_projection_weight.descriptor().shape());
  CHECK(first.down_projection_weight_gradient.shape() ==
        request.down_projection_weight.descriptor().shape());
  support::require_route(
      first.route,
      "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_block_"
      "backward",
      "actual_per_product_vendor_matrix_reduction_fixed_binary_tree_256_rms_"
      "projection_and_fixed_split_256_rms_scale_gradient_no_floating_atomics");
}

} // namespace

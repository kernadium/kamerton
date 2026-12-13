#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <string_view>

#include "../../../source/backend/dense/dense_forward_kernel.hpp"
#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/nonfinite_device_status/nonfinite_device_status.hpp"
#include "../../../source/backend/residual_block/residual_block_backward_kernel.hpp"
#include "../../../source/backend/residual_block/residual_block_forward_kernel.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_residual_block_backward_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace backward_support = kamerton::hip::backend::backward_test_support;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;
namespace device_backend = kamerton::hip::backend::detail;

namespace {

struct CheckedAdditionCase final {
  float left_value;
  float right_value;
  std::uint32_t expected_sum_word;
  std::uint32_t dense_status;
  std::uint32_t residual_status;
  std::uint32_t gradient_status;
};

struct AdditionExpectation final {
  std::string_view role;
  std::uint32_t sum_word;
  std::uint32_t status;
};

void require_addition_result(
    const device_backend::DeviceContext &context,
    const device_backend::DeviceBuffer<float> &result,
    const device_backend::DeviceBuffer<std::uint32_t> &status,
    const AdditionExpectation &expected) {
  std::array<float, 1U> actual_result{};
  std::array<std::uint32_t, 1U> actual_status{};
  result.download(actual_result, context.stream());
  status.download(actual_status, context.stream());
  context.synchronize();
  CAPTURE(expected.role);
  CHECK(std::bit_cast<std::uint32_t>(actual_result.front()) ==
        expected.sum_word);
  CHECK(actual_status.front() == expected.status);
}

void require_checked_addition_case(const CheckedAdditionCase &test_case) {
  const device_backend::DeviceContext context;
  device_backend::DeviceBuffer<float> left(1U);
  device_backend::DeviceBuffer<float> right(1U);
  device_backend::DeviceBuffer<float> result(1U);
  device_backend::DeviceBuffer<std::uint32_t> status(1U);
  const std::array<float, 1U> left_value{test_case.left_value};
  const std::array<float, 1U> right_value{test_case.right_value};
  const std::array<std::uint32_t, 1U> clean{};
  left.upload(left_value, context.stream());
  right.upload(right_value, context.stream());

  const auto run_step = [&](const char *launch_name,
                            const AdditionExpectation &expected,
                            auto &&launch) {
    status.upload(clean, context.stream());
    launch();
    device_backend::DeviceContext::require_successful_launch(launch_name);
    require_addition_result(context, result, status, expected);
  };

  run_step("checked dense-bias addition",
           {.role = "dense bias",
            .sum_word = test_case.expected_sum_word,
            .status = test_case.dense_status},
           [&] {
             device_backend::launch_device_dense_bias_forward(
                 left.data(),
                 {.values = right.data(), .offset = 0U, .stride = 1U},
                 result.data(), 1U, 1U, status.data(), context.stream());
           });
  run_step("checked residual addition",
           {.role = "residual forward",
            .sum_word = test_case.expected_sum_word,
            .status = test_case.residual_status},
           [&] {
             device_backend::launch_device_residual_forward(
                 left.data(), 0U, 1U, 1U, right.data(), result.data(), 1U, 1U,
                 status.data(), context.stream());
           });
  run_step("checked gradient addition",
           {.role = "gradient addition",
            .sum_word = test_case.expected_sum_word,
            .status = test_case.gradient_status},
           [&] {
             device_backend::launch_device_gradient_add(
                 left.data(), right.data(), result.data(), 1U, 1U,
                 device_backend::status_mask(
                     device_backend::NonFiniteDeviceStatusBit::
                         final_residual_gradient_nonfinite),
                 status.data(), context.stream());
           });
}

TEST_CASE("Should preserve checked-addition words and status roles when all "
          "three device launches execute") {
  // Given: exact finite/signed-zero sums and nonfinite results with distinct
  // left-input, right-input and arithmetic-overflow origins. No NaN payload
  // contract is asserted.
  using Status = device_backend::NonFiniteDeviceStatusBit;
  const auto projection =
      device_backend::status_mask(Status::forward_projection_nonfinite);
  const auto input = device_backend::status_mask(Status::input_nonfinite);
  const auto residual = device_backend::status_mask(Status::residual_nonfinite);
  const auto backward_input =
      device_backend::status_mask(Status::backward_input_nonfinite);
  const auto gradient =
      device_backend::status_mask(Status::final_residual_gradient_nonfinite);
  const float infinity = std::numeric_limits<float>::infinity();
  const float maximum = std::numeric_limits<float>::max();
  const std::array<CheckedAdditionCase, 6U> cases{{
      {.left_value = 1.0F,
       .right_value = 2.0F,
       .expected_sum_word = 0x40400000U,
       .dense_status = 0U,
       .residual_status = 0U,
       .gradient_status = 0U},
      {.left_value = -0.0F,
       .right_value = -0.0F,
       .expected_sum_word = 0x80000000U,
       .dense_status = 0U,
       .residual_status = 0U,
       .gradient_status = 0U},
      {.left_value = 1.0F,
       .right_value = -1.0F,
       .expected_sum_word = 0U,
       .dense_status = 0U,
       .residual_status = 0U,
       .gradient_status = 0U},
      {.left_value = infinity,
       .right_value = 1.0F,
       .expected_sum_word = 0x7F800000U,
       .dense_status = projection,
       .residual_status = residual,
       .gradient_status = backward_input | gradient},
      {.left_value = 1.0F,
       .right_value = infinity,
       .expected_sum_word = 0x7F800000U,
       .dense_status = input | projection,
       .residual_status = residual,
       .gradient_status = backward_input | gradient},
      {.left_value = maximum,
       .right_value = maximum,
       .expected_sum_word = 0x7F800000U,
       .dense_status = projection,
       .residual_status = residual,
       .gradient_status = gradient},
  }};

  // When: all six finite and nonfinite addition rows run across the kernels.
  // Then: the actual kernels report exact result words and status unions.
  for (const auto &test_case : cases) {
    CAPTURE(test_case.left_value);
    CAPTURE(test_case.right_value);
    require_checked_addition_case(test_case);
  }
}

TEST_CASE("Should preserve a block cache when backward preflight refuses") {
  // Given: one valid cache plus invalid configuration, context, and gradients.
  const backward_support::PositiveStrideBlock block;
  const std::array<float, 1U> scalar_storage{1};
  const auto wrong_shape = support::contiguous(scalar_storage, {1, 1});
  std::array<float, backward_support::block_batch_rows *
                        backward_support::block_model_width>
      nonfinite_storage{};
  nonfinite_storage.fill(1.0F);
  nonfinite_storage[1U] = std::numeric_limits<float>::infinity();
  const auto nonfinite = support::contiguous(
      nonfinite_storage, {backward_support::block_batch_rows,
                          backward_support::block_model_width});

  // When: support::require_backward_preflight_preserves_cache runs refusals.
  // Then: every preflight refusal leaves the one-use cache retryable.
  const auto result = support::require_backward_preflight_preserves_cache(
      block.request(), block.result_gradient(),
      &backend::HipDeviceExecutor::residual_block_forward,
      &backend::HipDeviceExecutor::residual_block_backward, wrong_shape,
      kernels::KernelErrorCode::dimension_mismatch, nonfinite);
  CHECK(result.route.numeric_route ==
        "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_block_"
        "backward");
}

TEST_CASE("Should refuse block backward when its cache was already consumed") {
  // Given: a successful backward has consumed its forward cache.
  const backward_support::PositiveStrideBlock block;
  const auto request = block.request();
  const auto result_gradient = block.result_gradient();
  const auto execution = support::bf16_device_execution();
  auto forward_result =
      support::device_executor().residual_block_forward(request, execution);
  static_cast<void>(support::device_executor().residual_block_backward(
      forward_result, result_gradient, execution));

  // When: support::require_backend_error exercises the stated case inputs.
  // Then: a second reverse traversal receives a typed stale refusal.
  support::require_backend_error(
      [&] {
        static_cast<void>(support::device_executor().residual_block_backward(
            forward_result, result_gradient, execution));
      },
      backend::DeviceBackendErrorCode::stale_or_missing_activation_cache);
}

TEST_CASE(
    "Should consume a block cache when backward device arithmetic overflows") {
  // Given: finite forward values and a finite maximum upstream gradient. The
  // down input-gradient multiplication overflows while forward remains zero.
  const support::OverflowScalarBlockFixture scalar_block;
  const backend::DeviceResidualBlockForwardRequest request{
      scalar_block.zero_matrix(), scalar_block.one_scale(),
      scalar_block.zero_matrix(), scalar_block.zero_matrix(),
      scalar_block.two_weight(),  1.0};
  const auto maximum_gradient = scalar_block.maximum_gradient();

  // When: support::require_overflow_consumes_cache exercises the stated case.
  // Then: persistent device status refuses publication and consumes cache.
  support::require_overflow_consumes_cache(
      [&](auto &executor, const auto &execution) {
        return executor.residual_block_forward(request, execution);
      },
      [&](auto &executor, auto &forward_result, const auto &execution) {
        return executor.residual_block_backward(forward_result,
                                                maximum_gradient, execution);
      });
}

} // namespace

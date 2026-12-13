#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>

#include "kamerton/kokkos/backend/dtype_conversion.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kokkos_device_refusal_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

static_assert(
    !std::copy_constructible<backend::DeviceMatrixMultiplicationResult>);
static_assert(std::movable<backend::DeviceMatrixMultiplicationResult>);

TEST_CASE("Should separate store types when BF16 activations and FP32 "
          "parameter gradients execute") {
  // Given: rounded BF16 operands whose exact FP32 dot is one BF16 midpoint.
  const std::array<float, 2U> left_values{1.0F, 0x1p-8F};
  const std::array<float, 2U> right_values{1.0F, 1.0F};
  auto left_source = support::upload(left_values, "bf16_matrix_left_source");
  auto right_source = support::upload(right_values, "bf16_matrix_right_source");
  const auto left = backend::device_dtype_conversion<backend::DeviceBFloat16>(
      backend::DeviceTensorView(
          left_source,
          support::contiguous_descriptor(
              left_source, std::array<std::uint64_t, 2U>{1U, 2U})));
  const auto right = backend::device_dtype_conversion<backend::DeviceBFloat16>(
      backend::DeviceTensorView(
          right_source,
          support::contiguous_descriptor(
              right_source, std::array<std::uint64_t, 2U>{2U, 1U})));
  const backend::DeviceBFloat16TensorView left_view(
      left.values(), support::contiguous_descriptor(
                         left.values(), std::array<std::uint64_t, 2U>{1U, 2U}));
  const backend::DeviceBFloat16TensorView right_view(
      right.values(),
      support::contiguous_descriptor(right.values(),
                                     std::array<std::uint64_t, 2U>{2U, 1U}));

  // When: the same FP32 accumulation chooses the named result's storage dtype.
  const auto activation =
      backend::device_matrix_multiplication(left_view, right_view);
  const auto parameter_gradient =
      backend::device_matrix_multiplication<backend::DeviceBFloat16, float>(
          left_view, right_view);

  // Then: activation has one BF16 RNE store while parameter gradient remains
  // FP32.
  CHECK(support::download(activation.result()).front() == 0x3f80U);
  CHECK(std::bit_cast<std::uint32_t>(
            support::download(parameter_gradient.result()).front()) ==
        0x3f80'8000U);
  CHECK(activation.route().numeric_route ==
        "kokkos_kernels_gemm_bf16_widened_bf16_rne");
  CHECK(parameter_gradient.route().numeric_route ==
        "kokkos_kernels_gemm_bf16_widened_to_fp32");
}

void require_product(const support::DeviceMatrixLayouts &left_layouts,
                     contracts::TensorViewClass left_class,
                     const support::DeviceMatrixLayouts &right_layouts,
                     contracts::TensorViewClass right_class) {
  const auto left = left_layouts.view(left_class);
  const auto right = right_layouts.view(right_class);

  // When: the same logical matrices execute through two physical traversals.
  // Then: the exact product repeats in fresh canonical nonaliasing storage.
  support::verify_move_only_repeated(
      [&] { return backend::device_matrix_multiplication(left, right); },
      [&](const auto &first, const auto &second) {
        const std::array<float, 4U> expected{58, 64, 139, 154};
        support::require_repeated_values(first.result(), second.result(),
                                         expected);
        CHECK(first.shape() == ::kamerton::configuration::TensorShape(
                                   std::array<std::uint64_t, 2U>{2, 2}));
        CHECK(first.left_view_class() == left_class);
        CHECK(first.right_view_class() == right_class);
        support::require_outputs_disjoint({first.result().data()}, left, right);
        support::require_library_route(
            first.route(), "kokkos_kernels_gemm_fp32",
            "library_fp32_summation_in_library_order");
      });
}

TEST_CASE("Should multiply logical values when every left and right layout "
          "class combines") {
  // Given: both operands represented in each closed positive-stride class,
  // with nonlogical NaN sentinels protecting offset and strided storage.
  const support::DeviceMatrixLayouts left_layouts({1, 2, 3, 4, 5, 6}, 2U, 3U,
                                                  "matrix_left");
  const support::DeviceMatrixLayouts right_layouts({7, 8, 9, 10, 11, 12}, 3U,
                                                   2U, "matrix_right");

  // When: require_product exercises the stated case inputs.
  for (const auto left_class : kamerton::test::tensor_layout_classes()) {
    for (const auto right_class : kamerton::test::tensor_layout_classes()) {
      // Then: all sixteen role/class pairs execute without materialization.
      require_product(left_layouts, left_class, right_layouts, right_class);
    }
  }
  left_layouts.require_unchanged_sentinels("matrix left");
  right_layouts.require_unchanged_sentinels("matrix right");
}

TEST_CASE("Should preserve execution products when summation order or "
          "subnormal rounding would differ") {
  // Given: a repeatable multi-term product and an exact subnormal product KAT.
  const auto repeated_left =
      support::uploaded_matrix(std::array{std::bit_cast<float>(0xbedc'6873U),
                                          std::bit_cast<float>(0x3d52'6f1fU),
                                          std::bit_cast<float>(0xbdf5'5ae6U),
                                          std::bit_cast<float>(0x3ebb'25a9U)},
                               1U, 4U, "matrix_order_left");
  const auto repeated_right =
      support::uploaded_matrix(std::array{std::bit_cast<float>(0xbf0f'd694U),
                                          std::bit_cast<float>(0x4125'5ab0U),
                                          std::bit_cast<float>(0x3d55'1283U),
                                          std::bit_cast<float>(0x3f69'1df6U)},
                               4U, 1U, "matrix_order_right");
  const auto subnormal_left =
      support::uploaded_matrix(std::array{std::bit_cast<float>(0x0080'0000U)},
                               1U, 1U, "matrix_minimum_left");
  const auto subnormal_right = support::uploaded_matrix(
      std::array{0.5F}, 1U, 1U, "matrix_minimum_right");

  // When: both products execute through the library route.
  const auto first_bits =
      support::scalar_bits(backend::device_matrix_multiplication(
                               repeated_left.view, repeated_right.view)
                               .result());
  const auto second_bits =
      support::scalar_bits(backend::device_matrix_multiplication(
                               repeated_left.view, repeated_right.view)
                               .result());
  const auto subnormal_bits =
      support::scalar_bits(backend::device_matrix_multiplication(
                               subnormal_left.view, subnormal_right.view)
                               .result());

  // Then: repeated library execution is bit-identical and subnormal rounding
  // preserves exact IEEE binary32 bits.
  CHECK(first_bits == second_bits);
  CHECK(subnormal_bits == 0x0040'0000U);
}

TEST_CASE("Should preserve refusal precedence when matrix ranks and dimensions "
          "mismatch") {
  // Given: rank-one and rank-two views plus incompatible rank-two matrices.
  auto storage =
      support::uploaded_matrix({1, 2, 3, 4, 5, 6}, 2U, 3U, "matrix_shape");
  const auto rank_one = support::vector_view(storage.storage, 6U);
  const auto two_by_two =
      support::uploaded_matrix({1, 2, 3, 4}, 2U, 2U, "matrix_shape_narrow");

  // When: support::require_binary_rank_and_dimension_refusals exercises inputs.
  // Then: both complete ranks precede contracted-dimension agreement.
  support::require_binary_rank_and_dimension_refusals(
      backend::device_matrix_multiplication<float>,
      std::array{rank_one, storage.view}, std::array{rank_one, two_by_two.view},
      backend::DeviceErrorCode::shared_dimension_mismatch);
  CHECK(backend::identifier(
            backend::DeviceErrorCode::shared_dimension_mismatch) ==
        "shared_dimension_mismatch");
}

TEST_CASE("Should reject matrix multiplication when input or arithmetic is "
          "nonfinite") {
  // Given: every nonfinite identity, finite product overflow, and finite
  // products whose ascending accumulation overflows.
  // When: nonfinite inputs, finite product overflow, and accumulating overflow
  // execute on device.
  support::require_nonfinite_binary_overflow_cases(
      backend::device_matrix_multiplication<float>, 2.0F,
      "matrix_nonfinite_left", "matrix_nonfinite_right");

  const std::array<float, 4U> accumulating_values{1.0e19F, 1.0e19F, 1.0e19F,
                                                  1.0e19F};
  auto accumulating_left =
      support::upload(accumulating_values, "matrix_accumulating_left");
  auto accumulating_right =
      support::upload(accumulating_values, "matrix_accumulating_right");
  const auto accumulating_left_view =
      support::matrix_view(accumulating_left, 1U, 4U);
  const auto accumulating_right_view =
      support::matrix_view(accumulating_right, 4U, 1U);
  // Then: each refusal preserves non_finite semantics and leaves operands
  // intact.
  support::require_error(
      [&] {
        static_cast<void>(backend::device_matrix_multiplication(
            accumulating_left_view, accumulating_right_view));
      },
      backend::DeviceErrorCode::non_finite);
  support::require_exact_values(support::download(accumulating_left),
                                accumulating_values);
  support::require_exact_values(support::download(accumulating_right),
                                accumulating_values);
}

} // namespace

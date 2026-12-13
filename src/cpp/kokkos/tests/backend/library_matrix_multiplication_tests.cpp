#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>

#include <vector>

#include "../../source/backend/device_storage/rank_two_transpose.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kokkos_device_refusal_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

static_assert(!std::copy_constructible<backend::DeviceProductWorkspace>);
static_assert(std::movable<backend::DeviceProductWorkspace>);

constexpr backend::DeviceProductWorkspace::Capacity two_by_three_capacity{
    .left_elements = 6U,
    .right_elements = 6U,
    .product_elements = 4U,
};

void check_library_product(const support::DeviceMatrixLayouts &left_layouts,
                           kamerton::contracts::TensorViewClass left_class,
                           const support::DeviceMatrixLayouts &right_layouts,
                           kamerton::contracts::TensorViewClass right_class,
                           backend::DeviceProductWorkspace &workspace) {
  const auto product = backend::device_library_matrix_multiplication(
      left_layouts.view(left_class), right_layouts.view(right_class),
      workspace);
  support::require_exact_values(support::download(product.result()),
                                std::array<float, 4U>{58, 64, 139, 154});
  CHECK(product.shape() == ::kamerton::configuration::TensorShape(
                               std::array<std::uint64_t, 2U>{2, 2}));
  CHECK(product.left_view_class() == left_class);
  CHECK(product.right_view_class() == right_class);
  support::require_library_route(product.route(), "kokkos_kernels_gemm_fp32",
                                 "library_fp32_summation_in_library_order");
}

TEST_CASE("Should multiply logical values through the library when every left "
          "and right layout class combines") {
  // Given: integer operands whose products and sums are exact in FP32 in any
  // order, in every closed positive-stride class with NaN sentinels, and one
  // workspace reused across every product.
  const support::DeviceMatrixLayouts left_layouts({1, 2, 3, 4, 5, 6}, 2U, 3U,
                                                  "library_left");
  const support::DeviceMatrixLayouts right_layouts({7, 8, 9, 10, 11, 12}, 3U,
                                                   2U, "library_right");
  backend::DeviceProductWorkspace workspace(two_by_three_capacity);
  const float *const left_ptr = workspace.buffers().left.data();
  const float *const right_ptr = workspace.buffers().right.data();
  const float *const product_ptr = workspace.buffers().product.data();

  // When: every pair of layout classes multiplies through the one workspace.
  for (const auto left_class : kamerton::test::tensor_layout_classes()) {
    for (const auto right_class : kamerton::test::tensor_layout_classes()) {
      check_library_product(left_layouts, left_class, right_layouts,
                            right_class, workspace);
    }
  }

  // Then: every product reused the one workspace allocation and left sentinels
  // untouched.
  CHECK(workspace.buffers().left.data() == left_ptr);
  CHECK(workspace.buffers().right.data() == right_ptr);
  CHECK(workspace.buffers().product.data() == product_ptr);
  left_layouts.require_unchanged_sentinels("library left");
  right_layouts.require_unchanged_sentinels("library right");
}

TEST_CASE("Should size session workspaces for all graph projections when a "
          "model and batch are supplied") {
  // Given: an asymmetric model (I=3, M=5, H=11, O=7) with batch size 4.
  const configuration::ModelConfiguration model(3, 5, 11, 7, 2, true, 1.0e-6);

  // When: forward-only and full forward+backward workspace capacities are
  // computed.
  const auto fwd = backend::DeviceProductWorkspace::for_forward(model, 4U);
  const auto full = backend::DeviceProductWorkspace::for_model(model, 4U);

  // Then: every forward and backward projection fits with tight bounds.
  CHECK(fwd.left_elements == 44U);
  CHECK(fwd.right_elements == 55U);
  CHECK(fwd.product_elements == 44U);
  CHECK(full.left_elements == 44U);
  CHECK(full.right_elements == 55U);
  CHECK(full.product_elements == 55U);
}

TEST_CASE("Should store the library product once when BF16 activations and "
          "FP32 parameter gradients execute") {
  // Given: BF16 operands whose exact FP32 dot 1.0 + 2^-8 is a BF16 midpoint.
  const auto left = support::uploaded_bf16_matrix({0x3f80U, 0x3b80U}, 1U, 2U,
                                                  "library_bf16_left");
  const auto right = support::uploaded_bf16_matrix({0x3f80U, 0x3f80U}, 2U, 1U,
                                                   "library_bf16_right");
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 2U, .right_elements = 2U, .product_elements = 1U});

  // When: the same FP32 sum is stored as BF16 and as FP32.
  const auto activation = backend::device_library_matrix_multiplication(
      left.view, right.view, workspace);
  const auto parameter_gradient = backend::device_library_matrix_multiplication<
      backend::DeviceBFloat16, float>(left.view, right.view, workspace);

  // Then: BF16 ties round to even (0x3f80) while FP32 preserves 0x3f808000.
  CHECK(support::download(activation.result()).front() == 0x3f80U);
  CHECK(std::bit_cast<std::uint32_t>(
            support::download(parameter_gradient.result()).front()) ==
        0x3f80'8000U);
  support::require_library_route(activation.route(),
                                 "kokkos_kernels_gemm_bf16_widened_bf16_rne",
                                 "library_fp32_summation_in_library_order");
  support::require_library_route(parameter_gradient.route(),
                                 "kokkos_kernels_gemm_bf16_widened_to_fp32",
                                 "library_fp32_summation_in_library_order");
}

TEST_CASE("Should refuse a library product when its shape exceeds the "
          "workspace") {
  // Given: a workspace one product element short.
  const auto left = support::uploaded_matrix({1, 2, 3, 4, 5, 6}, 2U, 3U,
                                             "library_short_left");
  const auto right = support::uploaded_matrix({7, 8, 9, 10, 11, 12}, 3U, 2U,
                                              "library_short_right");
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 3U});

  // When: multiplying into the undersized workspace is attempted.
  const auto multiply = [&] {
    static_cast<void>(backend::device_library_matrix_multiplication(
        left.view, right.view, workspace));
  };

  // Then: the product is refused before any device work.
  support::require_error(
      multiply, backend::DeviceErrorCode::storage_extent_mismatch,
      "matrix-multiplication workspace is smaller than the product");
}

TEST_CASE("Should refuse a library product when an operand is non-finite") {
  // Given: one NaN in the left operand.
  const auto left = support::uploaded_matrix(
      {1, std::numeric_limits<float>::quiet_NaN(), 3, 4, 5, 6}, 2U, 3U,
      "library_nonfinite_left");
  const auto right = support::uploaded_matrix({7, 8, 9, 10, 11, 12}, 3U, 2U,
                                              "library_nonfinite_right");
  backend::DeviceProductWorkspace workspace(two_by_three_capacity);

  // When: multiplying with the non-finite operand is attempted.
  const auto multiply = [&] {
    static_cast<void>(backend::device_library_matrix_multiplication(
        left.view, right.view, workspace));
  };

  // Then: widening the operand refuses it with the operand's label.
  support::require_error(
      multiply, backend::DeviceErrorCode::non_finite,
      "execution Kokkos library-product operand found a non-finite value");
}

TEST_CASE("Should multiply transposed contiguous views through native library "
          "transpose flags when output exceeds dot threshold") {
  // Given: 12x10 and 10x12 integer matrices (M*N=144 >= 100 so rocBLAS SGEMM
  // executes rather than dot-based fallback) stored in both logical and
  // transposed contiguous layouts.
  constexpr std::uint64_t rows = 12U;
  constexpr std::uint64_t shared = 10U;
  constexpr std::uint64_t columns = 12U;
  std::vector<float> left_logical(rows * shared, 0.0F);
  std::vector<float> left_stored_t(shared * rows, 0.0F);
  std::vector<float> right_logical(shared * columns, 0.0F);
  std::vector<float> right_stored_t(columns * shared, 0.0F);
  for (std::uint64_t r = 0U; r < rows; ++r) {
    for (std::uint64_t k = 0U; k < shared; ++k) {
      const float val = static_cast<float>(((r + 1U) * 3U + k) % 7U);
      left_logical[(r * shared) + k] = val;
      left_stored_t[(k * rows) + r] = val;
    }
  }
  for (std::uint64_t k = 0U; k < shared; ++k) {
    for (std::uint64_t c = 0U; c < columns; ++c) {
      const float val = static_cast<float>(((k + 1U) * 5U + c) % 7U);
      right_logical[(k * columns) + c] = val;
      right_stored_t[(c * shared) + k] = val;
    }
  }
  std::vector<float> expected(rows * columns, 0.0F);
  for (std::uint64_t r = 0U; r < rows; ++r) {
    for (std::uint64_t c = 0U; c < columns; ++c) {
      float sum = 0.0F;
      for (std::uint64_t k = 0U; k < shared; ++k) {
        sum +=
            left_logical[(r * shared) + k] * right_logical[(k * columns) + c];
      }
      expected[(r * columns) + c] = sum;
    }
  }
  const auto left_n =
      support::uploaded_matrix(left_logical, rows, shared, "trans_left_n");
  const auto left_t_base =
      support::uploaded_matrix(left_stored_t, shared, rows, "trans_left_t");
  const auto right_n =
      support::uploaded_matrix(right_logical, shared, columns, "trans_right_n");
  const auto right_t_base = support::uploaded_matrix(right_stored_t, columns,
                                                     shared, "trans_right_t");
  const auto left_t =
      backend::detail::DeviceTensorViewAccess::transpose_rank_two(
          left_t_base.view);
  const auto right_t =
      backend::detail::DeviceTensorViewAccess::transpose_rank_two(
          right_t_base.view);
  backend::DeviceProductWorkspace workspace({
      .left_elements = rows * shared,
      .right_elements = shared * columns,
      .product_elements = rows * columns,
  });

  // When: TN, NT, and TT products execute through the shared workspace.
  const auto tn = backend::device_library_matrix_multiplication(
      left_t, right_n.view, workspace);
  const auto nt = backend::device_library_matrix_multiplication(
      left_n.view, right_t, workspace);
  const auto tt =
      backend::device_library_matrix_multiplication(left_t, right_t, workspace);

  // Then: every transpose combination matches exact integer reference values.
  support::require_exact_values(support::download(tn.result()), expected);
  support::require_exact_values(support::download(nt.result()), expected);
  support::require_exact_values(support::download(tt.result()), expected);
}

} // namespace

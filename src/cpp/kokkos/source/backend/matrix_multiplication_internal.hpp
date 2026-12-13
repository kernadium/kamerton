#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

#include "backend_execution_internal.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend::detail {

/** Explicit dimensions and row-major leading strides passed to Kokkos Kernels
 * BLAS, whose rocBLAS and LP64 host-BLAS specializations narrow all six to
 * signed int. */
struct LibraryGemmExtents final {
  std::uint64_t rows{};
  std::uint64_t shared{};
  std::uint64_t columns{};
  std::uint64_t left_leading_stride{};
  std::uint64_t right_leading_stride{};
  std::uint64_t product_leading_stride{};
};

/** Dimensions of one contiguous row-major GEMM (rows x shared) * (shared x
 * columns). */
struct ContiguousGemmShape final {
  std::uint64_t rows{};
  std::uint64_t shared{};
  std::uint64_t columns{};
};

/** Build contiguous LayoutRight leading strides from one GEMM's M, K and N. */
[[nodiscard]] constexpr LibraryGemmExtents
contiguous_library_gemm_extents(const ContiguousGemmShape &shape) noexcept {
  return {
      .rows = shape.rows,
      .shared = shape.shared,
      .columns = shape.columns,
      .left_leading_stride = shape.shared,
      .right_leading_stride = shape.columns,
      .product_leading_stride = shape.columns,
  };
}

/** Refuse dimensions or leading strides that cannot be represented exactly as
 * positive signed int values in Kokkos Kernels BLAS specializations. */
inline void require_library_gemm_bounds(const LibraryGemmExtents &extents) {
  constexpr auto maximum_library_extent =
      static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  if (extents.rows == 0U || extents.shared == 0U || extents.columns == 0U ||
      extents.left_leading_stride < extents.shared ||
      extents.right_leading_stride < extents.columns ||
      extents.product_leading_stride < extents.columns) {
    throw DeviceError(
        DeviceErrorCode::dimension_mismatch,
        "matrix-multiplication dimensions and leading strides must be positive "
        "and at least their row widths");
  }
  if (extents.rows > maximum_library_extent ||
      extents.shared > maximum_library_extent ||
      extents.columns > maximum_library_extent ||
      extents.left_leading_stride > maximum_library_extent ||
      extents.right_leading_stride > maximum_library_extent ||
      extents.product_leading_stride > maximum_library_extent) {
    throw DeviceError(
        DeviceErrorCode::element_count_overflow,
        "matrix-multiplication dimensions or leading strides exceed the signed "
        "int limit of Kokkos Kernels BLAS");
  }
}

/** The [rows, columns] product shape, refused when its count overflows. */
inline ::kamerton::configuration::TensorShape
checked_result_shape(std::uint64_t output_rows, std::uint64_t output_columns) {
  if (output_rows >
      std::numeric_limits<std::uint64_t>::max() / output_columns) {
    throw DeviceError(DeviceErrorCode::element_count_overflow,
                      "matrix-multiplication result extent overflows uint64");
  }
  return ::kamerton::configuration::TensorShape(
      std::array<std::uint64_t, 2U>{output_rows, output_columns});
}

/** The dimensions of one admitted product and its result shape. */
struct ProductDimensions final {
  std::uint64_t rows{};
  std::uint64_t shared{};
  std::uint64_t columns{};
  ::kamerton::configuration::TensorShape result_shape;
};

/** Named left and right shapes for dimensions-only product admission. */
struct ProductOperandShapes final {
  const ::kamerton::configuration::TensorShape *left;
  const ::kamerton::configuration::TensorShape *right;
};

/** Admit two operand shapes on the host and enforce library int bounds before
 * any scratch allocation or operand conversion. */
[[nodiscard]] inline ProductDimensions
checked_product_dimensions(const ProductOperandShapes &operands) {
  const auto &left_shape = *operands.left;
  const auto &right_shape = *operands.right;
  if (left_shape.rank() != 2U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "matrix-multiplication left operand must have rank two");
  }
  if (right_shape.rank() != 2U) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      "matrix-multiplication right operand must have rank two");
  }
  const std::uint64_t output_rows = left_shape.dimension(0U);
  const std::uint64_t shared_dimension = left_shape.dimension(1U);
  if (shared_dimension != right_shape.dimension(0U)) {
    throw DeviceError(DeviceErrorCode::shared_dimension_mismatch,
                      "matrix-multiplication shared dimensions must match");
  }
  const std::uint64_t output_columns = right_shape.dimension(1U);
  require_library_gemm_bounds(contiguous_library_gemm_extents({
      .rows = output_rows,
      .shared = shared_dimension,
      .columns = output_columns,
  }));
  return {
      .rows = output_rows,
      .shared = shared_dimension,
      .columns = output_columns,
      .result_shape = checked_result_shape(output_rows, output_columns),
  };
}

/** Admit the two operands of a product, then derive its dimensions. */
template <DeviceComputeElement Element>
ProductDimensions
product_dimensions(const BasicDeviceTensorView<Element> &left,
                   const BasicDeviceTensorView<Element> &right) {
  return checked_product_dimensions({
      .left = &left.descriptor().shape(),
      .right = &right.descriptor().shape(),
  });
}

/** Library provider identifier bound by this Kokkos Kernels configuration. */
[[nodiscard]] std::string_view library_provider_id() noexcept;

/** Tag a route-evidence record with the active Kokkos Kernels provider and
 * library-defined contraction policy. */
[[nodiscard]] inline DeviceRouteEvidence
library_route_evidence(DeviceRouteEvidence route) {
  route.provider_id = library_provider_id();
  route.contraction_policy = "library_defined";
  return route;
}

/** Build library-backed route evidence for a single-element kernel. */
template <DeviceComputeElement Element>
[[nodiscard]] DeviceRouteEvidence
library_route_evidence(const ElementRouteNames &names) {
  return library_route_evidence(kernel_route_evidence<Element>(names));
}

/** Widen left and right logically into the workspace's FP32 buffers and
 * execute KokkosBlas::gemm into workspace.buffers().product(). */
template <DeviceComputeElement Element>
[[nodiscard]] ProductDimensions
execute_widened_library_gemm(const BasicDeviceTensorView<Element> &left,
                             const BasicDeviceTensorView<Element> &right,
                             DeviceProductWorkspace &workspace);

} // namespace kamerton::kokkos::backend::detail

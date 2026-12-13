#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

#include "../../source/backend/matrix_multiplication_internal.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"

namespace backend = kamerton::kokkos::backend;
namespace detail = kamerton::kokkos::backend::detail;
namespace configuration = kamerton::kokkos::configuration;

namespace {

constexpr auto int_max =
    static_cast<std::uint64_t>(std::numeric_limits<int>::max());
constexpr auto int_max_plus_one = int_max + 1U;

template <typename Operation>
void require_device_error(Operation &&operation,
                          backend::DeviceErrorCode expected_code) {
  try {
    std::forward<Operation>(operation)();
  } catch (const backend::DeviceError &error) {
    CHECK(error.code() == expected_code);
    return;
  }
  FAIL("expected typed DeviceError was not thrown");
}

TEST_CASE("Should admit INT_MAX and refuse INT_MAX plus one when host product "
          "dimensions are checked") {
  // Given: rank-2 product operand shapes at the exact signed int boundary and
  // one past it, including M=N=2 with K=INT_MAX+1 whose element counts fit
  // uint64 and size_t without allocating any tensor storage.
  struct ShapeCase final {
    std::string_view label;
    std::array<std::uint64_t, 2U> left;
    std::array<std::uint64_t, 2U> right;
    bool representable;
  };
  const std::array<ShapeCase, 6U> cases{{
      {.label = "M=INT_MAX",
       .left = {int_max, 2U},
       .right = {2U, 2U},
       .representable = true},
      {.label = "M=INT_MAX+1",
       .left = {int_max_plus_one, 2U},
       .right = {2U, 2U},
       .representable = false},
      {.label = "K=INT_MAX",
       .left = {2U, int_max},
       .right = {int_max, 2U},
       .representable = true},
      {.label = "K=INT_MAX+1",
       .left = {2U, int_max_plus_one},
       .right = {int_max_plus_one, 2U},
       .representable = false},
      {.label = "N=INT_MAX",
       .left = {2U, 2U},
       .right = {2U, int_max},
       .representable = true},
      {.label = "N=INT_MAX+1",
       .left = {2U, 2U},
       .right = {2U, int_max_plus_one},
       .representable = false},
  }};

  for (const auto &test_case : cases) {
    CAPTURE(test_case.label);
    const ::kamerton::configuration::TensorShape left_shape(test_case.left);
    const ::kamerton::configuration::TensorShape right_shape(test_case.right);

    // When: host product dimension admission checks the shapes before any
    // scratch allocation or device conversion.
    const auto admit = [&] {
      return detail::checked_product_dimensions(
          {.left = &left_shape, .right = &right_shape});
    };

    // Then: every INT_MAX shape succeeds with exact dimensions and every
    // INT_MAX+1 shape fails with element_count_overflow.
    if (test_case.representable) {
      const auto dimensions = admit();
      CHECK(dimensions.rows == test_case.left[0U]);
      CHECK(dimensions.shared == test_case.left[1U]);
      CHECK(dimensions.columns == test_case.right[1U]);
      CHECK(dimensions.result_shape == ::kamerton::configuration::TensorShape(
                                           std::array<std::uint64_t, 2U>{
                                               test_case.left[0U],
                                               test_case.right[1U],
                                           }));
    } else {
      require_device_error(admit,
                           backend::DeviceErrorCode::element_count_overflow);
    }
  }
}

TEST_CASE("Should admit INT_MAX and refuse INT_MAX plus one when explicit "
          "library leading strides are checked") {
  // Given: small 2x2x2 dimensions paired with explicit leading strides at
  // INT_MAX, at INT_MAX+1, and below the logical row width.
  const detail::LibraryGemmExtents max_strides{
      .rows = 2U,
      .shared = 2U,
      .columns = 2U,
      .left_leading_stride = int_max,
      .right_leading_stride = int_max,
      .product_leading_stride = int_max,
  };
  const std::array<detail::LibraryGemmExtents, 3U> overflow_strides{{
      {.rows = 2U,
       .shared = 2U,
       .columns = 2U,
       .left_leading_stride = int_max_plus_one,
       .right_leading_stride = 2U,
       .product_leading_stride = 2U},
      {.rows = 2U,
       .shared = 2U,
       .columns = 2U,
       .left_leading_stride = 2U,
       .right_leading_stride = int_max_plus_one,
       .product_leading_stride = 2U},
      {.rows = 2U,
       .shared = 2U,
       .columns = 2U,
       .left_leading_stride = 2U,
       .right_leading_stride = 2U,
       .product_leading_stride = int_max_plus_one},
  }};
  const detail::LibraryGemmExtents too_narrow_stride{
      .rows = 2U,
      .shared = 4U,
      .columns = 2U,
      .left_leading_stride = 3U,
      .right_leading_stride = 2U,
      .product_leading_stride = 2U,
  };

  // When: explicit leading-stride bounds are checked on the host.
  const auto check_max = [&] {
    detail::require_library_gemm_bounds(max_strides);
  };

  // Then: INT_MAX leading strides are accepted, INT_MAX+1 strides fail with
  // element_count_overflow, and sub-width strides fail with dimension_mismatch.
  CHECK_NOTHROW(check_max());
  for (const auto &extents : overflow_strides) {
    require_device_error([&] { detail::require_library_gemm_bounds(extents); },
                         backend::DeviceErrorCode::element_count_overflow);
  }
  require_device_error(
      [&] { detail::require_library_gemm_bounds(too_narrow_stride); },
      backend::DeviceErrorCode::dimension_mismatch);
}

TEST_CASE("Should refuse session workspace sizing when batch size exceeds "
          "INT_MAX") {
  // Given: a unit model sized at batch INT_MAX and batch INT_MAX+1 without
  // allocating any device memory.
  const configuration::ModelConfiguration unit_model(1, 1, 1, 1, 1, false,
                                                     1.0e-6);

  // When: forward-only and full forward+backward workspace capacities are
  // computed at INT_MAX and INT_MAX+1.
  const auto forward_max =
      backend::DeviceProductWorkspace::for_forward(unit_model, int_max);
  const auto model_max =
      backend::DeviceProductWorkspace::for_model(unit_model, int_max);

  // Then: INT_MAX returns exact capacities while INT_MAX+1 is refused before
  // any scratch allocation.
  CHECK(forward_max.left_elements == int_max);
  CHECK(forward_max.right_elements == 1U);
  CHECK(forward_max.product_elements == int_max);
  CHECK(model_max.left_elements == int_max);
  CHECK(model_max.right_elements == int_max);
  CHECK(model_max.product_elements == int_max);
  require_device_error(
      [&] {
        static_cast<void>(backend::DeviceProductWorkspace::for_forward(
            unit_model, int_max_plus_one));
      },
      backend::DeviceErrorCode::element_count_overflow);
  require_device_error(
      [&] {
        static_cast<void>(backend::DeviceProductWorkspace::for_model(
            unit_model, int_max_plus_one));
      },
      backend::DeviceErrorCode::element_count_overflow);
}

} // namespace

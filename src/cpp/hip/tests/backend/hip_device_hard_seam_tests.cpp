#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../source/backend/hip_device/hip_device_validation.hpp"
#include "hip_device_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace support = kamerton::hip::backend::test_support;

namespace {

using support::contiguous;
using support::device_execution;
using support::device_executor;
using support::require_backend_error;

TEST_CASE("Should preserve grid admission when HIP dimensions reach their "
          "unsigned boundary") {
  // Given: the smallest and largest representable nonzero grid extents.
  constexpr std::uint64_t maximum = std::numeric_limits<std::uint32_t>::max();
  // When: the single backend owner admits or refuses each boundary value.
  // Then: valid values survive exactly, while zero/overflow retain the error.
  for (const auto value : {std::uint64_t{1U}, maximum}) {
    CAPTURE(value);
    CHECK(backend::detail::checked_grid_dimension(value, "test extent") ==
          value);
  }
  for (const auto value : {std::uint64_t{0U}, maximum + 1U}) {
    CAPTURE(value);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(
            backend::detail::checked_grid_dimension(value, "test extent")),
        "test extent exceeds HIP grid range", backend::DeviceBackendError);
    require_backend_error(
        [&] {
          static_cast<void>(
              backend::detail::checked_grid_dimension(value, "test extent"));
        },
        backend::DeviceBackendErrorCode::invalid_extent);
  }
}

TEST_CASE("Should identify the physical device when gfx1151 is queried") {
  // Given: the dedicated physical-device CMake preset selected gfx1151
  auto &executor = device_executor();

  // When: the runtime-owned context exposes its resolved properties
  const std::string architecture(executor.architecture());

  // Then: the evidence comes from the executing device, not its target label
  CHECK(architecture.starts_with(KAMERTON_EXPECTED_HIP_ARCHITECTURE));
  CHECK(!executor.device_name().empty());
  CHECK(executor.compute_unit_count() > 0);
}

TEST_CASE(
    "Should refuse physical operators when target or device does not match") {
  // Given: valid scalar operands attached to mismatched physical identities.
  const std::array<dtypes::BFloat16, 1U> bf16_storage{
      dtypes::BFloat16::from_bits(0x3F80U)};
  const std::array<float, 1U> storage{1.0F};
  const auto bf16_matrix = dtypes::TensorView<dtypes::BFloat16>::contiguous(
      bf16_storage,
      configuration::TensorShape(std::array<std::uint64_t, 2U>{1U, 1U}));
  const auto matrix =
      contiguous(storage, std::array<std::uint64_t, 2U>{1U, 1U});
  const auto scale = contiguous(storage, std::array<std::uint64_t, 1U>{1U});
  const backend::DeviceResidualBlockForwardRequest block_request{
      .residual_stream = matrix,
      .normalization_scale = scale,
      .up_projection_weight = matrix,
      .gate_projection_weight = matrix,
      .down_projection_weight = matrix,
      .rms_epsilon = 1.0};
  const auto wrong_device = device_execution(
      "hipblaslt", configuration::NumericDataType::bf16, "gpu", "gfx1100");
  const auto wrong_target = device_execution(
      "hipblaslt", configuration::NumericDataType::bf16, "cpu", "gfx1151");
  const auto unknown_route = device_execution("unknown_provider_a");

  // When: mismatched identities or an unknown route reach the executor.
  // Then: neither route executes or relabels the physical gfx1151 device.
  require_backend_error(
      [&] {
        static_cast<void>(device_executor().matrix_multiplication(
            bf16_matrix, bf16_matrix, wrong_device));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  require_backend_error(
      [&] {
        static_cast<void>(device_executor().residual_block_forward(
            block_request, wrong_target));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  require_backend_error(
      [&] {
        static_cast<void>(device_executor().residual_block_forward(
            block_request, unknown_route));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
}

} // namespace

#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "../../../test/tensor_value_test_support.hpp"
#include "../../source/backend/dense/dense_backward_kernel.hpp"
#include "../../source/backend/device_storage/device_compute_buffer.hpp"
#include "../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../source/backend/hip_device/hip_device_validation.hpp"
#include "../../source/backend/residual_block/residual_block_backward_kernel.hpp"
#include "../../source/backend/rms_norm/rms_norm_forward_kernel.hpp"
#include "hip_device_test_support.hpp"

// The gfx1151 elementwise/reduction kernels attest ascending bias-gradient
// reduction and a fixed 256-lane RMSNorm tree, while BF16 matrix contractions
// dispatch through hipBLASLt. Dyadic cancellation makes every reduction-order
// KAT exact, and its values are exact in BF16.

namespace {
namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace support = backend::test_support;

TEST_CASE("Should disclose vendor graph mechanics when BF16 route evidence is "
          "composed") {
  // Given: a BF16 hipBLASLt graph identity, without executing a device kernel.
  const auto execution = support::device_execution(
      "hipblaslt", configuration::NumericDataType::bf16);
  // When: the same production evidence composer labels a graph route.
  const auto route = backend::detail::make_route_evidence(
      execution, "not-observed", "not-observed", "residual_graph", "fixed_tree",
      KAMERTON_FP_CONTRACT);
  // Then: matrix ownership is not mislabeled as project-owned arithmetic,
  // while the graph's persistent nonfinite-status mechanism remains explicit.
  CHECK(route.numeric_route ==
        "vendor_bf16_fp32_accumulation_native_fp32_statistics_residual_graph");
  CHECK(route.reduction_route ==
        "actual_per_product_vendor_matrix_reduction_fixed_tree");
  CHECK(route.contraction_policy ==
        "provider_selected_matrix_contraction_project_"
        "elementwise_" KAMERTON_FP_CONTRACT);
  CHECK(route.nonfinite_status_route ==
        "device_uint32_atomic_or_persistent_nonfinite_status");
}

// derived: 2^24 is the first binary32 integer whose successor rounds away
// (2^24 + 1 ties to even 2^24), so a single cancelling term exposes order.
constexpr float two_to_24 = 16777216.0F;
// derived: [0, 1] from ascending cancellation; descending order gives [1, 0].
constexpr std::array<std::uint32_t, 2U> ascending_words{0x00000000U,
                                                        0x3f800000U};

void require_words(std::span<const float> actual,
                   std::span<const std::uint32_t> expected,
                   std::string_view role) {
  CAPTURE(role);
  kamerton::test::require_exact_binary32_words(actual, expected);
}

[[nodiscard]] float run_rms_mean_square(std::span<const float> row,
                                        std::span<const float> scale,
                                        float epsilon) {
  namespace device = backend::detail;
  const device::DeviceContext context;
  device::DeviceComputeBuffer residual(row.size(),
                                       device::ComputeStorage::bfloat16);
  device::DeviceComputeBuffer norm_scale(scale.size(),
                                         device::ComputeStorage::bfloat16);
  device::DeviceComputeBuffer normalized(row.size(),
                                         device::ComputeStorage::bfloat16);
  device::DeviceBuffer<float> mean_square(1U), inverse_rms(1U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  residual.upload(row, context.stream());
  norm_scale.upload(scale, context.stream());
  status.zero(context.stream(), "rms tree test status");
  device::launch_device_rms_norm_forward(
      {.residual = {.values = residual.data(),
                    .offset = 0U,
                    .row_stride = row.size(),
                    .column_stride = 1U},
       .scale = {.values = norm_scale.data(), .offset = 0U, .stride = 1U},
       .normalized = normalized.data(),
       .mean_square = mean_square.data(),
       .inverse_root_mean_square = inverse_rms.data()},
      {.rows = 1U, .width = row.size(), .epsilon = epsilon}, status.data(),
      context.stream());
  device::DeviceContext::require_successful_launch("rms tree test launch");
  std::array<float, 1U> observed{};
  std::array<std::uint32_t, 1U> status_word{};
  mean_square.download(observed, context.stream());
  status.download(status_word, context.stream());
  context.synchronize();
  CHECK(status_word.front() == 0U);
  return observed.front();
}

TEST_CASE("Should fold RMSNorm squares by the fixed 256-lane tree when a row "
          "stays inside or crosses the workgroup") {
  // Given: width 3, squares [1, 2^24, 1]. The tree adds lanes 0 and 2 first:
  // (1+1)+2^24 is exact, so mean_square = 16777218/3 = 0x4aaaaaac, where a
  // sequential sum ties twice to 2^24 and gives 0x4aaaaaab. Width 259,
  // squares 1 at columns 0 and 1 and 2^24 at column 256: lane 0 folds columns
  // 0 and 256 (tie to 2^24) before the tree adds lane 1 (tie to 2^24), so
  // mean_square = fp32(2^24/259) = 0x477d08e5; a sequential sum gives
  // 0x477d08e7. Derived with exact rational round-half-even arithmetic.
  constexpr std::size_t lane_count = 256U;
  static_assert(backend::detail::device_rms_norm_workgroup_size == lane_count);
  constexpr std::size_t crossing_width = lane_count + 3U;
  const std::array<float, 3U> inside_row{1.0F, 4096.0F, 1.0F};
  const std::array<float, 3U> inside_scale{1.0F, 1.0F, 1.0F};
  std::array<float, crossing_width> crossing_row{};
  crossing_row[0U] = 1.0F;
  crossing_row[1U] = 1.0F;
  crossing_row[lane_count] = 4096.0F;
  std::array<float, crossing_width> crossing_scale{};
  crossing_scale.fill(1.0F);
  // When: each BF16-exact row runs through the device RMSNorm kernel.
  const std::array<float, 1U> inside{
      run_rms_mean_square(inside_row, inside_scale, 1.0F)};
  const std::array<float, 1U> crossing{
      run_rms_mean_square(crossing_row, crossing_scale, 1.0F)};
  // Then: the retained FP32 statistic is exactly the fixed-tree reduction.
  constexpr std::array<std::uint32_t, 1U> inside_expected{0x4aaaaaacU};
  constexpr std::array<std::uint32_t, 1U> crossing_expected{0x477d08e5U};
  require_words(inside, inside_expected, "width 3 mean_square");
  require_words(crossing, crossing_expected, "width 259 mean_square");
}

TEST_CASE("Should preserve finite subnormals when device RMSNorm squares a "
          "small BF16 value") {
  // Given: BF16-exact value 2^-64 (0x1f80) whose square is the FP32 subnormal
  // 2^-128 (0x00200000).
  const std::array<float, 1U> residual{std::bit_cast<float>(0x1f80'0000U)};
  const std::array<float, 1U> scale{1.0F};
  // When: the device RMSNorm kernel evaluates the row.
  const float mean_square = run_rms_mean_square(
      residual, scale, std::numeric_limits<float>::denorm_min());
  // Then: the subnormal FP32 mean_square survives instead of flushing to zero.
  CHECK(std::bit_cast<std::uint32_t>(mean_square) == 0x0020'0000U);
  CHECK(std::isfinite(mean_square));
}

[[nodiscard]] backend::detail::DeviceComputeBuffer
upload_bf16_buffer(std::span<const float> values,
                   const backend::detail::DeviceContext &context) {
  backend::detail::DeviceComputeBuffer buffer(
      values.size(), backend::detail::ComputeStorage::bfloat16);
  buffer.upload(values, context.stream());
  return buffer;
}

template <std::size_t Count>
[[nodiscard]] std::array<float, Count> finish_checked_device_output(
    const backend::detail::DeviceContext &context,
    const backend::detail::DeviceBuffer<float> &output,
    const backend::detail::DeviceBuffer<std::uint32_t> &status,
    std::string_view label) {
  backend::detail::DeviceContext::require_successful_launch(label);
  std::array<float, Count> observed{};
  std::array<std::uint32_t, 1U> status_word{};
  output.download(observed, context.stream());
  status.download(status_word, context.stream());
  context.synchronize();
  CHECK(status_word.front() == 0U);
  return observed;
}

TEST_CASE("Should reduce dense bias gradients in ascending batch order when "
          "terms cancel") {
  // Given: batch-major BF16-exact result gradients whose columns are
  // [2^24, 1, -2^24] and [-2^24, 1, 2^24] over a batch of three.
  namespace device = backend::detail;
  const std::array<float, 6U> batch_gradient{two_to_24, -two_to_24, 1.0F,
                                             1.0F,      -two_to_24, two_to_24};
  const device::DeviceContext context;
  const auto upstream = upload_bf16_buffer(batch_gradient, context);
  device::DeviceBuffer<float> bias_gradient(2U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  status.zero(context.stream(), "bias gradient order status");
  // When: the dense bias gradient kernel runs on the BF16 upstream buffer.
  device::launch_device_dense_bias_gradient({.values = upstream.data(),
                                             .offset = 0U,
                                             .row_stride = 2U,
                                             .column_stride = 1U},
                                            bias_gradient.data(), 3U, 2U,
                                            status.data(), context.stream());
  const auto observed = finish_checked_device_output<2U>(
      context, bias_gradient, status, "bias gradient order");
  // Then: the cancelling reduction publishes its ascending words cleanly.
  require_words(observed, ascending_words, "batch bias gradient");
}

[[nodiscard]] float run_rms_backward_projection(std::span<const float> gradient,
                                                std::span<const float> residual,
                                                std::span<const float> scale) {
  namespace device = backend::detail;
  const device::DeviceContext context;
  const auto grad_buf = upload_bf16_buffer(gradient, context);
  const auto res_buf = upload_bf16_buffer(residual, context);
  const auto scale_buf = upload_bf16_buffer(scale, context);
  device::DeviceBuffer<float> projection(1U);
  device::DeviceBuffer<std::uint32_t> status(1U);
  status.zero(context.stream(), "rms backward projection order status");
  const auto width = static_cast<std::uint32_t>(gradient.size());
  device::launch_device_rms_projection(
      {.values = res_buf.data(),
       .offset = 0U,
       .row_stride = width,
       .column_stride = 1U},
      {.values = scale_buf.data(), .offset = 0U, .stride = 1U},
      {.values = grad_buf.data(),
       .offset = 0U,
       .row_stride = width,
       .column_stride = 1U},
      projection.data(), 1U, width, status.data(), context.stream());
  return finish_checked_device_output<1U>(context, projection, status,
                                          "rms projection order")
      .front();
}

[[nodiscard]] std::array<float, 2U>
run_rms_backward_scale_gradient(std::span<const float> gradient,
                                std::uint32_t rows) {
  namespace device = backend::detail;
  constexpr std::uint32_t width = 2U;
  const device::DeviceContext context;
  const std::vector<float> ones_matrix(static_cast<std::size_t>(rows) * width,
                                       1.0F);
  const std::vector<float> ones_inverse(rows, 1.0F);
  const auto grad_buf = upload_bf16_buffer(gradient, context);
  const auto res_buf = upload_bf16_buffer(ones_matrix, context);
  device::DeviceBuffer<float> inverse_buf(rows);
  device::DeviceBuffer<float> scale_grad(width);
  const std::uint32_t splits =
      device::device_rms_scale_gradient_split_count(rows);
  device::DeviceBuffer<float> partials(static_cast<std::size_t>(splits) *
                                       width);
  device::DeviceBuffer<std::uint32_t> status(1U);
  inverse_buf.upload(ones_inverse, context.stream());
  status.zero(context.stream(), "rms backward scale order status");
  device::launch_device_rms_scale_gradient(
      {.values = res_buf.data(),
       .offset = 0U,
       .row_stride = width,
       .column_stride = 1U},
      {.values = grad_buf.data(),
       .offset = 0U,
       .row_stride = width,
       .column_stride = 1U},
      inverse_buf.data(),
      {.scale_gradient = scale_grad.data(), .partials = partials.data()}, rows,
      width, status.data(), context.stream());
  return finish_checked_device_output<2U>(context, scale_grad, status,
                                          "rms scale gradient order");
}

TEST_CASE("Should fold RMSNorm backward projection by the fixed 256-lane tree "
          "when inputs cross workgroup width or cancel") {
  // Given: BF16-exact rows whose per-column terms (dy * scale * residual)
  // distinguish the fixed 256-lane tree from flat ascending order, plus two
  // cancellation arrangements (one preserving 1 and one cancelling 1 in lane
  // 0).
  constexpr std::size_t lane_count = 256U;
  static_assert(backend::detail::device_rms_backward_projection_lanes ==
                lane_count);
  constexpr std::size_t crossing_width = lane_count + 3U;
  const std::array<float, 3U> ones3{1.0F, 1.0F, 1.0F};
  const std::array<float, 3U> inside_grad{1.0F, two_to_24, 1.0F};
  const std::array<float, 3U> cancel_a_grad{two_to_24, 1.0F, -two_to_24};
  std::vector<float> ones_cross(crossing_width, 1.0F);
  std::vector<float> cross_grad(crossing_width, 0.0F);
  cross_grad[0U] = 1.0F;
  cross_grad[1U] = 1.0F;
  cross_grad[lane_count] = two_to_24;
  std::vector<float> cancel_b_grad(crossing_width, 0.0F);
  cancel_b_grad[0U] = two_to_24;
  cancel_b_grad[1U] = -two_to_24;
  cancel_b_grad[lane_count] = 1.0F;

  // When: each row runs through the RMSNorm backward projection kernel.
  const std::array<float, 1U> inside{
      run_rms_backward_projection(inside_grad, ones3, ones3)};
  const std::array<float, 1U> crossing{
      run_rms_backward_projection(cross_grad, ones_cross, ones_cross)};
  const std::array<float, 1U> cancel_a{
      run_rms_backward_projection(cancel_a_grad, ones3, ones3)};
  const std::array<float, 1U> cancel_b{
      run_rms_backward_projection(cancel_b_grad, ones_cross, ones_cross)};

  // Then: every projection word matches the fixed 256-lane binary tree order
  // exactly (including both cancellation outcomes).
  require_words(inside, std::array<std::uint32_t, 1U>{0x4aaaaaacU},
                "width 3 rms backward projection");
  require_words(crossing, std::array<std::uint32_t, 1U>{0x477d08e5U},
                "width 259 rms backward projection");
  require_words(cancel_a, std::array<std::uint32_t, 1U>{0x3eaaaaabU},
                "width 3 rms backward projection cancellation");
  require_words(cancel_b, std::array<std::uint32_t, 1U>{0x00000000U},
                "width 259 rms backward projection lane-0 cancellation");
}

TEST_CASE("Should reduce RMSNorm backward scale gradients in fixed 256-row "
          "tiles when batches stay in one tile or cross tiles") {
  // Given: single-tile (rows=3) and two-tile (rows=259) BF16-exact gradients
  // with cancelling 2^24 and 1 terms placed inside vs across the 256-row split.
  constexpr std::uint32_t tile_rows = 256U;
  static_assert(backend::detail::device_rms_backward_scale_row_tile ==
                tile_rows);
  const std::array<float, 6U> single_tile{two_to_24, -two_to_24, 1.0F,
                                          1.0F,      -two_to_24, two_to_24};
  constexpr std::uint32_t two_tile_rows = tile_rows + 3U;
  std::vector<float> two_tile(static_cast<std::size_t>(two_tile_rows) * 2U,
                              0.0F);
  // Column 0: tile 0 sums 2^24, tile 1 sums (1 + -2^24) = -16777215 -> 1.0.
  two_tile[0U] = two_to_24;
  two_tile[(static_cast<std::size_t>(tile_rows) * 2U)] = 1.0F;
  two_tile[(static_cast<std::size_t>(tile_rows + 1U) * 2U)] = -two_to_24;
  // Column 1: tile 0 sums (2^24 + 1) = 2^24, tile 1 sums -2^24 -> 0.0.
  two_tile[1U] = two_to_24;
  two_tile[3U] = 1.0F;
  two_tile[(static_cast<std::size_t>(tile_rows) * 2U) + 1U] = -two_to_24;

  // When: both single-tile and two-tile scale-gradient reductions execute.
  const auto single_observed = run_rms_backward_scale_gradient(single_tile, 3U);
  const auto two_tile_observed =
      run_rms_backward_scale_gradient(two_tile, two_tile_rows);

  // Then: single-tile matches ascending order and two-tile matches exact
  // 256-row tile partials summed in ascending tile order.
  require_words(single_observed, ascending_words,
                "single-tile rms scale gradient");
  require_words(two_tile_observed,
                std::array<std::uint32_t, 2U>{0x3f800000U, 0x00000000U},
                "two-tile rms scale gradient");
}

} // namespace

#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <utility>

#include "../../source/engine/residual_swiglu_block/residual_swiglu_block_forward.hpp"
#include "engine_test_support.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;

namespace {

TEST_CASE("Should retain raw gate owners when a real BF16 block composes") {
  // Given: exact BF16 operands with inverse RMS one-half and a saturated gate.
  const std::array<std::uint16_t, 1U> residual_bits{0x3f80U};
  const std::array<std::uint16_t, 1U> scale_bits{0x3f80U};
  const std::array<std::uint16_t, 1U> up_bits{0x4000U};
  const std::array<std::uint16_t, 1U> gate_bits{0x4280U};
  const std::array<std::uint16_t, 1U> down_bits{0x3d00U};
  auto residual = support::upload(residual_bits, "block_bf16_residual");
  auto scale = support::upload(scale_bits, "block_bf16_scale");
  auto up = support::upload(up_bits, "block_bf16_up_weight");
  auto gate = support::upload(gate_bits, "block_bf16_gate_weight");
  auto down = support::upload(down_bits, "block_bf16_down_weight");
  const auto matrix_view = [](const auto &storage) {
    return support::matrix_view(storage, 1U, 1U);
  };
  const auto scale_view = support::vector_view(scale, 1U);

  // When: the graph block executes all typed operations, then its owner moves.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 1U, .right_elements = 1U, .product_elements = 1U});
  auto first = engine::detail::residual_swiglu_block_forward(
      matrix_view(residual), scale_view, matrix_view(up), matrix_view(gate),
      matrix_view(down), 3.0, workspace);
  auto result = std::move(first);

  // Then: named BF16 stores and FP32 statistics have exact expected values.
  CHECK(support::download(result.normalization_result().normalized()).front() ==
        0x3f00U);
  CHECK(
      support::download(result.normalization_result().mean_square()).front() ==
      1.0F);
  CHECK(support::download(
            result.normalization_result().inverse_root_mean_square())
            .front() == 0.5F);
  CHECK(support::download(result.up_projection_result().result()).front() ==
        0x3f80U);
  CHECK(support::download(result.gate_projection_result().result()).front() ==
        0x4200U);
  CHECK(support::download(
            result.gated_activation_result().outputs().gated_activation)
            .front() == 0x4200U);
  CHECK(support::download(result.down_projection_result().result()).front() ==
        0x3f80U);
  CHECK(support::download(result.residual_result().next_residual_stream())
            .front() == 0x4000U);
  const auto &cache = result.gated_activation_result()
                          .backward_cache()
                          .require()
                          .gate_projection;
  CHECK(cache.descriptor().element_data_type() ==
        contracts::ElementDataType::bfloat16);
  CHECK(cache.descriptor().storage_identity() ==
        contracts::StorageIdentity::for_owner(
            result.gate_projection_result().result()));
}

using BlockResult = engine::detail::ResidualSwiGluBlockForwardResult;

static_assert(!std::copy_constructible<BlockResult>);
static_assert(std::movable<BlockResult>);

void require_block_routes(const BlockResult &result) {
  support::require_route(
      result.normalization_result().route(),
      "kokkos_range_policy_rms_norm_forward_fp32",
      "ascending_model_width_statistics_store_then_normalization_no_floating_"
      "atomics");
  engine_support::require_matmul_route(result.up_projection_result().route());
  engine_support::require_matmul_route(result.gate_projection_result().route());
  support::require_route(
      result.gated_activation_result().route(),
      "kokkos_range_policy_swiglu_forward_fp32",
      "direct_elementwise_product_no_reduction_no_floating_atomics");
  engine_support::require_matmul_route(result.down_projection_result().route());
  support::require_route(
      result.residual_result().route(),
      "kokkos_range_policy_residual_forward_fp32",
      "direct_elementwise_add_no_reduction_no_floating_atomics");
}

void require_exact_block_values(const BlockResult &result) {
  const std::array<float, 4U> expected_normalized{1.5F, 4, -1.5F, 4};
  const std::array<float, 2U> expected_mean_square{12.5F, 12.5F};
  const std::array<float, 2U> expected_inverse{0.25F, 0.25F};
  const std::array<float, 4U> expected_up{5, 2.5F, -1, 5.5F};
  const std::array<float, 4U> expected_gate{100, 100, 100, 100};
  const std::array<float, 4U> expected_gated{500, 250, -100, 550};
  const std::array<float, 4U> expected_down{250, 62.5F, -50, 137.5F};
  const std::array<float, 4U> expected_next{253, 66.5F, -53, 141.5F};
  engine_support::require_exact_device_values(
      result.normalization_result().normalized(), expected_normalized);
  engine_support::require_exact_device_values(
      result.normalization_result().mean_square(), expected_mean_square);
  engine_support::require_exact_device_values(
      result.normalization_result().inverse_root_mean_square(),
      expected_inverse);
  engine_support::require_exact_device_values(
      result.up_projection_result().result(), expected_up);
  engine_support::require_exact_device_values(
      result.gate_projection_result().result(), expected_gate);
  engine_support::require_exact_device_values(
      result.gated_activation_result().outputs().gated_activation,
      expected_gated);
  engine_support::require_exact_device_values(
      result.down_projection_result().result(), expected_down);
  engine_support::require_exact_device_values(
      result.residual_result().next_residual_stream(), expected_next);
}

[[nodiscard]] std::array<const float *, 8U>
output_pointers(const BlockResult &result) {
  return {
      result.normalization_result().normalized().data(),
      result.normalization_result().mean_square().data(),
      result.normalization_result().inverse_root_mean_square().data(),
      result.up_projection_result().result().data(),
      result.gate_projection_result().result().data(),
      result.gated_activation_result().outputs().gated_activation.data(),
      result.down_projection_result().result().data(),
      result.residual_result().next_residual_stream().data(),
  };
}

void require_fresh_outputs(const BlockResult &first, const BlockResult &second,
                           std::span<const float *const> source_pointers) {
  engine_support::require_fresh_result_outputs(
      output_pointers(first), output_pointers(second), source_pointers);
}

void require_cache_owner(const backend::DeviceTensorView &cache,
                         const backend::DeviceFloatStorage &owner,
                         const ::kamerton::configuration::TensorShape &shape) {
  CHECK(cache.storage().data() == owner.data());
  CHECK(cache.descriptor().shape() == shape);
  CHECK(cache.descriptor().storage_extent_elements() == owner.extent(0));
  CHECK(cache.descriptor().storage_identity() ==
        contracts::StorageIdentity::for_owner(owner));
  CHECK(cache.descriptor().view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
}

void require_stable_cache_owners(const BlockResult &result) {
  const auto &gate_projection = result.gate_projection_result();
  const auto &up_projection = result.up_projection_result();
  const auto &gated_activation = result.gated_activation_result();
  CHECK(gated_activation.backward_cache().available());
  require_cache_owner(gated_activation.backward_cache().require().up_projection,
                      up_projection.result(), up_projection.shape());
  require_cache_owner(
      gated_activation.backward_cache().require().gate_projection,
      gate_projection.result(), gate_projection.shape());
}

TEST_CASE("Should execute one exact residual SwiGLU block when inputs are "
          "canonical") {
  // Given: an asymmetric two-row block with exact RMS and saturated SiLU KATs.
  const auto residual = engine_support::uploaded_matrix(
      std::array<float, 4U>{3, 4, -3, 4}, 2U, 2U, "block_residual");
  const auto scale = engine_support::uploaded_vector(
      std::array<float, 2U>{2, 4}, 2U, "block_scale");
  const auto up_weight = engine_support::uploaded_matrix(
      std::array<float, 4U>{2, 0.5F, -1, 1}, 2U, 2U, "block_up_weight");
  const auto gate_weight = engine_support::uploaded_matrix(
      std::array<float, 4U>{0, 25, 0, 25}, 2U, 2U, "block_gate_weight");
  const auto down_weight = engine_support::uploaded_matrix(
      std::array<float, 4U>{0.5F, 0, 0, 0.25F}, 2U, 2U, "block_down_weight");

  // When: the exact ordered block is repeated and one result moves.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 4U, .right_elements = 4U, .product_elements = 4U});
  auto first = engine::detail::residual_swiglu_block_forward(
      residual.view, scale.view, up_weight.view, gate_weight.view,
      down_weight.view, 3.5, workspace);
  const auto second = engine::detail::residual_swiglu_block_forward(
      residual.view, scale.view, up_weight.view, gate_weight.view,
      down_weight.view, 3.5, workspace);
  auto moved = std::move(first);

  // Then: every stage is exact and cache owners survive the outer move.
  require_exact_block_values(moved);
  require_exact_block_values(second);
  require_stable_cache_owners(moved);
  require_block_routes(moved);
  const std::array<const float *, 5U> sources{
      residual.storage.data(), scale.storage.data(), up_weight.storage.data(),
      gate_weight.storage.data(), down_weight.storage.data()};
  require_fresh_outputs(moved, second, sources);
}

TEST_CASE("Should preserve strided block inputs when filler guards surround "
          "them") {
  // Given: every block role uses an offset, permuted, or positive-step view.
  const float filler = std::numeric_limits<float>::quiet_NaN();
  const std::array<float, 5U> residual_values{filler, 3, 4, -3, 4};
  const std::array<float, 3U> scale_values{2, filler, 4};
  const std::array<float, 4U> up_weight_values{2, -1, 0.5F, 1};
  const std::array<float, 5U> gate_weight_values{filler, 0, 25, 0, 25};
  const std::array<float, 7U> down_weight_values{0.5F, filler, 0,    filler,
                                                 0,    filler, 0.25F};
  const auto residual = engine_support::uploaded_offset_matrix(
      residual_values, 2U, 2U, "block_offset_residual");
  const auto scale = engine_support::uploaded_strided_vector(
      scale_values, 2U, 2U, "block_strided_scale");
  const auto up_weight = engine_support::uploaded_transposed_matrix(
      up_weight_values, 2U, 2U, "block_transposed_up_weight");
  const auto gate_weight = engine_support::uploaded_offset_matrix(
      gate_weight_values, 2U, 2U, "block_offset_gate_weight");
  const auto down_weight = engine_support::uploaded_strided_matrix(
      down_weight_values, 2U, 2U, {4U, 2U}, 0U, {2U, 2U},
      "block_strided_down_weight");

  // When: the composed block traverses only each descriptor's logical values.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 4U, .right_elements = 4U, .product_elements = 4U});
  const auto result = engine::detail::residual_swiglu_block_forward(
      residual.view, scale.view, up_weight.view, gate_weight.view,
      down_weight.view, 3.5, workspace);

  // Then: results match the canonical KAT and source classes remain evidenced.
  require_exact_block_values(result);
  CHECK(result.normalization_result().residual_stream_view_class() ==
        contracts::TensorViewClass::offset_contiguous);
  CHECK(result.normalization_result().normalization_scale_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(result.up_projection_result().right_view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
  CHECK(result.gate_projection_result().right_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(result.down_projection_result().right_view_class() ==
        contracts::TensorViewClass::transposed_or_permuted_zero_offset);
  CHECK(result.residual_result().residual_stream_view_class() ==
        contracts::TensorViewClass::offset_contiguous);
  engine_support::require_exact_device_values(residual.storage,
                                              residual_values);
  engine_support::require_exact_device_values(scale.storage, scale_values);
  engine_support::require_exact_device_values(up_weight.storage,
                                              up_weight_values);
  engine_support::require_exact_device_values(gate_weight.storage,
                                              gate_weight_values);
  engine_support::require_exact_device_values(down_weight.storage,
                                              down_weight_values);
}

TEST_CASE("Should propagate typed block refusals when ranks or shapes differ") {
  // Given: valid small block roles plus rank and projection-shape violations.
  auto residual =
      support::upload(std::array<float, 2U>{3, 4}, "block_shape_residual");
  auto scale =
      support::upload(std::array<float, 2U>{1, 1}, "block_shape_scale");
  auto matrix =
      support::upload(std::array<float, 4U>{1, 0, 0, 1}, "block_shape_matrix");
  auto narrow =
      support::upload(std::array<float, 2U>{1, 1}, "block_shape_narrow");
  const auto wide_down = engine_support::uploaded_matrix(
      std::array<float, 6U>{1, 0, 0, 1, 1, 1}, 3U, 2U, "block_shape_wide");
  const auto residual_view = support::matrix_view(residual, 1U, 2U);
  const auto rank_one_residual = support::vector_view(residual, 2U);
  const auto scale_view = support::vector_view(scale, 2U);
  const auto rank_two_scale = support::matrix_view(scale, 1U, 2U);
  const auto matrix_view = support::matrix_view(matrix, 2U, 2U);
  const auto rank_one_weight = support::vector_view(matrix, 4U);
  const auto wrong_input_width = support::matrix_view(narrow, 2U, 1U);
  const auto one_output_weight = support::matrix_view(narrow, 1U, 2U);
  const auto &wide_down_weight = wide_down.view;

  // When: run exercises the stated case inputs.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 6U, .right_elements = 6U, .product_elements = 6U});
  const auto require_block_error =
      [&](const backend::DeviceTensorView &residual_role,
          const backend::DeviceTensorView &scale_role,
          const backend::DeviceTensorView &up_role,
          const backend::DeviceTensorView &gate_role,
          const backend::DeviceTensorView &down_role,
          backend::DeviceErrorCode expected) {
        // Then: existing kernel codes identify each failed composed stage.
        support::require_error(
            [&] {
              static_cast<void>(engine::detail::residual_swiglu_block_forward(
                  residual_role, scale_role, up_role, gate_role, down_role, 1.0,
                  workspace));
            },
            expected);
      };
  require_block_error(rank_one_residual, scale_view, matrix_view, matrix_view,
                      matrix_view, backend::DeviceErrorCode::rank_mismatch);
  require_block_error(residual_view, rank_two_scale, matrix_view, matrix_view,
                      matrix_view, backend::DeviceErrorCode::rank_mismatch);
  require_block_error(residual_view, scale_view, rank_one_weight, matrix_view,
                      matrix_view, backend::DeviceErrorCode::rank_mismatch);
  require_block_error(residual_view, scale_view, wrong_input_width, matrix_view,
                      matrix_view,
                      backend::DeviceErrorCode::shared_dimension_mismatch);
  require_block_error(residual_view, scale_view, matrix_view, one_output_weight,
                      matrix_view,
                      backend::DeviceErrorCode::dimension_mismatch);
  require_block_error(residual_view, scale_view, matrix_view, matrix_view,
                      wide_down_weight,
                      backend::DeviceErrorCode::dimension_mismatch);
}

} // namespace

#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "../residual_block/hip_residual_block_backward_test_support.hpp"
#include "doctest/doctest.h"
#include "hip_residual_graph_test_support.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::backend::graph_execution_test_support {

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace contracts = kamerton::contracts;
namespace dtypes = kamerton::dtypes;
namespace graph_support = kamerton::hip::backend::graph_test_support;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;

static_assert(
    !std::is_copy_constructible_v<backend::DeviceResidualGraphForwardResult>);

static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceResidualGraphForwardResult>);

static_assert(!std::is_copy_constructible_v<
              backend::DeviceInputProjectedResidualGraphForwardResult>);

static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceInputProjectedResidualGraphForwardResult>);

static_assert(!std::is_copy_constructible_v<
              backend::DeviceFinalNormalizedResidualGraphForwardResult>);

static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceFinalNormalizedResidualGraphForwardResult>);

static_assert(!std::is_copy_constructible_v<
              backend::DeviceOutputProjectedResidualGraphForwardResult>);

static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceOutputProjectedResidualGraphForwardResult>);

static_assert(
    !std::is_copy_constructible_v<backend::DeviceGraphLossForwardResult>);

static_assert(std::is_nothrow_move_constructible_v<
              backend::DeviceGraphLossForwardResult>);

inline void require_repeat(const backend::DeviceResidualBlockGradients &first,
                           const backend::DeviceResidualBlockGradients &second,
                           std::string_view block_role) {
  backend::backward_test_support::require_block_parameter_gradients_repeat(
      first, second, block_role);
}

/** Strided two-block input-projected graph paired with a strided final RMS
 * scale reused across final-normalization and output-head execution tests. */
class StridedFinalNormalizedGraph final {
public:
  StridedFinalNormalizedGraph() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::uint64_t index = 0U;
         index < backend::backward_test_support::block_model_width; ++index) {
      scale_storage_[2U * index] = nan;
      scale_storage_[(2U * index) + 1U] = index % 2U == 0U ? 1.25F : -0.75F;
    }
  }

  [[nodiscard]] const graph_support::InputProjectedPositiveStrideGraph &
  graph() const {
    return graph_;
  }

  [[nodiscard]] dtypes::TensorView<float> scale() const {
    return backend::backward_test_support::offset_vector_view(
        scale_storage_, backend::backward_test_support::block_model_width, 2U,
        1U);
  }

  [[nodiscard]] backend::DeviceFinalNormalizedResidualGraphForwardRequest
  request() const {
    return {
        .graph = graph_.request(),
        .final_normalization_scale = scale(),
    };
  }

private:
  graph_support::InputProjectedPositiveStrideGraph graph_;
  std::array<float, 2U * backend::backward_test_support::block_model_width>
      scale_storage_{};
};

class ContiguousBlockSequenceCopy final {
public:
  explicit ContiguousBlockSequenceCopy(
      std::span<const backend::DeviceResidualBlockParameters> source_blocks) {
    storage_.reserve(source_blocks.size());
    for (const auto &block : source_blocks) {
      storage_.push_back(
          backend::backward_test_support::
              ContiguousResidualBlockParametersCopy::from_parameters(block));
    }
    views_.reserve(storage_.size());
    for (const auto &block : storage_) {
      views_.push_back(block.parameters());
    }
  }

  ContiguousBlockSequenceCopy(const ContiguousBlockSequenceCopy &) = delete;
  ContiguousBlockSequenceCopy &
  operator=(const ContiguousBlockSequenceCopy &) = delete;
  ContiguousBlockSequenceCopy(ContiguousBlockSequenceCopy &&) = delete;
  ContiguousBlockSequenceCopy &
  operator=(ContiguousBlockSequenceCopy &&) = delete;
  ~ContiguousBlockSequenceCopy() = default;

  [[nodiscard]] std::span<const backend::DeviceResidualBlockParameters>
  blocks() const {
    return views_;
  }

private:
  std::vector<
      backend::backward_test_support::ContiguousResidualBlockParametersCopy>
      storage_;
  std::vector<backend::DeviceResidualBlockParameters> views_;
};

class ContiguousResidualGraphCopy final {
public:
  explicit ContiguousResidualGraphCopy(
      const backend::DeviceResidualGraphForwardRequest &source)
      : residual_stream_(
            support::materialize_contiguous(source.residual_stream)),
        blocks_(source.blocks), rms_epsilon_(source.rms_epsilon) {}

  [[nodiscard]] backend::DeviceResidualGraphForwardRequest request() const {
    return {
        .residual_stream = residual_stream_.view(),
        .blocks = blocks_.blocks(),
        .rms_epsilon = rms_epsilon_,
    };
  }

private:
  dtypes::OwnedTensor<float> residual_stream_;
  ContiguousBlockSequenceCopy blocks_;
  double rms_epsilon_ = 0.0;
};

class ContiguousInputProjectedGraphCopy final {
public:
  explicit ContiguousInputProjectedGraphCopy(
      const backend::DeviceInputProjectedResidualGraphForwardRequest &source)
      : input_(support::materialize_contiguous(source.input)),
        weight_(
            support::materialize_contiguous(source.input_projection_weight)),
        blocks_(source.blocks), rms_epsilon_(source.rms_epsilon) {}

  [[nodiscard]] backend::DeviceInputProjectedResidualGraphForwardRequest
  request() const {
    return {
        .input = input_.view(),
        .input_projection_weight = weight_.view(),
        .blocks = blocks_.blocks(),
        .rms_epsilon = rms_epsilon_,
    };
  }

private:
  dtypes::OwnedTensor<float> input_;
  dtypes::OwnedTensor<float> weight_;
  ContiguousBlockSequenceCopy blocks_;
  double rms_epsilon_ = 0.0;
};

class ContiguousFinalNormalizedGraphCopy final {
public:
  explicit ContiguousFinalNormalizedGraphCopy(
      const backend::DeviceFinalNormalizedResidualGraphForwardRequest &source)
      : graph_(source.graph), scale_(support::materialize_contiguous(
                                  source.final_normalization_scale)) {}

  [[nodiscard]] backend::DeviceFinalNormalizedResidualGraphForwardRequest
  request() const {
    return {
        .graph = graph_.request(),
        .final_normalization_scale = scale_.view(),
    };
  }

private:
  ContiguousInputProjectedGraphCopy graph_;
  dtypes::OwnedTensor<float> scale_;
};

class ContiguousOutputProjectedGraphCopy final {
public:
  explicit ContiguousOutputProjectedGraphCopy(
      const backend::DeviceOutputProjectedResidualGraphForwardRequest &source)
      : graph_(source.graph), weight_(support::materialize_contiguous(
                                  source.output_projection_weight)),
        bias_(source.output_projection_bias.has_value()
                  ? std::optional<dtypes::OwnedTensor<float>>(
                        support::materialize_contiguous(
                            *source.output_projection_bias))
                  : std::nullopt) {}

  [[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
  request() const {
    return {
        .graph = graph_.request(),
        .output_projection_weight = weight_.view(),
        .output_projection_bias =
            bias_.has_value()
                ? std::optional<dtypes::TensorView<float>>(bias_->view())
                : std::nullopt,
    };
  }

private:
  ContiguousFinalNormalizedGraphCopy graph_;
  dtypes::OwnedTensor<float> weight_;
  std::optional<dtypes::OwnedTensor<float>> bias_;
};

[[nodiscard]] inline const dtypes::OwnedTensor<float> &require_bias_gradient(
    const std::optional<dtypes::OwnedTensor<float>> &gradient) {
  if (!gradient.has_value()) {
    throw std::runtime_error("expected output-head bias gradient is absent");
  }
  return *gradient;
}

template <typename Gradients, typename Check>
void check_head_gradients(
    const Gradients &actual, std::span<const float> expected_scale,
    std::span<const float> expected_weight,
    std::optional<std::span<const float>> expected_bias_values,
    std::string_view role, Check &&check) {
  check(actual.final_normalization_scale_gradient.values(), expected_scale,
        std::string(role) + " final-normalization scale gradient");
  check(actual.output_projection_weight_gradient.values(), expected_weight,
        std::string(role) + " output-head weight gradient");
  if (expected_bias_values.has_value()) {
    REQUIRE(actual.output_projection_bias_gradient.has_value());
    check(
        require_bias_gradient(actual.output_projection_bias_gradient).values(),
        *expected_bias_values,
        std::string(role) + " output-head bias gradient");
  } else {
    CHECK_FALSE(actual.output_projection_bias_gradient.has_value());
  }
}

template <typename Gradients>
void require_prefix_gradients_repeat(const Gradients &first,
                                     const Gradients &second,
                                     std::string_view role) {
  support::require_finite_and_repeats(first.input_gradient.values(),
                                      second.input_gradient.values(),
                                      std::string(role) + " input gradient");
  support::require_finite_and_repeats(
      first.input_projection_weight_gradient.values(),
      second.input_projection_weight_gradient.values(),
      std::string(role) + " input-projection weight gradient");
  REQUIRE(first.blocks.size() == 2U);
  REQUIRE(second.blocks.size() == 2U);
  require_repeat(first.blocks[0U], second.blocks[0U],
                 std::string(role) + " first block");
  require_repeat(first.blocks[1U], second.blocks[1U],
                 std::string(role) + " second block");
}

inline void require_no_bias_gradient(
    const std::optional<dtypes::OwnedTensor<float>> &gradient) {
  CHECK_FALSE(gradient.has_value());
}

template <typename Gradients>
void require_repeat(const Gradients &first, const Gradients &second,
                    std::string_view role, bool expected_bias = true) {
  require_prefix_gradients_repeat(first, second, role);
  if (!expected_bias) {
    require_no_bias_gradient(second.output_projection_bias_gradient);
  }
  const std::optional<std::span<const float>> bias =
      expected_bias
          ? std::optional<std::span<const float>>(
                require_bias_gradient(second.output_projection_bias_gradient)
                    .values())
          : std::nullopt;
  check_head_gradients(first,
                       second.final_normalization_scale_gradient.values(),
                       second.output_projection_weight_gradient.values(), bias,
                       role, support::require_finite_and_repeats);
}

inline void require_canonical_tensor(
    const dtypes::OwnedTensor<float> &actual,
    const ::kamerton::configuration::TensorShape &expected_shape) {
  CHECK(actual.shape() == expected_shape);
  CHECK(actual.view().descriptor().view_class() ==
        contracts::TensorViewClass::contiguous_zero_offset_row_major);
}

template <typename Gradients>
inline void
require_canonical_prefix_gradients(const Gradients &actual,
                                   const StridedFinalNormalizedGraph &strided) {
  require_canonical_tensor(actual.input_gradient,
                           strided.graph().input().descriptor().shape());
  require_canonical_tensor(actual.input_projection_weight_gradient,
                           strided.graph().weight().descriptor().shape());
  require_canonical_tensor(actual.final_normalization_scale_gradient,
                           strided.scale().descriptor().shape());
}

template <typename ForwardResult>
inline void require_input_projection_views(const ForwardResult &actual) {
  CHECK(actual.input_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
  CHECK(actual.input_projection_weight_view_class() ==
        contracts::TensorViewClass::transposed_or_permuted_zero_offset);
}

inline void require_output_bias_view(
    const backend::DeviceOutputProjectedResidualGraphForwardResult &actual,
    bool expected_bias) {
  if (!expected_bias) {
    CHECK_FALSE(actual.output_projection_bias_view_class().has_value());
    return;
  }
  REQUIRE(actual.output_projection_bias_view_class().has_value());
  CHECK(actual.output_projection_bias_view_class() ==
        contracts::TensorViewClass::strided_noncontiguous);
}

inline void require_output_head_route(const backend::DeviceRouteEvidence &route,
                                      bool backward) {
  const std::string_view numeric =
      backward ? "vendor_bf16_fp32_accumulation_native_fp32_statistics_output_"
                 "projected_residual_graph_backward"
               : "vendor_bf16_fp32_accumulation_native_fp32_statistics_output_"
                 "projected_residual_graph_forward";
  const std::string_view reduction =
      backward ? "actual_per_product_vendor_matrix_reduction_ascending_output_"
                 "head_final_rms_block_and_input_projection_gradients_no_"
                 "floating_atomics"
               : "actual_per_product_vendor_matrix_reduction_ascending_input_"
                 "and_block_projections_fixed_binary_tree_256_final_rms_norm_"
                 "then_ascending_output_projection_and_optional_bias_no_"
                 "floating_atomics";
  CHECK(route.numeric_route == numeric);
  CHECK(route.reduction_route == reduction);
  CHECK(route.runtime_architecture.starts_with("gfx1151"));
  CHECK(route.layout_materialization_count == 0U);
}

} // namespace kamerton::hip::backend::graph_execution_test_support

#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string_view>

#include "../kokkos_device_test_support.hpp"
#include "kamerton/kokkos/backend/rms_norm_backward.hpp"

namespace kamerton::kokkos::backend::test_support {

/** Shared rank-one/rank-two/mismatching views for RMSNorm shape refusal
 * tests. */
struct RmsNormShapeViews final {
  DeviceFloatStorage matrix_storage;
  DeviceFloatStorage scale_storage;
  DeviceTensorView matrix;
  DeviceTensorView matrix_as_vector;
  DeviceTensorView scale;
  DeviceTensorView scale_as_matrix;
  DeviceTensorView short_scale;

  explicit RmsNormShapeViews(std::string_view scale_label)
      : matrix_storage(
            upload(std::array<float, 4U>{1, 2, 3, 4}, "rms_shape_matrix")),
        scale_storage(upload(std::array<float, 2U>{1, 1}, scale_label)),
        matrix(matrix_view(matrix_storage, 2U, 2U)),
        matrix_as_vector(vector_view(matrix_storage, 4U)),
        scale(vector_view(scale_storage, 2U)),
        scale_as_matrix(matrix_view(scale_storage, 1U, 2U)),
        short_scale(
            scale_storage,
            descriptor(scale_storage, std::array<std::uint64_t, 1U>{1},
                       std::array<std::uint64_t, 1U>{1}, 0U,
                       std::array<std::uint8_t, 1U>{0},
                       contracts::NormalizedLayoutTransform::identity(1U))) {}

  RmsNormShapeViews(const RmsNormShapeViews &) = delete;
  RmsNormShapeViews &operator=(const RmsNormShapeViews &) = delete;
  RmsNormShapeViews(RmsNormShapeViews &&) = delete;
  RmsNormShapeViews &operator=(RmsNormShapeViews &&) = delete;
};

/** Shared unit finite and infinite role views for RMSNorm refusal tests. */
struct RmsNormNonfiniteScalarViews final {
  DeviceFloatStorage one_storage;
  DeviceFloatStorage infinity_storage;
  DeviceTensorView one_matrix;
  DeviceTensorView one_vector;
  DeviceTensorView infinity_matrix;
  DeviceTensorView infinity_vector;

  explicit RmsNormNonfiniteScalarViews(std::string_view label_prefix)
      : one_storage(upload(std::array<float, 1U>{1},
                           std::string(label_prefix) + "_one")),
        infinity_storage(upload(
            std::array<float, 1U>{std::numeric_limits<float>::infinity()},
            std::string(label_prefix) + "_infinity")),
        one_matrix(matrix_view(one_storage, 1U, 1U)),
        one_vector(vector_view(one_storage, 1U)),
        infinity_matrix(matrix_view(infinity_storage, 1U, 1U)),
        infinity_vector(vector_view(infinity_storage, 1U)) {}

  RmsNormNonfiniteScalarViews(const RmsNormNonfiniteScalarViews &) = delete;
  RmsNormNonfiniteScalarViews &
  operator=(const RmsNormNonfiniteScalarViews &) = delete;
  RmsNormNonfiniteScalarViews(RmsNormNonfiniteScalarViews &&) = delete;
  RmsNormNonfiniteScalarViews &
  operator=(RmsNormNonfiniteScalarViews &&) = delete;
};

inline void require_rms_norm_backward(
    const DeviceTensorView &residual_stream,
    const DeviceTensorView &normalization_scale,
    const DeviceTensorView &result_gradient,
    const DeviceTensorView &inverse_root_mean_square,
    const std::array<contracts::TensorViewClass, 4U> &expected_classes) {
  const auto first =
      device_rms_norm_backward(residual_stream, normalization_scale,
                               result_gradient, inverse_root_mean_square);
  const auto second =
      device_rms_norm_backward(residual_stream, normalization_scale,
                               result_gradient, inverse_root_mean_square);
  const std::array<float, 4U> expected_input{-0.203125F, 0.5625F, -0.21875F,
                                             0.875F};
  const std::array<float, 2U> expected_scale{4.5F, 8.0F};

  require_repeated_values(first.input_gradient(), second.input_gradient(),
                          expected_input);
  require_repeated_values(first.normalization_scale_gradient(),
                          second.normalization_scale_gradient(),
                          expected_scale);
  CHECK(first.input_gradient_shape() == residual_stream.descriptor().shape());
  CHECK(first.normalization_scale_gradient_shape() ==
        normalization_scale.descriptor().shape());
  CHECK(first.residual_stream_view_class() == expected_classes[0U]);
  CHECK(first.normalization_scale_view_class() == expected_classes[1U]);
  CHECK(first.result_gradient_view_class() == expected_classes[2U]);
  CHECK(first.inverse_root_mean_square_view_class() == expected_classes[3U]);
  require_outputs_disjoint({first.input_gradient().data(),
                            first.normalization_scale_gradient().data()},
                           residual_stream, normalization_scale,
                           result_gradient, inverse_root_mean_square);
  require_route(first.route(), "kokkos_range_policy_rms_norm_backward_fp32",
                "ascending_model_width_projection_store_then_batch_scale_"
                "gradient_no_floating_atomics");
}

} // namespace kamerton::kokkos::backend::test_support

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../hip_device_execution_test_support.hpp"
#include "../hip_device_test_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::backend::backward_test_support {

template <typename Element, std::size_t Extent>
[[nodiscard]] inline dtypes::TensorView<Element>
offset_vector_view(const std::array<Element, Extent> &storage,
                   std::uint64_t length, std::uint64_t stride = 1U,
                   std::uint64_t offset = 1U) {
  return test_support::view(storage, std::array<std::uint64_t, 1U>{length},
                            std::array<std::uint64_t, 1U>{stride}, offset,
                            std::array<std::uint8_t, 1U>{0U},
                            contracts::NormalizedLayoutTransform::identity(1U));
}

template <std::size_t Extent>
[[nodiscard]] inline dtypes::TensorView<float>
offset_matrix_view(const std::array<float, Extent> &storage, std::uint64_t rows,
                   std::uint64_t columns, std::uint64_t row_stride,
                   std::uint64_t column_stride = 1U,
                   std::uint64_t offset = 0U) {
  return test_support::view(
      storage, std::array<std::uint64_t, 2U>{rows, columns},
      std::array<std::uint64_t, 2U>{row_stride, column_stride}, offset,
      std::array<std::uint8_t, 2U>{0U, 1U},
      contracts::NormalizedLayoutTransform::identity(2U));
}

template <std::size_t Extent>
[[nodiscard]] inline dtypes::TensorView<float>
transposed_matrix_view(const std::array<float, Extent> &storage,
                       std::uint64_t rows, std::uint64_t columns,
                       std::uint64_t column_stride, std::uint64_t offset = 0U) {
  const std::array<std::uint8_t, 2U> axes{1U, 0U};
  const std::array<std::uint64_t, 2U> steps{1U, 1U};
  return test_support::view(
      storage, std::array<std::uint64_t, 2U>{rows, columns},
      std::array<std::uint64_t, 2U>{1U, column_stride}, offset, axes,
      contracts::NormalizedLayoutTransform(axes, steps));
}

[[nodiscard]] inline std::string format_role(std::string_view prefix,
                                             std::string_view suffix) {
  if (prefix.empty()) {
    return std::string(suffix);
  }
  return std::string(prefix) + " " + std::string(suffix);
}

inline constexpr std::uint64_t block_batch_rows = 2U;
inline constexpr std::uint64_t block_model_width = 16U;
inline constexpr std::uint64_t block_intermediate_width = 24U;

template <std::uint64_t Rows, std::uint64_t Columns>
[[nodiscard]] constexpr std::array<float, Rows *(Columns + 1U)>
make_offset_matrix_storage(float base, float step) noexcept {
  std::array<float, Rows *(Columns + 1U)> storage{};
  for (std::uint64_t row = 0U; row < Rows; ++row) {
    storage[row * (Columns + 1U)] = 99.0F;
    for (std::uint64_t col = 0U; col < Columns; ++col) {
      const auto slot = static_cast<int>((row * 5U + col * 3U) % 5U) - 2;
      storage[(row * (Columns + 1U)) + 1U + col] =
          base + (static_cast<float>(slot) * step);
    }
  }
  return storage;
}

template <std::uint64_t Length>
[[nodiscard]] constexpr std::array<float, Length + 1U>
make_offset_vector_storage() noexcept {
  std::array<float, Length + 1U> storage{};
  storage[0U] = 99.0F;
  for (std::uint64_t index = 0U; index < Length; ++index) {
    storage[1U + index] = index % 2U == 0U ? 1.5F : 0.5F;
  }
  return storage;
}

class PositiveStrideBlock final {
public:
  [[nodiscard]] DeviceResidualBlockForwardRequest request() const {
    return {
        .residual_stream =
            offset_matrix_view(residual_, block_batch_rows, block_model_width,
                               block_model_width + 1U, 1U, 1U),
        .normalization_scale =
            offset_vector_view(scale_, block_model_width, 1U, 1U),
        .up_projection_weight = offset_matrix_view(
            up_weight_, block_intermediate_width, block_model_width,
            block_model_width + 1U, 1U, 1U),
        .gate_projection_weight = offset_matrix_view(
            gate_weight_, block_intermediate_width, block_model_width,
            block_model_width + 1U, 1U, 1U),
        .down_projection_weight = offset_matrix_view(
            down_weight_, block_model_width, block_intermediate_width,
            block_intermediate_width + 1U, 1U, 1U),
        .rms_epsilon = 3.5,
    };
  }

  [[nodiscard]] DeviceResidualBlockParameters parameters() const {
    const auto block_request = request();
    return {
        .normalization_scale = block_request.normalization_scale,
        .up_projection_weight = block_request.up_projection_weight,
        .gate_projection_weight = block_request.gate_projection_weight,
        .down_projection_weight = block_request.down_projection_weight,
    };
  }

  [[nodiscard]] DeviceResidualBlockForwardRequest
  request_with_residual(dtypes::TensorView<float> residual_stream) const {
    const auto block_parameters = parameters();
    return {
        .residual_stream = residual_stream,
        .normalization_scale = block_parameters.normalization_scale,
        .up_projection_weight = block_parameters.up_projection_weight,
        .gate_projection_weight = block_parameters.gate_projection_weight,
        .down_projection_weight = block_parameters.down_projection_weight,
        .rms_epsilon = request().rms_epsilon,
    };
  }

  [[nodiscard]] dtypes::TensorView<float> result_gradient() const {
    return offset_matrix_view(result_gradient_, block_batch_rows,
                              block_model_width, block_model_width + 1U, 1U,
                              1U);
  }

private:
  const std::array<float, block_batch_rows *(block_model_width + 1U)>
      residual_ =
          make_offset_matrix_storage<block_batch_rows, block_model_width>(
              0.5F, 0.25F);
  const std::array<float, block_model_width + 1U> scale_ =
      make_offset_vector_storage<block_model_width>();
  const std::array<float, block_intermediate_width *(block_model_width + 1U)>
      up_weight_ =
          make_offset_matrix_storage<block_intermediate_width,
                                     block_model_width>(0.125F, 0.125F);
  const std::array<float, block_intermediate_width *(block_model_width + 1U)>
      gate_weight_ =
          make_offset_matrix_storage<block_intermediate_width,
                                     block_model_width>(0.0F, 0.125F);
  const std::array<float, block_model_width *(block_intermediate_width + 1U)>
      down_weight_ = make_offset_matrix_storage<block_model_width,
                                                block_intermediate_width>(
          0.0625F, 0.0625F);
  const std::array<float, block_batch_rows *(block_model_width + 1U)>
      result_gradient_ =
          make_offset_matrix_storage<block_batch_rows, block_model_width>(
              0.25F, 0.25F);
};

template <typename Check>
inline void
check_block_parameter_gradients(std::array<std::span<const float>, 4U> actual,
                                std::array<std::span<const float>, 4U> expected,
                                std::string_view role_prefix, Check &&check) {
  constexpr std::array<std::string_view, 4U> roles{{
      "normalization-scale gradient",
      "up-projection weight gradient",
      "gate-projection weight gradient",
      "down-projection weight gradient",
  }};
  for (std::size_t index = 0U; index < roles.size(); ++index) {
    check(actual[index], expected[index],
          format_role(role_prefix, roles[index]));
  }
}

template <typename Gradients>
[[nodiscard]] inline std::array<std::span<const float>, 4U>
block_gradient_spans(const Gradients &gradients) {
  return {gradients.normalization_scale_gradient.values(),
          gradients.up_projection_weight_gradient.values(),
          gradients.gate_projection_weight_gradient.values(),
          gradients.down_projection_weight_gradient.values()};
}

struct ContiguousResidualBlockParametersCopy final {
  dtypes::OwnedTensor<float> normalization_scale;
  dtypes::OwnedTensor<float> up_projection_weight;
  dtypes::OwnedTensor<float> gate_projection_weight;
  dtypes::OwnedTensor<float> down_projection_weight;

  [[nodiscard]] static ContiguousResidualBlockParametersCopy
  from_parameters(const DeviceResidualBlockParameters &source) {
    return {
        .normalization_scale =
            test_support::materialize_contiguous(source.normalization_scale),
        .up_projection_weight =
            test_support::materialize_contiguous(source.up_projection_weight),
        .gate_projection_weight =
            test_support::materialize_contiguous(source.gate_projection_weight),
        .down_projection_weight =
            test_support::materialize_contiguous(source.down_projection_weight),
    };
  }

  [[nodiscard]] DeviceResidualBlockParameters parameters() const {
    return {
        .normalization_scale = normalization_scale.view(),
        .up_projection_weight = up_projection_weight.view(),
        .gate_projection_weight = gate_projection_weight.view(),
        .down_projection_weight = down_projection_weight.view(),
    };
  }
};

struct ContiguousResidualBlockCopy final {
  dtypes::OwnedTensor<float> residual_stream;
  ContiguousResidualBlockParametersCopy weights;
  double rms_epsilon = 0.0;

  [[nodiscard]] static ContiguousResidualBlockCopy
  from_request(const DeviceResidualBlockForwardRequest &source) {
    return {
        .residual_stream =
            test_support::materialize_contiguous(source.residual_stream),
        .weights = ContiguousResidualBlockParametersCopy::from_parameters({
            .normalization_scale = source.normalization_scale,
            .up_projection_weight = source.up_projection_weight,
            .gate_projection_weight = source.gate_projection_weight,
            .down_projection_weight = source.down_projection_weight,
        }),
        .rms_epsilon = source.rms_epsilon,
    };
  }

  [[nodiscard]] DeviceResidualBlockForwardRequest request() const {
    const auto block = weights.parameters();
    return {
        .residual_stream = residual_stream.view(),
        .normalization_scale = block.normalization_scale,
        .up_projection_weight = block.up_projection_weight,
        .gate_projection_weight = block.gate_projection_weight,
        .down_projection_weight = block.down_projection_weight,
        .rms_epsilon = rms_epsilon,
    };
  }
};

template <typename Gradients>
inline void
require_block_parameter_gradients_repeat(const Gradients &first,
                                         const Gradients &second,
                                         std::string_view role_prefix = "") {
  check_block_parameter_gradients(block_gradient_spans(first),
                                  block_gradient_spans(second), role_prefix,
                                  test_support::require_finite_and_repeats);
}

inline void require_repeat(const DeviceResidualBlockBackwardResult &first,
                           const DeviceResidualBlockBackwardResult &second) {
  test_support::require_finite_and_repeats(
      first.residual_stream_gradient.values(),
      second.residual_stream_gradient.values(), "residual-stream gradient");
  require_block_parameter_gradients_repeat(first, second);
}

} // namespace kamerton::hip::backend::backward_test_support

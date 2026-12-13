#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "../device_storage/device_compute_buffer.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

struct ResidualBlockDimensions final {
  std::uint32_t rows;
  std::uint32_t model_width;
  std::uint32_t intermediate_width;
  ::kamerton::configuration::TensorShape residual_shape;
  ::kamerton::configuration::TensorShape intermediate_shape;
  ComputeStorage compute_storage = ComputeStorage::binary32;
};

struct BlockParameterShapes final {
  ::kamerton::configuration::TensorShape scale;
  ::kamerton::configuration::TensorShape expansion;
  ::kamerton::configuration::TensorShape contraction;
};

[[nodiscard]] inline BlockParameterShapes
block_parameter_shapes(const ResidualBlockDimensions &dimensions) {
  return {
      .scale = ::kamerton::configuration::TensorShape(
          std::array<std::uint64_t, 1U>{dimensions.model_width}),
      .expansion =
          ::kamerton::configuration::TensorShape(std::array<std::uint64_t, 2U>{
              dimensions.intermediate_width,
              dimensions.model_width,
          }),
      .contraction =
          ::kamerton::configuration::TensorShape(std::array<std::uint64_t, 2U>{
              dimensions.model_width,
              dimensions.intermediate_width,
          }),
  };
}

struct StagedResidualBlockParameters final {
  std::vector<float> normalization_scale;
  std::vector<float> up_projection_weight;
  std::vector<float> gate_projection_weight;
  std::vector<float> down_projection_weight;
  contracts::TensorViewDescriptor normalization_scale_descriptor;
  contracts::TensorViewDescriptor up_weight_descriptor;
  contracts::TensorViewDescriptor gate_weight_descriptor;
  contracts::TensorViewDescriptor down_weight_descriptor;
};

struct StagedResidualGraphInputs final {
  std::vector<float> residual_stream;
  contracts::TensorViewDescriptor residual_descriptor;
  std::vector<StagedResidualBlockParameters> block_parameters;
};

/** Non-owning parameter borrows required by one residual block. */
struct DeviceResidualBlockParameterViews final {
  DeviceVectorView normalization_scale;
  DeviceMatrixView up_projection_weight;
  DeviceMatrixView gate_projection_weight;
  DeviceMatrixView down_projection_weight;
};

/** Owns one block's persistent device parameter buffers. */
class DeviceResidualBlockParameterStorage final {
public:
  ~DeviceResidualBlockParameterStorage() = default;

  explicit DeviceResidualBlockParameterStorage(
      const StagedResidualBlockParameters &parameters, DeviceContext &context);

  DeviceResidualBlockParameterStorage(
      const DeviceResidualBlockParameterStorage &) = delete;
  DeviceResidualBlockParameterStorage &
  operator=(const DeviceResidualBlockParameterStorage &) = delete;
  DeviceResidualBlockParameterStorage(DeviceResidualBlockParameterStorage &&) =
      delete;
  DeviceResidualBlockParameterStorage &
  operator=(DeviceResidualBlockParameterStorage &&) = delete;

  void upload(const StagedResidualBlockParameters &parameters,
              DeviceContext &context);
  void upload(const DeviceResidentBlockViews &parameters,
              HipOptimizerDevicePort &port);
  [[nodiscard]] const DeviceResidualBlockParameterViews &views() const noexcept;
  [[nodiscard]] std::size_t resident_byte_count() const noexcept {
    return normalization_scale_.resident_byte_count() +
           up_projection_weight_.resident_byte_count() +
           gate_projection_weight_.resident_byte_count() +
           down_projection_weight_.resident_byte_count();
  }

private:
  friend class DeviceGraphCacheCodec;
  DeviceComputeBuffer normalization_scale_;
  DeviceComputeBuffer up_projection_weight_;
  DeviceComputeBuffer gate_projection_weight_;
  DeviceComputeBuffer down_projection_weight_;
  DeviceResidualBlockParameterViews views_;
  hipStream_t stream_;
};

/**
 * Owns one block's device activations and status, while borrowing the residual
 * input and persistent parameter buffers from a longer-lived graph owner.
 */
class DeviceResidualBlockActivationCache final {
public:
  ~DeviceResidualBlockActivationCache() = default;

  DeviceResidualBlockActivationCache(
      ResidualBlockDimensions dimensions, DeviceMatrixView residual_stream,
      DeviceResidualBlockParameterViews parameters,
      DeviceContext &owner_context);

  DeviceResidualBlockActivationCache(
      const DeviceResidualBlockActivationCache &) = delete;
  DeviceResidualBlockActivationCache &
  operator=(const DeviceResidualBlockActivationCache &) = delete;
  DeviceResidualBlockActivationCache(DeviceResidualBlockActivationCache &&) =
      delete;
  DeviceResidualBlockActivationCache &
  operator=(DeviceResidualBlockActivationCache &&) = delete;

  void execute(float compute_epsilon, DeviceContext &context);
  void download_next_residual(std::span<float> result,
                              DeviceContext &context) const {
    download_buffer(next_residual_stream_, result, context);
  }
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const {
    download_buffer(nonfinite_status_, nonfinite_status, context);
  }
  void reset_nonfinite_status(DeviceContext &context);

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] const ResidualBlockDimensions &dimensions() const noexcept;
  [[nodiscard]] const DeviceMatrixView &residual_stream() const noexcept;
  [[nodiscard]] const DeviceResidualBlockParameterViews &
  parameters() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer normalized() const noexcept;
  [[nodiscard]] const float *inverse_root_mean_square() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer up_projection() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer gate_projection() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer gated_activation() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer next_residual_stream() const noexcept;
  [[nodiscard]] std::uint32_t *nonfinite_status() noexcept;

private:
  friend class DeviceGraphCacheCodec;
  void execute_normalization(float compute_epsilon, DeviceContext &context);
  void execute_expansion(DeviceContext &context);
  void execute_contraction(DeviceContext &context);

  ResidualBlockDimensions dimensions_;
  DeviceMatrixView residual_stream_;
  DeviceResidualBlockParameterViews parameters_;
  const DeviceContext *owner_context_;
  DeviceComputeBuffer normalized_;
  DeviceBuffer<float> mean_square_;
  DeviceBuffer<float> inverse_root_mean_square_;
  DeviceComputeBuffer up_projection_;
  DeviceComputeBuffer gate_projection_;
  DeviceComputeBuffer gated_activation_;
  DeviceComputeBuffer next_residual_stream_;
  DeviceBuffer<std::uint32_t> nonfinite_status_;
};

/** Owns the persistent buffers and ordered activation caches for N >= 1. */
class DeviceResidualGraphForwardState final {
public:
  ~DeviceResidualGraphForwardState() = default;

  void upload_parameters(std::span<const DeviceResidentBlockViews> parameters,
                         HipOptimizerDevicePort &port);

  DeviceResidualGraphForwardState(
      const StagedResidualGraphInputs &inputs,
      std::span<const ResidualBlockDimensions> dimensions,
      DeviceContext &owner_context);
  DeviceResidualGraphForwardState(
      std::span<const StagedResidualBlockParameters> block_parameters,
      std::span<const ResidualBlockDimensions> dimensions,
      DeviceMatrixView initial_residual_stream, DeviceContext &owner_context);

  DeviceResidualGraphForwardState(const DeviceResidualGraphForwardState &) =
      delete;
  DeviceResidualGraphForwardState &
  operator=(const DeviceResidualGraphForwardState &) = delete;
  DeviceResidualGraphForwardState(DeviceResidualGraphForwardState &&) = delete;
  DeviceResidualGraphForwardState &
  operator=(DeviceResidualGraphForwardState &&) = delete;

  void upload_inputs(const StagedResidualGraphInputs &inputs,
                     DeviceContext &context);
  void upload_parameters(
      std::span<const StagedResidualBlockParameters> block_parameters,
      DeviceContext &context);
  void execute(float compute_epsilon, DeviceContext &context);
  void download_next_residual(std::span<float> result,
                              std::span<std::uint32_t> nonfinite_status,
                              DeviceContext &context) const;
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const;

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] std::size_t block_count() const noexcept;
  [[nodiscard]] DeviceResidualBlockActivationCache &
  activation_cache(std::size_t block_index);
  [[nodiscard]] const DeviceResidualBlockActivationCache &
  activation_cache(std::size_t block_index) const;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  residual_shape() const noexcept;

private:
  friend class DeviceGraphCacheCodec;
  void
  initialize(std::span<const StagedResidualBlockParameters> block_parameters,
             std::span<const ResidualBlockDimensions> dimensions,
             DeviceMatrixView initial_residual_stream,
             DeviceContext &owner_context);

  std::optional<DeviceComputeBuffer> residual_stream_;
  const DeviceContext *owner_context_;
  std::vector<std::unique_ptr<DeviceResidualBlockParameterStorage>>
      parameter_storage_;
  std::vector<std::unique_ptr<DeviceResidualBlockActivationCache>>
      activation_caches_;
};

} // namespace kamerton::hip::backend::detail

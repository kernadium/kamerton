#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "../device_storage/device_compute_buffer.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "../nonfinite_device_status/device_nonfinite_status_owner.hpp"
#include "../residual_block/residual_block_state.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

/** Host staging and validated dimensions for one input projection. */
struct StagedInputProjectionInputs final {
  std::vector<float> input;
  std::vector<float> weight;
  contracts::TensorViewDescriptor input_descriptor;
  contracts::TensorViewDescriptor weight_descriptor;
  ::kamerton::configuration::TensorShape projected_residual_shape;
  std::uint32_t rows;
  std::uint32_t input_width;
  std::uint32_t model_width;
};

/** Owns the retained input projection and the graph cache that borrows it. */
class DeviceInputProjectedResidualGraphForwardState final {
public:
  struct StatusDestinations final {
    std::span<std::uint32_t> projection_status;
    std::span<std::uint32_t> block_status;
  };

  ~DeviceInputProjectedResidualGraphForwardState() = default;

  DeviceInputProjectedResidualGraphForwardState(
      const StagedInputProjectionInputs &projection,
      std::span<const StagedResidualBlockParameters> block_parameters,
      std::span<const ResidualBlockDimensions> block_dimensions,
      DeviceContext &owner_context);

  DeviceInputProjectedResidualGraphForwardState(
      const DeviceInputProjectedResidualGraphForwardState &) = delete;
  DeviceInputProjectedResidualGraphForwardState &
  operator=(const DeviceInputProjectedResidualGraphForwardState &) = delete;
  DeviceInputProjectedResidualGraphForwardState(
      DeviceInputProjectedResidualGraphForwardState &&) = delete;
  DeviceInputProjectedResidualGraphForwardState &
  operator=(DeviceInputProjectedResidualGraphForwardState &&) = delete;

  void
  upload_inputs(const StagedInputProjectionInputs &projection,
                std::span<const StagedResidualBlockParameters> block_parameters,
                DeviceContext &context);
  void execute_forward(float compute_epsilon, DeviceContext &context);
  void upload_input(std::span<const float> input, DeviceContext &context) {
    input_.upload(input, context.stream());
  }
  void upload_inputs(const StagedInputProjectionInputs &projection,
                     const DeviceResidentGraphViews &parameters,
                     HipOptimizerDevicePort &port, DeviceContext &context);
  void download_next_residual(std::span<float> result,
                              const StatusDestinations &status,
                              DeviceContext &context) const;
  void download_status_chain(const StatusDestinations &status,
                             DeviceContext &context) const;
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const {
    nonfinite_status_.download(nonfinite_status, context);
  }

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] DeviceMatrixView input() const noexcept;
  [[nodiscard]] DeviceMatrixView weight() const noexcept;
  [[nodiscard]] std::uint32_t rows() const noexcept;
  [[nodiscard]] std::uint32_t input_width() const noexcept;
  [[nodiscard]] std::uint32_t model_width() const noexcept;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  input_shape() const noexcept;
  [[nodiscard]] const ::kamerton::configuration::TensorShape &
  weight_shape() const noexcept;
  [[nodiscard]] DeviceResidualGraphForwardState &graph() noexcept;
  [[nodiscard]] const DeviceResidualGraphForwardState &graph() const noexcept;
  void reset_nonfinite_status(DeviceContext &context) {
    nonfinite_status_.reset(context);
  }
  [[nodiscard]] std::uint32_t *nonfinite_status() noexcept {
    return nonfinite_status_.data();
  }

private:
  friend class DeviceGraphCacheCodec;
  contracts::TensorViewDescriptor input_descriptor_;
  contracts::TensorViewDescriptor weight_descriptor_;
  std::uint32_t rows_;
  std::uint32_t input_width_;
  std::uint32_t model_width_;
  DeviceComputeBuffer input_;
  DeviceComputeBuffer weight_;
  DeviceComputeBuffer projected_residual_;
  std::unique_ptr<DeviceResidualGraphForwardState> graph_;
  DeviceNonFiniteStatusOwner nonfinite_status_;
};

} // namespace kamerton::hip::backend::detail

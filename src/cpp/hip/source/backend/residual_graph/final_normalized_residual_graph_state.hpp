#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "../device_storage/device_compute_buffer.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "../nonfinite_device_status/device_nonfinite_status_owner.hpp"
#include "input_projected_residual_graph_state.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

/** Host staging for the final normalization scale. */
struct StagedFinalNormalizationInput final {
  std::vector<float> scale;
  contracts::TensorViewDescriptor descriptor;
};

/** Retains the complete graph plus its borrowed final RMSNorm cache. */
class DeviceFinalNormalizedResidualGraphForwardState final {
public:
  struct StatusDestinations final {
    std::span<std::uint32_t> projection_status;
    std::span<std::uint32_t> block_status;
    std::span<std::uint32_t> final_status;
  };

  ~DeviceFinalNormalizedResidualGraphForwardState() = default;

  DeviceFinalNormalizedResidualGraphForwardState(
      std::unique_ptr<DeviceInputProjectedResidualGraphForwardState> graph,
      const StagedFinalNormalizationInput &final_normalization);

  DeviceFinalNormalizedResidualGraphForwardState(
      const DeviceFinalNormalizedResidualGraphForwardState &) = delete;
  DeviceFinalNormalizedResidualGraphForwardState &
  operator=(const DeviceFinalNormalizedResidualGraphForwardState &) = delete;
  DeviceFinalNormalizedResidualGraphForwardState(
      DeviceFinalNormalizedResidualGraphForwardState &&) = delete;
  DeviceFinalNormalizedResidualGraphForwardState &
  operator=(DeviceFinalNormalizedResidualGraphForwardState &&) = delete;

  void
  upload_inputs(const StagedInputProjectionInputs &projection,
                std::span<const StagedResidualBlockParameters> block_parameters,
                const StagedFinalNormalizationInput &final_normalization,
                DeviceContext &context);
  void execute_forward(float compute_epsilon, DeviceContext &context);
  void upload_inputs(const StagedInputProjectionInputs &projection,
                     const DeviceResidentGraphViews &parameters,
                     HipOptimizerDevicePort &port, DeviceContext &context);
  void download_forward(std::span<float> normalized,
                        const StatusDestinations &status,
                        DeviceContext &context) const;
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const {
    nonfinite_status_.download(nonfinite_status, context);
  }

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] DeviceInputProjectedResidualGraphForwardState &graph() noexcept;
  [[nodiscard]] const DeviceInputProjectedResidualGraphForwardState &
  graph() const noexcept;
  [[nodiscard]] DeviceMatrixView final_residual_stream() const noexcept;
  [[nodiscard]] DeviceVectorView normalization_scale() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer normalized() const noexcept;
  [[nodiscard]] const float *inverse_root_mean_square() const noexcept;
  [[nodiscard]] std::uint32_t rows() const noexcept;
  [[nodiscard]] std::uint32_t width() const noexcept;
  void reset_nonfinite_status(DeviceContext &context) {
    nonfinite_status_.reset(context);
  }
  [[nodiscard]] std::uint32_t *nonfinite_status() noexcept {
    return nonfinite_status_.data();
  }

private:
  friend class DeviceGraphCacheCodec;
  std::unique_ptr<DeviceInputProjectedResidualGraphForwardState> graph_;
  contracts::TensorViewDescriptor normalization_scale_descriptor_;
  std::uint32_t rows_;
  std::uint32_t width_;
  DeviceComputeBuffer normalization_scale_;
  DeviceComputeBuffer normalized_;
  DeviceBuffer<float> mean_square_;
  DeviceBuffer<float> inverse_root_mean_square_;
  DeviceNonFiniteStatusOwner nonfinite_status_;
};

} // namespace kamerton::hip::backend::detail

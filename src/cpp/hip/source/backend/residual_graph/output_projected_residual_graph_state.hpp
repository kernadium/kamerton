#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "../device_storage/device_compute_buffer.hpp"
#include "../device_storage/device_tensor_views.hpp"
#include "../nonfinite_device_status/device_nonfinite_status_owner.hpp"
#include "final_normalized_residual_graph_state.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

/** Host staging and validated dimensions for the conditional output head. */
struct StagedOutputProjectionInputs final {
  std::vector<float> weight;
  std::optional<std::vector<float>> bias;
  contracts::TensorViewDescriptor weight_descriptor;
  std::optional<contracts::TensorViewDescriptor> bias_descriptor;
  std::uint32_t rows;
  std::uint32_t model_width;
  std::uint32_t output_width;
};

/** Retains the complete graph plus its output projection parameters/stores. */
class DeviceOutputProjectedResidualGraphForwardState final {
public:
  struct StatusDestinations final {
    std::span<std::uint32_t> projection_status;
    std::span<std::uint32_t> block_status;
    std::span<std::uint32_t> final_status;
    std::span<std::uint32_t> output_status;
  };

  ~DeviceOutputProjectedResidualGraphForwardState() = default;

  DeviceOutputProjectedResidualGraphForwardState(
      std::unique_ptr<DeviceFinalNormalizedResidualGraphForwardState> graph,
      const StagedOutputProjectionInputs &output_projection);

  DeviceOutputProjectedResidualGraphForwardState(
      const DeviceOutputProjectedResidualGraphForwardState &) = delete;
  DeviceOutputProjectedResidualGraphForwardState &
  operator=(const DeviceOutputProjectedResidualGraphForwardState &) = delete;
  DeviceOutputProjectedResidualGraphForwardState(
      DeviceOutputProjectedResidualGraphForwardState &&) = delete;
  DeviceOutputProjectedResidualGraphForwardState &
  operator=(DeviceOutputProjectedResidualGraphForwardState &&) = delete;

  void
  upload_inputs(const StagedInputProjectionInputs &projection,
                std::span<const StagedResidualBlockParameters> block_parameters,
                const StagedFinalNormalizationInput &final_normalization,
                const StagedOutputProjectionInputs &output_projection,
                DeviceContext &context);
  void execute_forward(float compute_epsilon, DeviceContext &context);
  void upload_inputs(const StagedInputProjectionInputs &projection,
                     const DeviceResidentGraphViews &parameters,
                     HipOptimizerDevicePort &port, DeviceContext &context);
  void download_forward(std::span<float> output,
                        const StatusDestinations &status,
                        DeviceContext &context) const;
  void download_status_chain(const StatusDestinations &status,
                             DeviceContext &context) const;
  void download_output(std::span<float> values, DeviceContext &context) const {
    output_buffer().download(values, context.stream());
  }
  void download_nonfinite_status(std::span<std::uint32_t> nonfinite_status,
                                 DeviceContext &context) const {
    nonfinite_status_.download(nonfinite_status, context);
  }

  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] DeviceFinalNormalizedResidualGraphForwardState &
  graph() noexcept;
  [[nodiscard]] DeviceMatrixView weight() const noexcept;
  [[nodiscard]] DeviceComputeReadPointer output() const noexcept;
  [[nodiscard]] std::uint32_t rows() const noexcept;
  [[nodiscard]] std::uint32_t model_width() const noexcept;
  [[nodiscard]] std::uint32_t output_width() const noexcept;
  [[nodiscard]] bool uses_bias() const noexcept;
  /** The retained output bias, absent when the graph has none. */
  [[nodiscard]] std::optional<DeviceVectorView> bias() const noexcept;
  void reset_nonfinite_status(DeviceContext &context) {
    nonfinite_status_.reset(context);
  }
  [[nodiscard]] std::uint32_t *nonfinite_status() noexcept {
    return nonfinite_status_.data();
  }

private:
  [[nodiscard]] const DeviceComputeBuffer &output_buffer() const noexcept {
    return biased_result_.has_value() ? *biased_result_ : matrix_result_;
  }

  friend class DeviceGraphCacheCodec;
  std::unique_ptr<DeviceFinalNormalizedResidualGraphForwardState> graph_;
  contracts::TensorViewDescriptor weight_descriptor_;
  std::optional<contracts::TensorViewDescriptor> bias_descriptor_;
  std::uint32_t rows_;
  std::uint32_t model_width_;
  std::uint32_t output_width_;
  DeviceComputeBuffer weight_;
  std::optional<DeviceComputeBuffer> bias_;
  DeviceComputeBuffer matrix_result_;
  std::optional<DeviceComputeBuffer> biased_result_;
  DeviceNonFiniteStatusOwner nonfinite_status_;
};

} // namespace kamerton::hip::backend::detail

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include "../hip_device/hip_device_resources.hpp"
#include "../mean_squared_error/mean_squared_error_state.hpp"
#include "../residual_graph/output_projected_residual_graph_state.hpp"
#include "../softmax_cross_entropy/softmax_cross_entropy_state.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"

namespace kamerton::hip::backend::detail {

struct StagedMeanSquaredErrorGraphTarget final {
  std::vector<float> values;
  contracts::TensorViewDescriptor descriptor;
};

struct StagedSoftmaxCrossEntropyGraphTarget final {
  std::vector<std::uint32_t> values;
  contracts::TensorViewDescriptor descriptor;
};

using StagedGraphLossTarget =
    std::variant<StagedMeanSquaredErrorGraphTarget,
                 StagedSoftmaxCrossEntropyGraphTarget>;

/** Retains the complete output graph and the selected device loss authority. */
class DeviceGraphLossForwardState final {
public:
  ~DeviceGraphLossForwardState() = default;

  DeviceGraphLossForwardState(
      std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph,
      const StagedMeanSquaredErrorGraphTarget &target,
      DeviceContext &owner_context);
  DeviceGraphLossForwardState(
      std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph,
      const StagedSoftmaxCrossEntropyGraphTarget &target,
      DeviceContext &owner_context);

  DeviceGraphLossForwardState(const DeviceGraphLossForwardState &) = delete;
  DeviceGraphLossForwardState &
  operator=(const DeviceGraphLossForwardState &) = delete;
  DeviceGraphLossForwardState(DeviceGraphLossForwardState &&) = delete;
  DeviceGraphLossForwardState &
  operator=(DeviceGraphLossForwardState &&) = delete;

  void upload_target(const StagedGraphLossTarget &target,
                     DeviceContext &context);
  void execute_forward(DeviceContext &context);
  void download_forward(std::span<float> loss,
                        std::span<std::uint32_t> nonfinite_status,
                        DeviceContext &context) const;
  void download_forward_status(std::span<std::uint32_t> nonfinite_status,
                               DeviceContext &context) const;
  void download_loss(std::span<float> loss, DeviceContext &context) const;
  void execute_backward(const float *loss_gradient,
                        DeviceComputeWritePointer output_gradient,
                        DeviceContext &context);
  void download_backward_status(std::span<std::uint32_t> nonfinite_status,
                                DeviceContext &context) const;

  [[nodiscard]] DeviceOutputProjectedResidualGraphForwardState &
  graph() noexcept;
  [[nodiscard]] bool belongs_to(const DeviceContext &context) const noexcept;
  [[nodiscard]] configuration::LossIdentity loss_identity() const noexcept;
  [[nodiscard]] std::optional<DeviceResidentGraphViews> &masters() noexcept {
    return masters_;
  }
  [[nodiscard]] const std::optional<DeviceResidentGraphViews> &
  masters() const noexcept {
    return masters_;
  }

private:
  std::optional<DeviceResidentGraphViews> masters_;
  std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph_;
  configuration::LossIdentity loss_identity_;
  contracts::TensorViewDescriptor target_descriptor_;
  std::variant<DeviceComputeBuffer, DeviceBuffer<std::uint32_t>> target_;
  std::unique_ptr<DeviceMeanSquaredErrorActivationCache> mse_cache_;
  std::unique_ptr<DeviceSoftmaxCrossEntropyActivationCache> softmax_cache_;
  std::unique_ptr<DeviceBuffer<float>> softmax_loss_;
  std::unique_ptr<DeviceBuffer<std::uint32_t>> softmax_status_;
  const DeviceContext *owner_context_;
};

} // namespace kamerton::hip::backend::detail

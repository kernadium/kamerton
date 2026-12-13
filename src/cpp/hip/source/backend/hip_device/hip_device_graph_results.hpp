#pragma once

#include <utility>

#include "hip_device_graph_requests.hpp"
#include "hip_device_result_storage.hpp"

namespace kamerton::hip::backend {

namespace detail {
struct ResidentGraphLossOwner;
inline namespace graph_forward_internal {
struct ResidentGraphPredictionOwner;
}
} // namespace detail

/** Private sequence workspace. Reuse is refused while any borrowed view of
 * its last reverse remains live; ordinary consuming graph calls are unchanged.
 */
class DeviceResidentTrainingWorkspace final {
public:
  DeviceResidentTrainingWorkspace() = default;
  ~DeviceResidentTrainingWorkspace() = default;
  DeviceResidentTrainingWorkspace(DeviceResidentTrainingWorkspace &&) = delete;
  DeviceResidentTrainingWorkspace &
  operator=(DeviceResidentTrainingWorkspace &&) = delete;
  DeviceResidentTrainingWorkspace(const DeviceResidentTrainingWorkspace &) =
      delete;
  DeviceResidentTrainingWorkspace &
  operator=(const DeviceResidentTrainingWorkspace &) = delete;

private:
  friend class HipDeviceExecutor;
  std::shared_ptr<detail::ResidentGraphLossOwner> state_;
  std::shared_ptr<detail::ResidentGraphPredictionOwner> prediction_;
};

/** Fresh host gradients from one consumed device activation cache. */
struct DeviceResidualBlockBackwardResult final {
  dtypes::OwnedTensor<float> residual_stream_gradient;
  dtypes::OwnedTensor<float> normalization_scale_gradient;
  dtypes::OwnedTensor<float> up_projection_weight_gradient;
  dtypes::OwnedTensor<float> gate_projection_weight_gradient;
  dtypes::OwnedTensor<float> down_projection_weight_gradient;
  DeviceRouteEvidence route;
};

/** Fresh host gradients for one block in graph order. */
struct DeviceResidualBlockGradients final {
  dtypes::OwnedTensor<float> normalization_scale_gradient;
  dtypes::OwnedTensor<float> up_projection_weight_gradient;
  dtypes::OwnedTensor<float> gate_projection_weight_gradient;
  dtypes::OwnedTensor<float> down_projection_weight_gradient;
};

namespace detail {

struct InputProjectedGraphViewClasses final {
  contracts::TensorViewClass input_view_class{};
  contracts::TensorViewClass input_projection_weight_view_class{};
};

struct FinalNormalizedGraphViewClasses final {
  contracts::TensorViewClass input_view_class{};
  contracts::TensorViewClass input_projection_weight_view_class{};
  contracts::TensorViewClass final_normalization_scale_view_class{};
};

struct OutputProjectedGraphViewClasses final {
  contracts::TensorViewClass input_view_class{};
  contracts::TensorViewClass input_projection_weight_view_class{};
  contracts::TensorViewClass final_normalization_scale_view_class{};
  contracts::TensorViewClass output_projection_weight_view_class{};
  std::optional<contracts::TensorViewClass> output_projection_bias_view_class;
};

struct DeviceResidualGraphForwardValues final {
  dtypes::OwnedTensor<float> next_residual_stream;
  DeviceRouteEvidence route;
};

struct DeviceInputProjectedResidualGraphForwardValues final {
  dtypes::OwnedTensor<float> next_residual_stream;
  InputProjectedGraphViewClasses views{};
  DeviceRouteEvidence route;
};

struct DeviceFinalNormalizedResidualGraphForwardValues final {
  dtypes::OwnedTensor<float> normalized;
  FinalNormalizedGraphViewClasses views{};
  DeviceRouteEvidence route;
};

struct DeviceOutputProjectedResidualGraphForwardValues final {
  dtypes::OwnedTensor<float> output;
  OutputProjectedGraphViewClasses views{};
  DeviceRouteEvidence route;
};

struct DeviceGraphLossForwardValues final {
  dtypes::OwnedTensor<float> loss;
  configuration::LossIdentity loss_identity{};
  OutputProjectedGraphViewClasses views{};
  contracts::TensorViewClass target_view_class{};
  DeviceRouteEvidence route;
};

extern template class DeviceForwardResultStorage<
    DeviceResidualGraphForwardValues, DeviceResidualGraphForwardState>;
extern template class DeviceForwardResultStorage<
    DeviceInputProjectedResidualGraphForwardValues,
    DeviceInputProjectedResidualGraphForwardState>;
extern template class DeviceForwardResultStorage<
    DeviceFinalNormalizedResidualGraphForwardValues,
    DeviceFinalNormalizedResidualGraphForwardState>;
extern template class DeviceForwardResultStorage<
    DeviceOutputProjectedResidualGraphForwardValues,
    DeviceOutputProjectedResidualGraphForwardState>;
extern template class DeviceForwardResultStorage<DeviceGraphLossForwardValues,
                                                 DeviceGraphLossForwardState>;

template <typename Base> class ResidualStreamResultMixin : public Base {
public:
  using Base::Base;

  [[nodiscard]] const Base::HostTensor &next_residual_stream() const noexcept {
    return this->values().next_residual_stream;
  }
};

template <typename Values, typename State>
class InputProjectedGraphResultBase
    : public DeviceForwardResultBase<Values, State> {
public:
  using DeviceForwardResultBase<Values, State>::DeviceForwardResultBase;

  [[nodiscard]] contracts::TensorViewClass input_view_class() const noexcept {
    return this->values().views.input_view_class;
  }
  [[nodiscard]] contracts::TensorViewClass
  input_projection_weight_view_class() const noexcept {
    return this->values().views.input_projection_weight_view_class;
  }
};

template <typename Base> class FinalNormalizedGraphResultMixin : public Base {
public:
  using Base::Base;

  [[nodiscard]] contracts::TensorViewClass
  final_normalization_scale_view_class() const noexcept {
    return this->values().views.final_normalization_scale_view_class;
  }
};

template <typename Base> class OutputProjectedGraphResultMixin : public Base {
public:
  using Base::Base;

  [[nodiscard]] contracts::TensorViewClass
  output_projection_weight_view_class() const noexcept {
    return this->values().views.output_projection_weight_view_class;
  }
  [[nodiscard]] std::optional<contracts::TensorViewClass>
  output_projection_bias_view_class() const noexcept {
    return this->values().views.output_projection_bias_view_class;
  }
};

using ResidualGraphForwardResultBase =
    ResidualStreamResultMixin<DeviceForwardResultBase<
        DeviceResidualGraphForwardValues, DeviceResidualGraphForwardState>>;
using InputProjectedResidualGraphForwardResultBase =
    ResidualStreamResultMixin<InputProjectedGraphResultBase<
        DeviceInputProjectedResidualGraphForwardValues,
        DeviceInputProjectedResidualGraphForwardState>>;

class FinalNormalizedResidualGraphForwardResultBase
    : public FinalNormalizedGraphResultMixin<InputProjectedGraphResultBase<
          DeviceFinalNormalizedResidualGraphForwardValues,
          DeviceFinalNormalizedResidualGraphForwardState>> {
public:
  using FinalNormalizedGraphResultMixin::FinalNormalizedGraphResultMixin;

  [[nodiscard]] const HostTensor &normalized() const noexcept {
    return values().normalized;
  }
};

class OutputProjectedResidualGraphForwardResultBase
    : public OutputProjectedGraphResultMixin<
          FinalNormalizedGraphResultMixin<InputProjectedGraphResultBase<
              DeviceOutputProjectedResidualGraphForwardValues,
              DeviceOutputProjectedResidualGraphForwardState>>> {
public:
  using OutputProjectedGraphResultMixin::OutputProjectedGraphResultMixin;

  [[nodiscard]] const HostTensor &output() const noexcept {
    return values().output;
  }
};

using GraphLossForwardResultBase = OutputProjectedGraphResultMixin<
    FinalNormalizedGraphResultMixin<InputProjectedGraphResultBase<
        DeviceGraphLossForwardValues, DeviceGraphLossForwardState>>>;

} // namespace detail

/** Fresh host projection plus one-use N-block backward authority. */
class DeviceResidualGraphForwardResult final
    : public detail::ResidualGraphForwardResultBase {
public:
  using detail::ResidualGraphForwardResultBase::ResidualGraphForwardResultBase;
};

/** Fresh host graph output retaining every device-resident forward store. */
class DeviceInputProjectedResidualGraphForwardResult final
    : public detail::InputProjectedResidualGraphForwardResultBase {
public:
  using detail::InputProjectedResidualGraphForwardResultBase::
      InputProjectedResidualGraphForwardResultBase;
};

/** Fresh final-normalized graph output plus one-use retained device cache. */
class DeviceFinalNormalizedResidualGraphForwardResult final
    : public detail::FinalNormalizedResidualGraphForwardResultBase {
public:
  using FinalNormalizedResidualGraphForwardResultBase::
      FinalNormalizedResidualGraphForwardResultBase;
};

/** Fresh graph output plus retained output-head and graph authority. */
class DeviceOutputProjectedResidualGraphForwardResult final
    : public detail::OutputProjectedResidualGraphForwardResultBase {
public:
  using OutputProjectedResidualGraphForwardResultBase::
      OutputProjectedResidualGraphForwardResultBase;
};

/** Fresh scalar loss plus retained device graph, target, and loss cache. */
class DeviceGraphLossForwardResult final
    : public detail::GraphLossForwardResultBase {
public:
  using detail::GraphLossForwardResultBase::GraphLossForwardResultBase;

  [[nodiscard]] const HostTensor &loss() const noexcept {
    return values().loss;
  }
  [[nodiscard]] configuration::LossIdentity loss_identity() const noexcept {
    return values().loss_identity;
  }
  [[nodiscard]] contracts::TensorViewClass target_view_class() const noexcept {
    return values().target_view_class;
  }

private:
  friend class HipDeviceExecutor;
  std::weak_ptr<detail::ResidentGraphLossOwner> training_owner_;
};

/** Fresh host projection plus one-use device-resident backward authority of
 * one residual block: the one-block residual graph forward, kept as its own
 * type so that only residual_block_backward consumes it. */
class DeviceResidualBlockForwardResult final {
public:
  [[nodiscard]] const dtypes::OwnedTensor<float> &
  next_residual_stream() const noexcept {
    return graph_.next_residual_stream();
  }
  [[nodiscard]] const DeviceRouteEvidence &route() const noexcept {
    return graph_.route();
  }

private:
  friend class HipDeviceExecutor;
  explicit DeviceResidualBlockForwardResult(
      DeviceResidualGraphForwardResult graph) noexcept
      : graph_(std::move(graph)) {}

  DeviceResidualGraphForwardResult graph_;
};

/* The four staged backward results below leave route empty;
 * staged_graph_backward names it after the reverse. */

/** Fresh initial-residual and ordered parameter gradients from N blocks. */
struct DeviceResidualGraphBackwardResult final {
  dtypes::OwnedTensor<float> residual_stream_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
  DeviceRouteEvidence route{};
};

/** Fresh input, input-projection, and ordered block gradients. */
struct DeviceInputProjectedResidualGraphBackwardResult final {
  dtypes::OwnedTensor<float> input_gradient;
  dtypes::OwnedTensor<float> input_projection_weight_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
  DeviceRouteEvidence route{};
};

/** Fresh input, projection, block, and final-normalization gradients. */
struct DeviceFinalNormalizedResidualGraphBackwardResult final {
  dtypes::OwnedTensor<float> input_gradient;
  dtypes::OwnedTensor<float> input_projection_weight_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
  dtypes::OwnedTensor<float> final_normalization_scale_gradient;
  DeviceRouteEvidence route{};
};

/** Fresh complete graph gradients from one consumed output-head authority. */
struct DeviceOutputProjectedResidualGraphBackwardResult final {
  dtypes::OwnedTensor<float> input_gradient;
  dtypes::OwnedTensor<float> input_projection_weight_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
  dtypes::OwnedTensor<float> final_normalization_scale_gradient;
  dtypes::OwnedTensor<float> output_projection_weight_gradient;
  std::optional<dtypes::OwnedTensor<float>> output_projection_bias_gradient;
  DeviceRouteEvidence route{};
};

/** Fresh complete graph gradients from one consumed selected-loss authority. */
struct DeviceGraphLossBackwardResult final {
  dtypes::OwnedTensor<float> input_gradient;
  dtypes::OwnedTensor<float> input_projection_weight_gradient;
  std::vector<DeviceResidualBlockGradients> blocks;
  dtypes::OwnedTensor<float> final_normalization_scale_gradient;
  dtypes::OwnedTensor<float> output_projection_weight_gradient;
  std::optional<dtypes::OwnedTensor<float>> output_projection_bias_gradient;
  configuration::LossIdentity loss_identity;
  DeviceRouteEvidence route;
};

/** Borrowed device views of one residual block's parameters or gradients. */
struct DeviceResidentBlockViews final {
  optimizer::device_port::DeviceView normalization_scale;
  optimizer::device_port::DeviceView up_projection_weight;
  optimizer::device_port::DeviceView gate_projection_weight;
  optimizer::device_port::DeviceView down_projection_weight;
};

/** Borrowed binary32 views, in logical row-major order, of every graph
 * parameter or gradient by role. Each view keeps its device storage alive. */
struct DeviceResidentGraphViews final {
  optimizer::device_port::DeviceView input_projection_weight;
  std::vector<DeviceResidentBlockViews> blocks;
  optimizer::device_port::DeviceView final_normalization_scale;
  optimizer::device_port::DeviceView output_projection_weight;
  std::optional<optimizer::device_port::DeviceView> output_projection_bias;
};

/**
 * One consumed selected-loss forward whose reverse stays on the device
 * the forward's parameter buffers, retained for the optimizer to
 * share, the parameter gradients, never downloaded, and the two publication
 * values this route downloads (prediction and input gradient).
 */
struct DeviceResidentGraphStep final {
  dtypes::OwnedTensor<float> prediction;
  dtypes::OwnedTensor<float> input_gradient;
  DeviceResidentGraphViews parameters;
  DeviceResidentGraphViews gradients;
  configuration::LossIdentity loss_identity{};
  DeviceRouteEvidence route;
};

/** The same retained reverse for a private training sequence, without graph
 * output publication. Every view owns its backing forward/reverse lifetime. */
struct DeviceResidentTrainingGradients final {
  DeviceResidentGraphViews parameters;
  DeviceResidentGraphViews gradients;
};

} // namespace kamerton::hip::backend

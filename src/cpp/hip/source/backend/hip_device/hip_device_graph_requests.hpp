#pragma once

#include <string_view>

#include "hip_device_operator_results.hpp"

namespace kamerton::hip::backend {

class DeviceResidualGraphForwardResult;
class DeviceInputProjectedResidualGraphForwardResult;
class DeviceFinalNormalizedResidualGraphForwardResult;
class DeviceOutputProjectedResidualGraphForwardResult;
struct DeviceResidualGraphBackwardResult;
struct DeviceInputProjectedResidualGraphBackwardResult;
struct DeviceFinalNormalizedResidualGraphBackwardResult;
struct DeviceOutputProjectedResidualGraphBackwardResult;

/** The numeric and reduction route one staged residual-graph operation
 * reports in its route evidence. */
struct GraphRouteNames final {
  std::string_view numeric_route;
  std::string_view reduction_route;
};

/**
 * One stage of the staged residual graph, named by its request type (blocks
 * only, input-projected, final-normalized or output-projected): the result
 * its forward retains, the result its backward publishes, and the routes both
 * report, defined beside the forward and backward templates that report them.
 * Each request below specializes it; the primary template is only declared,
 * so no other type names a stage.
 */
template <typename StageRequest> struct StagedResidualGraph;

/** Complete read-only inputs to one ordinary residual SwiGLU block. */
struct DeviceResidualBlockForwardRequest final {
  dtypes::TensorView<float> residual_stream;
  dtypes::TensorView<float> normalization_scale;
  dtypes::TensorView<float> up_projection_weight;
  dtypes::TensorView<float> gate_projection_weight;
  dtypes::TensorView<float> down_projection_weight;
  double rms_epsilon{};
};

/** Complete read-only parameters for one block in a residual graph. */
struct DeviceResidualBlockParameters final {
  dtypes::TensorView<float> normalization_scale;
  dtypes::TensorView<float> up_projection_weight;
  dtypes::TensorView<float> gate_projection_weight;
  dtypes::TensorView<float> down_projection_weight;
};

/** Borrowed host inputs for an ordered nonempty residual-block graph. */
struct DeviceResidualGraphForwardRequest final {
  dtypes::TensorView<float> residual_stream;
  std::span<const DeviceResidualBlockParameters> blocks;
  double rms_epsilon{};
};

template <>
struct StagedResidualGraph<DeviceResidualGraphForwardRequest> final {
  using ForwardResult = DeviceResidualGraphForwardResult;
  using BackwardResult = DeviceResidualGraphBackwardResult;
  [[nodiscard]] static GraphRouteNames forward_route();
  [[nodiscard]] static GraphRouteNames backward_route();
};

/** Borrowed host inputs for an input projection followed by N >= 1 blocks. */
struct DeviceInputProjectedResidualGraphForwardRequest final {
  dtypes::TensorView<float> input;
  dtypes::TensorView<float> input_projection_weight;
  std::span<const DeviceResidualBlockParameters> blocks;
  double rms_epsilon{};
};

template <>
struct StagedResidualGraph<DeviceInputProjectedResidualGraphForwardRequest>
    final {
  using ForwardResult = DeviceInputProjectedResidualGraphForwardResult;
  using BackwardResult = DeviceInputProjectedResidualGraphBackwardResult;
  [[nodiscard]] static GraphRouteNames forward_route();
  [[nodiscard]] static GraphRouteNames backward_route();
};

/** Existing input-projected graph plus its borrowed final RMSNorm scale. */
struct DeviceFinalNormalizedResidualGraphForwardRequest final {
  DeviceInputProjectedResidualGraphForwardRequest graph;
  dtypes::TensorView<float> final_normalization_scale;
};

template <>
struct StagedResidualGraph<DeviceFinalNormalizedResidualGraphForwardRequest>
    final {
  using ForwardResult = DeviceFinalNormalizedResidualGraphForwardResult;
  using BackwardResult = DeviceFinalNormalizedResidualGraphBackwardResult;
  [[nodiscard]] static GraphRouteNames forward_route();
  [[nodiscard]] static GraphRouteNames backward_route();
};

/** Final-normalized graph plus its canonical conditional output head. */
struct DeviceOutputProjectedResidualGraphForwardRequest final {
  DeviceFinalNormalizedResidualGraphForwardRequest graph;
  dtypes::TensorView<float> output_projection_weight;
  std::optional<dtypes::TensorView<float>> output_projection_bias;
};

template <>
struct StagedResidualGraph<DeviceOutputProjectedResidualGraphForwardRequest>
    final {
  using ForwardResult = DeviceOutputProjectedResidualGraphForwardResult;
  using BackwardResult = DeviceOutputProjectedResidualGraphBackwardResult;
  [[nodiscard]] static GraphRouteNames forward_route();
  [[nodiscard]] static GraphRouteNames backward_route();
};

/** Exactly the four request types that name a staged residual graph. */
template <typename StageRequest>
concept StagedResidualGraphRequest =
    requires { typename StagedResidualGraph<StageRequest>::ForwardResult; };

/** Immutable target storage selected by the frozen graph loss identity. */
using DeviceGraphLossTarget =
    std::variant<dtypes::TensorView<float>, dtypes::TensorView<std::uint32_t>>;

/** Complete graph inputs plus the selected loss and its exact target. */
struct DeviceGraphLossForwardRequest final {
  DeviceOutputProjectedResidualGraphForwardRequest graph;
  configuration::LossIdentity loss_identity;
  DeviceGraphLossTarget target;
};

struct DeviceGraphOutputLoss final {
  configuration::LossIdentity identity;
  DeviceGraphLossTarget target;
};

/** Ordinary forward results without any backward authority or activation cache.
 */
struct DeviceGraphOutputResult final {
  dtypes::OwnedTensor<float> output;
  std::optional<dtypes::OwnedTensor<float>> loss;
};

} // namespace kamerton::hip::backend

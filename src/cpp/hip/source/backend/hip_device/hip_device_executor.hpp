#pragma once

#include "hip_device_graph_results.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::backend {

/** The request whose stage each staged forward result belongs to, so that
 * staged_graph_backward finds the stage from the forward it consumes. */
template <typename StageForwardResult> struct StagedRequestOf;
template <> struct StagedRequestOf<DeviceResidualGraphForwardResult> final {
  using Request = DeviceResidualGraphForwardRequest;
};
template <>
struct StagedRequestOf<DeviceInputProjectedResidualGraphForwardResult> final {
  using Request = DeviceInputProjectedResidualGraphForwardRequest;
};
template <>
struct StagedRequestOf<DeviceFinalNormalizedResidualGraphForwardResult> final {
  using Request = DeviceFinalNormalizedResidualGraphForwardRequest;
};
template <>
struct StagedRequestOf<DeviceOutputProjectedResidualGraphForwardResult> final {
  using Request = DeviceOutputProjectedResidualGraphForwardRequest;
};

/** Exactly the four forward-result types of a staged residual graph. */
template <typename StageForwardResult>
concept StagedResidualGraphForwardResult =
    requires { typename StagedRequestOf<StageForwardResult>::Request; };

/** The stage of one staged forward result. */
template <StagedResidualGraphForwardResult StageForwardResult>
using StagedResidualGraphOf =
    StagedResidualGraph<typename StagedRequestOf<StageForwardResult>::Request>;

enum class GraphLossReadback : std::uint8_t {
  download,
  skip,
};

/**
 * Owns one HIP device, non-default stream, and lazy hipBLASLt handle.
 *
 * This is an internal device execution boundary rather than an admitted engine
 * facade. The opaque implementation prevents HIP and hipBLASLt handles from
 * leaking into the host contracts.
 */
class HipDeviceExecutor final {
public:
  HipDeviceExecutor();
  ~HipDeviceExecutor();

  HipDeviceExecutor(const HipDeviceExecutor &) = delete;
  HipDeviceExecutor &operator=(const HipDeviceExecutor &) = delete;
  HipDeviceExecutor(HipDeviceExecutor &&) noexcept;
  HipDeviceExecutor &operator=(HipDeviceExecutor &&) noexcept;

  [[nodiscard]] std::string_view device_name() const noexcept;
  [[nodiscard]] std::string_view architecture() const noexcept;
  [[nodiscard]] std::int32_t compute_unit_count() const noexcept;
  /** The HIP device ordinal this executor's context selected. */
  [[nodiscard]] std::int32_t device_ordinal() const noexcept;
  /** runtime_query: physical device capacity and shared-host classification. */
  [[nodiscard]] std::size_t total_memory_bytes() const noexcept;
  [[nodiscard]] bool is_integrated() const noexcept;
  /** The optimizer device port bound to this executor's device and stream;
   * views it produces or borrows are valid only through this executor. */
  [[nodiscard]] HipOptimizerDevicePort &optimizer_device_port() noexcept;

  /** BF16 operands: hipBLASLt only, fp32 accumulation and one bf16 store.
   * Unsupported shapes fail closed with provider_problem_unsupported; there is
   * no fallback library, handwritten multiply, or claimed matrix-unit
   * qualification. */
  [[nodiscard]] DeviceBf16MatrixProductResult<dtypes::BFloat16>
  matrix_multiplication(
      const dtypes::TensorView<dtypes::BFloat16> &left,
      const dtypes::TensorView<dtypes::BFloat16> &right,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** The same bf16-operand vendor route with one fp32 store per output. */
  [[nodiscard]] DeviceBf16MatrixProductResult<float> matrix_weight_gradient(
      const dtypes::TensorView<dtypes::BFloat16> &left,
      const dtypes::TensorView<dtypes::BFloat16> &right,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** Execution bf16-route conversion: fp32 sources round to nearest even once;
   * bf16 sources keep their code. */
  [[nodiscard]] DeviceBf16DTypeConversionResult dtype_conversion_to_bf16(
      const dtypes::TensorView<float> &source,
      const configuration::ExecutionConfiguration &execution_configuration);
  [[nodiscard]] DeviceBf16DTypeConversionResult dtype_conversion_to_bf16(
      const dtypes::TensorView<dtypes::BFloat16> &source,
      const configuration::ExecutionConfiguration &execution_configuration);

  [[nodiscard]] DeviceResidualBlockForwardResult residual_block_forward(
      const DeviceResidualBlockForwardRequest &request,
      const configuration::ExecutionConfiguration &execution_configuration);

  [[nodiscard]] DeviceResidualBlockBackwardResult residual_block_backward(
      DeviceResidualBlockForwardResult &forward_result,
      const dtypes::TensorView<float> &result_gradient,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** Runs one staged residual-graph forward and retains its device cache for
   * staged_graph_backward; the request type names the stage. */
  template <StagedResidualGraphRequest StageRequest>
  [[nodiscard]] StagedResidualGraph<StageRequest>::ForwardResult
  staged_graph_forward(
      const StageRequest &request,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** Runs the backward of one staged residual-graph forward and consumes its
   * device cache; the forward-result type names the stage. */
  template <StagedResidualGraphForwardResult StageForwardResult>
  [[nodiscard]]
  StagedResidualGraphOf<StageForwardResult>::BackwardResult
  staged_graph_backward(
      StageForwardResult &forward_result,
      const dtypes::TensorView<float> &result_gradient,
      const configuration::ExecutionConfiguration &execution_configuration);

  [[nodiscard]] DeviceGraphLossForwardResult graph_loss_forward(
      const DeviceGraphLossForwardRequest &request,
      const configuration::ExecutionConfiguration &execution_configuration,
      const DeviceResidentGraphViews *resident_parameters = nullptr,
      DeviceResidentTrainingWorkspace *workspace = nullptr,
      const tensorpack::TensorPack *restored_cache = nullptr,
      GraphLossReadback loss_readback = GraphLossReadback::download);

  /** Download the retained scalar FP32 loss of the last completed resident
   * training step once at publication, without re-executing the graph. */
  [[nodiscard]] float
  download_resident_loss(const DeviceResidentTrainingWorkspace &workspace);

  /** Exports actual retained graph stores; it performs no numerical work.
   * Explicit native-cache publication may also include compute parameters;
   * the default activation-only backend cache contract is unchanged. */
  [[nodiscard]] std::vector<tensorpack::TensorRecord> dump_graph_cache(
      DeviceOutputProjectedResidualGraphForwardResult &forward_result,
      bool include_compute_parameters = false);
  [[nodiscard]] std::vector<tensorpack::TensorRecord>
  dump_graph_cache(DeviceGraphLossForwardResult &forward_result,
                   bool include_compute_parameters = false);

  /** Private sequence reverse: no prediction, input or parameter gradient
   * downloads. The forward is consumed exactly as by ordinary train-step. */
  [[nodiscard]] DeviceResidentTrainingGradients graph_loss_backward_training(
      DeviceGraphLossForwardResult &forward_result,
      const configuration::ExecutionConfiguration &execution_configuration,
      DeviceResidentTrainingWorkspace *workspace = nullptr);

  [[nodiscard]] DeviceGraphOutputResult graph_output(
      const DeviceOutputProjectedResidualGraphForwardRequest &request,
      const std::optional<DeviceGraphOutputLoss> &loss,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** Target-free prediction against the same canonical masters and reusable
   * graph as training. Initial masters are admitted once when absent. Compute
   * parameters refresh device-to-device only when their master views change. */
  [[nodiscard]] DeviceGraphOutputResult graph_output_resident(
      const DeviceOutputProjectedResidualGraphForwardRequest &request,
      const configuration::ExecutionConfiguration &execution_configuration,
      std::optional<DeviceResidentGraphViews> &parameters,
      DeviceResidentTrainingWorkspace &workspace);

  [[nodiscard]] DeviceGraphLossBackwardResult graph_loss_backward(
      DeviceGraphLossForwardResult &forward_result,
      const configuration::ExecutionConfiguration &execution_configuration);

  /** The same selected-loss reverse, consuming the same forward authority,
   * with every parameter gradient kept on the device and the forward's
   * parameter buffers retained for the optimizer device port. */
  [[nodiscard]] DeviceResidentGraphStep graph_loss_backward_resident(
      DeviceGraphLossForwardResult &forward_result,
      const configuration::ExecutionConfiguration &execution_configuration);

private:
  [[nodiscard]] detail::DeviceContext &context() noexcept;
  /** Admit one BF16 graph request on this device and select its compute
   * storage. */
  void admit_graph_execution(
      const configuration::ExecutionConfiguration &execution_configuration);
  /** Evidence for one operation completed on this device and route, with the
   * contraction policy the operation states. */
  [[nodiscard]] DeviceRouteEvidence route_evidence(
      const configuration::ExecutionConfiguration &execution_configuration,
      std::string numeric_route, std::string reduction_route,
      std::string_view contraction_policy) const;
  /** One stage's retained forward result from its executed request and
   * route; residual_graph_forward.cpp defines it for every stage. */
  template <typename StageRequest, typename Execution>
  [[nodiscard]] static StagedResidualGraph<StageRequest>::ForwardResult
  publish_staged_forward(const StageRequest &request, Execution execution,
                         const DeviceRouteEvidence &route);
  /** Created on first use, so a process that runs no provider product never
   * initializes a hipBLASLt handle. */
  [[nodiscard]] const detail::HipBlasLtHandle &hipblaslt_handle();
  /** Runs one bf16-operand product through this executor's device context and
   * hipBLASLt handle; defined in bf16_matrix_multiplication.cpp. */
  template <typename Element>
  [[nodiscard]] DeviceBf16MatrixProductResult<Element> execute_bf16_product(
      const dtypes::TensorView<dtypes::BFloat16> &left,
      const dtypes::TensorView<dtypes::BFloat16> &right,
      const configuration::ExecutionConfiguration &execution_configuration);

  class Implementation;
  std::unique_ptr<Implementation> implementation_;
};

} // namespace kamerton::hip::backend

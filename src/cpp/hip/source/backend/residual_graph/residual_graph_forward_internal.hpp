#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../dense/dense_forward_kernel.hpp"
#include "../graph_loss/graph_loss_forward_state.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../mean_squared_error/mean_squared_error_kernel.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../residual_block/residual_block_forward_kernel.hpp"
#include "../rms_norm/rms_norm_forward_kernel.hpp"
#include "../softmax_cross_entropy/softmax_cross_entropy_forward_kernel.hpp"
#include "final_normalized_residual_graph_state.hpp"
#include "input_projected_residual_graph_state.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#include "output_projected_residual_graph_state.hpp"
#include "residual_graph_execution.hpp"

// Prepared-graph types and helpers shared by the residual-graph forward
// sources (residual_graph_forward.cpp, residual_graph_prepare.cpp,
// residual_graph_output_only.cpp, the resident inference owner, and the four
// *_state.cpp sources). The
// inline namespace keeps unqualified lookup inside backend::detail unchanged.

namespace kamerton::hip::backend::detail::inline graph_forward_internal {

struct PreparedResidualGraph final {
  StagedResidualGraphInputs inputs;
  std::vector<ResidualBlockDimensions> dimensions;
  float compute_epsilon;
};

struct PreparedResidualGraphBlocks final {
  std::vector<StagedResidualBlockParameters> parameters;
  std::vector<ResidualBlockDimensions> dimensions;
  float compute_epsilon;
};

struct PreparedInputProjectedResidualGraph final {
  StagedInputProjectionInputs projection;
  PreparedResidualGraphBlocks graph;
};

struct PreparedFinalNormalizedResidualGraph final {
  PreparedInputProjectedResidualGraph graph;
  StagedFinalNormalizationInput final_normalization;
};

struct PreparedOutputProjectedResidualGraph final {
  PreparedFinalNormalizedResidualGraph graph;
  StagedOutputProjectionInputs output_projection;
};

struct PreparedGraphLoss final {
  PreparedOutputProjectedResidualGraph graph;
  StagedGraphLossTarget target;
};

/** Shared graph construction/admission for target-free prediction and loss
 * training; neither helper runs the graph or materializes host checkpoints. */
[[nodiscard]] std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState>
make_output_graph_state(const PreparedOutputProjectedResidualGraph &prepared,
                        DeviceContext &context);
[[nodiscard]] DeviceResidentGraphViews
admit_graph_masters(const PreparedOutputProjectedResidualGraph &graph,
                    HipOptimizerDevicePort &port);
void require_resident_graph_geometry(
    const DeviceOutputProjectedResidualGraphForwardRequest &graph,
    const PreparedOutputProjectedResidualGraph &cached);

/** The graph moves into the loss wrapper on first training, so the same
 * device workspace serves predict and train without simultaneous copies. */
struct ResidentGraphPredictionOwner final {
  PreparedOutputProjectedResidualGraph prepared;
  std::unique_ptr<DeviceOutputProjectedResidualGraphForwardState> graph;
  std::optional<DeviceResidentGraphViews> bound_parameters;
};

struct MatrixDimensions final {
  std::uint32_t rows;
  std::uint32_t columns;
};

struct OutputOnlyContext final {
  DeviceContext *device{};
  std::uint32_t *status{};
  float epsilon{};
  std::uint64_t *launched_projections = nullptr;
};

struct ProjectionDimensions final {
  std::uint32_t rows{};
  std::uint32_t input_width{};
  std::uint32_t output_width{};
  std::optional<ComputeStorage> storage = std::nullopt;
};

/** Forward-only reusable storage, not backward cache authority or gradients. */
struct OutputOnlyBlockBuffers final {
  OutputOnlyBlockBuffers(const ResidualBlockDimensions &dimensions,
                         ComputeStorage storage);
  DeviceComputeBuffer normalized;
  DeviceComputeBuffer up;
  DeviceComputeBuffer gate;
  DeviceComputeBuffer activation;
  DeviceComputeBuffer next;
};

void project_output_only_into(DeviceMatrixView input, DeviceMatrixView weight,
                              ProjectionDimensions dimensions,
                              DeviceComputeBuffer &output,
                              const OutputOnlyContext &work);
void normalize_output_only_into(DeviceMatrixView residual,
                                DeviceVectorView scale,
                                const ResidualBlockDimensions &dimensions,
                                DeviceComputeBuffer &normalized,
                                const OutputOnlyContext &work);
void block_output_only_into(DeviceMatrixView residual,
                            const DeviceResidualBlockParameterViews &parameters,
                            const ResidualBlockDimensions &dimensions,
                            OutputOnlyBlockBuffers &buffers,
                            const OutputOnlyContext &work);
void output_head_only_into(const DeviceComputeBuffer &normalized,
                           DeviceMatrixView weight,
                           const std::optional<DeviceVectorView> &bias,
                           ProjectionDimensions dimensions,
                           DeviceComputeBuffer &projected,
                           DeviceComputeBuffer *biased,
                           const OutputOnlyContext &work);

[[nodiscard]] DeviceMatrixView
contiguous_matrix(const DeviceComputeBuffer &values, std::uint32_t width);
[[nodiscard]] DeviceComputeBuffer
project_output_only(DeviceMatrixView input, DeviceMatrixView weight,
                    ProjectionDimensions dimensions,
                    const OutputOnlyContext &work);
[[nodiscard]] DeviceComputeBuffer
normalize_output_only(DeviceMatrixView residual, DeviceVectorView scale,
                      const ResidualBlockDimensions &dimensions,
                      const OutputOnlyContext &work);
[[nodiscard]] DeviceComputeBuffer
block_output_only(DeviceMatrixView residual,
                  const DeviceResidualBlockParameterViews &parameters,
                  const ResidualBlockDimensions &dimensions,
                  const OutputOnlyContext &work);
[[nodiscard]] DeviceComputeBuffer
output_head_only(const DeviceComputeBuffer &normalized, DeviceMatrixView weight,
                 const std::optional<DeviceVectorView> &bias,
                 ProjectionDimensions dimensions,
                 const OutputOnlyContext &work);
[[nodiscard]] DeviceGraphOutputResult
publish_output_only(const DeviceComputeBuffer &output,
                    std::optional<dtypes::OwnedTensor<float>> loss,
                    MatrixDimensions dimensions, const OutputOnlyContext &work,
                    std::span<std::uint16_t> publication_codes = {});

[[nodiscard]] PreparedResidualGraph
prepare_graph(const DeviceResidualGraphForwardRequest &request);
[[nodiscard]] PreparedInputProjectedResidualGraph prepare_input_projected_graph(
    const DeviceInputProjectedResidualGraphForwardRequest &request);
[[nodiscard]] PreparedFinalNormalizedResidualGraph
prepare_final_normalized_graph(
    const DeviceFinalNormalizedResidualGraphForwardRequest &request);
[[nodiscard]] PreparedOutputProjectedResidualGraph
prepare_output_projected_graph(
    const DeviceOutputProjectedResidualGraphForwardRequest &request);
void require_graph_loss_target_kind_and_rank(
    const DeviceGraphLossForwardRequest &request);
[[nodiscard]] PreparedGraphLoss
prepare_graph_loss(const DeviceGraphLossForwardRequest &request);
[[nodiscard]] DeviceTensorView
contiguous_matrix_tensor_view(DeviceComputeReadPointer values,
                              MatrixDimensions dimensions) noexcept;
DeviceGraphOutputResult execute_graph_output_only(
    const DeviceOutputProjectedResidualGraphForwardRequest &request,
    const std::optional<DeviceGraphOutputLoss> &loss, DeviceContext &context);

/** Release host upload staging before persistent forward scratch is allocated.
 */
void release_output_only_staging(PreparedOutputProjectedResidualGraph &graph);

} // namespace kamerton::hip::backend::detail::inline graph_forward_internal

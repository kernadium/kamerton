#pragma once

#include <utility>

#include "../../backend/dense/dense_internal.hpp"
#include "../final_normalization/final_normalization_forward.hpp"
#include "../input_projection/input_projection_forward.hpp"
#include "../residual_swiglu_block/residual_swiglu_block_forward.hpp"
#include "graph_internal.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace kamerton::kokkos::engine::detail {

inline void
require_graph_input(const configuration::ModelConfiguration &model,
                    const configuration::WorkloadConfiguration &workload,
                    const backend::DeviceTensorView &input) {
  const auto &shape = input.descriptor().shape();
  if (shape.rank() != 2U) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "graph input must be rank two");
  }
  if (shape.dimension(0U) !=
          static_cast<std::uint64_t>(workload.batch_size()) ||
      shape.dimension(1U) != static_cast<std::uint64_t>(model.input_width())) {
    throw EngineError(EngineErrorCode::graph_operation_refused,
                      "graph input shape differs from the model");
  }
}

/** One graph traversal; the caller alone decides whether reverse state lives.
 * All arithmetic remains in the existing Kokkos public compound operations. */
template <backend::DeviceComputeElement Element, typename RetainBlock>
[[nodiscard]] backend::BasicDeviceRmsNormForwardResult<Element>
evaluate_final_rms_normalization(
    const configuration::ModelConfiguration &model,
    const ComputeParameterRegistry<Element> &parameters,
    backend::BasicDeviceTensorView<Element> residual_stream,
    backend::DeviceProductWorkspace &workspace, RetainBlock retain_block) {
  for (std::size_t index = 0U; std::cmp_less(index, model.block_count());
       ++index) {
    const auto prefix = block_prefix(index);
    // GRAPH-001: h_next = Q(h + Q((Q(n*W_up^T) * SiLU(Q(n*W_gate^T))) *
    // W_down^T)), n = RMSNorm(h, scale, epsilon); each public operator owns its
    // store Q.
    auto operations = residual_swiglu_block_forward(
        residual_stream, parameters.get(prefix + "normalization_scale").view(),
        parameters.get(prefix + "up_projection.weight").view(),
        parameters.get(prefix + "gate_projection.weight").view(),
        parameters.get(prefix + "down_projection.weight").view(),
        model.rms_epsilon(), workspace);
    residual_stream =
        retain_block(index, residual_stream, std::move(operations));
  }
  // Final head input: n_last = Q(scale_last * h_last /
  // sqrt(mean(h_last^2)+epsilon)).
  return final_normalization_forward(
      residual_stream,
      parameters.get("final_normalization.normalization_scale").view(),
      model.rms_epsilon());
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] OutputProjection<Element> evaluate_output_projection(
    const configuration::ModelConfiguration &model,
    const ComputeParameterRegistry<Element> &parameters,
    const backend::BasicDeviceRmsNormForwardResult<Element> &normalization,
    backend::DeviceProductWorkspace &workspace) {
  // Output: Q(n_last * W_out^T [+ bias]), through unchanged public operators.
  const auto normalized = canonical_view(normalization.normalized(),
                                         normalization.normalized_shape());
  const auto weight = parameters.get("output_projection.weight").view();
  if (!model.output_bias()) {
    return OutputProjection<Element>(
        bias_free_projection_forward(normalized, weight, workspace));
  }
  return OutputProjection<Element>(
      backend::detail::dense_forward_with_workspace(
          normalized, weight, parameters.get("output_projection.bias").view(),
          workspace));
}

} // namespace kamerton::kokkos::engine::detail

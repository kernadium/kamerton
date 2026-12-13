#pragma once

#include <memory>
#include <vector>

#include "../hip_device/hip_device_executor.hpp"
#include "../residual_block/residual_block_state.hpp"

namespace kamerton::hip::backend::detail {

struct ResidualGraphForwardExecution final {
  dtypes::OwnedTensor<float> next_residual_stream;
  std::unique_ptr<DeviceResidualGraphForwardState> state;
};

[[nodiscard]] ResidualGraphForwardExecution
execute_residual_graph_forward(const DeviceResidualGraphForwardRequest &request,
                               DeviceContext &context);

/** The N-block reverse; the caller names the route of the returned
 * gradients. */
[[nodiscard]] DeviceResidualGraphBackwardResult execute_residual_graph_backward(
    std::unique_ptr<DeviceResidualGraphForwardState> &state,
    const dtypes::TensorView<float> &result_gradient, DeviceContext &context);

} // namespace kamerton::hip::backend::detail

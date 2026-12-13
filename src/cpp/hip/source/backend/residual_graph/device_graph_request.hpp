#pragma once

#include <span>
#include <vector>

#include "../hip_device/hip_device_graph_requests.hpp"
#include "kamerton/hip/engine/engine.hpp"

namespace kamerton::hip::backend::detail {

/** Borrowed registry views; the owner must outlive the resulting request. */
[[nodiscard]] std::vector<backend::DeviceResidualBlockParameters>
device_blocks(const engine::InitializedEngine &owner);

[[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
device_graph(const engine::InitializedEngine &owner,
             const dtypes::TensorView<float> &input,
             std::span<const backend::DeviceResidualBlockParameters> blocks);

/** Preserve the actual BF16 compute bits in the public output storage. */
[[nodiscard]] engine::GraphOutput
publish_device_compute(dtypes::OwnedTensor<float> values,
                       const configuration::ExecutionConfiguration &execution);

} // namespace kamerton::hip::backend::detail

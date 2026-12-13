#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../kernels/numeric_kernel_internal.hpp"
#include "../dense/dense_backward_kernel.hpp"
#include "../graph_loss/graph_loss_forward_state.hpp"
#include "../hip_device/hip_device_validation.hpp"
#include "../matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../optimizer_device/optimizer_device_port.hpp"
#include "../residual_block/residual_block_backward_kernel.hpp"
#include "../residual_block/residual_block_backward_state.hpp"
#include "../softmax_cross_entropy/softmax_cross_entropy_backward_kernel.hpp"
#include "final_normalized_residual_graph_state.hpp"
#include "input_projected_residual_graph_state.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"
#include "output_projected_residual_graph_state.hpp"
#include "residual_graph_execution.hpp"

// Gradient helpers shared by the residual-graph backward sources, declared
// here and defined once in residual_graph_backward_work.cpp. The inline
// namespace keeps unqualified lookup inside backend::detail unchanged.

namespace kamerton::hip::backend::detail::inline graph_backward_internal {

struct HostBlockGradients final {
  std::vector<float> normalization_scale;
  std::vector<float> up_projection_weight;
  std::vector<float> gate_projection_weight;
  std::vector<float> down_projection_weight;
  ::kamerton::configuration::TensorShape scale_shape;
  ::kamerton::configuration::TensorShape up_weight_shape;
  ::kamerton::configuration::TensorShape gate_weight_shape;
  ::kamerton::configuration::TensorShape down_weight_shape;
};

[[nodiscard]] std::size_t
element_count(const ::kamerton::configuration::TensorShape &shape,
              std::string_view role);
void require_gradient_shape(
    const dtypes::TensorView<float> &result_gradient,
    const ::kamerton::configuration::TensorShape &expected_shape);
[[nodiscard]] HostBlockGradients
allocate_host_gradients(const ResidualBlockDimensions &dimensions);
void require_finite_block_gradients(const HostBlockGradients &gradients);
[[nodiscard]] DeviceResidualBlockGradients
publish_gradients(HostBlockGradients gradients);

} // namespace kamerton::hip::backend::detail::inline graph_backward_internal

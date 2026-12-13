#include "../../optimizer/device_program/reset_state.hpp"
#include "optimizer_device_internal.hpp"

#include <utility>

namespace kamerton::kokkos::optimizer::detail {
using backend::DeviceFloatStorage;

inline namespace device_adapter_internal {
void patch_reset_parameter(PendingResetParameter &target,
                           std::span<const float> values,
                           std::uint64_t fixed_index, std::uint8_t axis,
                           std::string_view label,
                           const CohortProgramContext &context,
                           std::vector<DeviceFloatStorage> &material_owners) {
  const auto &execution_space = context.execution_space;
  const ::kamerton::configuration::TensorShape &shape = target.source->shape();
  if (shape.rank() != 2U) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "reset target is not a matrix");
  }
  const std::uint64_t matrix_width = shape.dimension(1U);
  const std::uint64_t expected_extent =
      axis == 0U ? matrix_width : shape.dimension(0U);
  const std::uint64_t fixed_extent =
      axis == 0U ? shape.dimension(0U) : matrix_width;
  if (fixed_index >= fixed_extent || values.size() != expected_extent) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "reset material extent differs from target matrix");
  }
  DeviceFloatStorage material = upload_reset_material(values, label);
  const device_program::ResetParameterSlice parameter_slice{
      .material = material,
      .parameter = target.parameter,
      .fixed_index = fixed_index,
      .matrix_width = matrix_width,
      .axis = axis,
  };
  if (const auto *fp32 = std::get_if<PendingFp32Moments>(&target.moments)) {
    Kokkos::parallel_for("kamerton_reset_fp32_slice",
                         DeviceRange(execution_space, 0U, expected_extent),
                         device_program::ResetFp32Slice{
                             .parameter_slice = parameter_slice,
                             .first_moment = fp32->first,
                             .second_moment = fp32->second,
                         });
  } else {
    Kokkos::parallel_for("kamerton_reset_q8_parameter_slice",
                         DeviceRange(execution_space, 0U, expected_extent),
                         parameter_slice);
    if (target.reset_indices.empty()) {
      target.reset_axis = axis;
    } else if (target.reset_axis != axis) {
      throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                           "one reset matrix received mixed axes");
    }
    target.reset_indices.push_back(fixed_index);
  }
  require_successful_launch("optimizer reset slice update");
  material_owners.push_back(std::move(material));
}
} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail

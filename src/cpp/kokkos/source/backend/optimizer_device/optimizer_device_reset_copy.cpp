#include "../../optimizer/device_program/reset_state.hpp"
#include "optimizer_device_internal.hpp"

#include <utility>

namespace kamerton::kokkos::optimizer::detail {
namespace {
PendingFp32Moments
copy_fp32_moments(const engine::ParameterRegistryEntry &parameter,
                  const OptimizerParameterState &state,
                  std::uint64_t element_count,
                  const CohortProgramContext &context) {
  const std::size_t extent =
      native_extent(element_count, "reset parameter extent");
  const auto &execution_space = context.execution_space;
  const auto &status = context.status;
  auto next_first = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".reset.next_first_moment", extent);
  auto next_second = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".reset.next_second_moment", extent);
  Kokkos::parallel_for(
      "kamerton_reset_copy_fp32_moments",
      DeviceRange(execution_space, 0U, element_count),
      device_program::CopyFp32Moments{
          .old_first = authenticated_float_storage(state.first_moment()),
          .old_second = authenticated_float_storage(state.second_moment()),
          .next_first = next_first,
          .next_second = next_second,
          .status = status,
      });
  require_successful_launch("optimizer reset fp32 moment copy");
  return {.first = std::move(next_first), .second = std::move(next_second)};
}
PendingQ8Moments
copy_q8_moments(const engine::ParameterRegistryEntry &parameter,
                const OptimizerParameterState &state,
                std::uint64_t element_count,
                const CohortProgramContext &context) {
  const std::size_t extent =
      native_extent(element_count, "reset parameter extent");
  const auto &execution_space = context.execution_space;
  const auto &status = context.status;
  const Q8MomentStorage &first =
      std::get<Q8MomentStorage>(state.first_moment_storage());
  const Q8MomentStorage &second =
      std::get<Q8MomentStorage>(state.second_moment_storage());
  const std::uint64_t block_count = first.block_count();
  if (second.block_count() != block_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "reset q8 moment block counts disagree");
  }
  const std::size_t block_extent =
      native_extent(block_count, "reset q8 block extent");
  auto moments = allocate_q8_moments({
      .prefix = parameter.canonical_name() + ".reset",
      .element_extent = extent,
      .block_extent = block_extent,
  });
  Kokkos::parallel_for(
      "kamerton_reset_copy_q8_moments",
      DeviceRange(execution_space, 0U, block_count),
      device_program::CopyQ8Moments{
          .old_first_code = authenticated_byte_storage(first.moment_code()),
          .old_first_scale = authenticated_float_storage(first.moment_scale()),
          .old_second_code = authenticated_byte_storage(second.moment_code()),
          .old_second_scale =
              authenticated_float_storage(second.moment_scale()),
          .next_first_code = moments.first_code,
          .next_first_scale = moments.first_scale,
          .next_second_code = moments.second_code,
          .next_second_scale = moments.second_scale,
          .status = status,
          .element_count = element_count,
      });
  require_successful_launch("optimizer reset q8 moment copy");
  return moments;
}
} // namespace
inline namespace device_adapter_internal {
PendingResetParameter
copy_reset_parameter(const ResetProgramRequest &request, std::size_t index,
                     const CohortProgramContext &context) {
  const auto &execution_space = context.execution_space;
  const auto &status = context.status;
  const engine::ParameterRegistryEntry &parameter = request.parameters[index];
  const OptimizerParameterState &state = request.parameter_states[index];
  if (state.canonical_name() != parameter.canonical_name() ||
      state.shape() != parameter.shape()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "reset parameter and optimizer state disagree");
  }
  const std::uint64_t element_count = parameter.shape().checked_element_count();
  const std::size_t extent =
      native_extent(element_count, "reset parameter extent");
  auto next_parameter = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".reset.next_parameter", extent);
  Kokkos::parallel_for("kamerton_reset_copy_parameter",
                       DeviceRange(execution_space, 0U, element_count),
                       device_program::CopyParameter{
                           .input = parameter.view().storage(),
                           .output = next_parameter,
                           .status = status,
                       });
  require_successful_launch("optimizer reset parameter copy");
  PendingMoments moments =
      state.uses_blockwise_q8()
          ? PendingMoments(
                copy_q8_moments(parameter, state, element_count, context))
          : PendingMoments(
                copy_fp32_moments(parameter, state, element_count, context));
  return {
      .parameter_index = index,
      .source = &parameter,
      .source_state = &state,
      .parameter = std::move(next_parameter),
      .moments = std::move(moments),
      .reset_indices = {},
      .reset_axis = 0U,
  };
}
} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail

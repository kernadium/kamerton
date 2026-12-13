#include "../../optimizer/device_program/reset_state.hpp"
#include "optimizer_device_internal.hpp"

#include <string>
#include <utility>

namespace kamerton::kokkos::optimizer::detail {
namespace {
CohortProgramContext create_reset_context(const ResetProgramRequest &request) {
  if (request.parameters.empty() ||
      request.parameter_states.size() != request.parameters.size() ||
      request.first_beta_product == nullptr ||
      request.second_beta_product == nullptr || request.cohort_count == 0U ||
      request.slices.empty()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "reset device program request is incomplete");
  }
  const auto [old_first_products, old_second_products] =
      validate_cohort_products({
          .first = request.first_beta_product,
          .second = request.second_beta_product,
          .cohort_count = request.cohort_count,
          .mismatch_message = "reset cohort extent differs from its request",
      });

  const backend::DeviceExecutionSpace execution_space;
  const std::size_t cohort_extent =
      native_extent(request.cohort_count, "reset cohort extent");
  auto cohorts = allocate_cohort_context(execution_space, cohort_extent,
                                         reset_cohort_labels);
  Kokkos::parallel_for("kamerton_reset_copy_cohort_products",
                       DeviceRange(execution_space, 0U, request.cohort_count),
                       device_program::CopyCohortProducts{
                           .old_first = old_first_products,
                           .old_second = old_second_products,
                           .next_first = cohorts.first_products,
                           .next_second = cohorts.second_products,
                           .status = cohorts.status,
                       });
  require_successful_launch("optimizer reset cohort copy");
  return cohorts;
}
std::vector<std::uint64_t>
patch_reset_slices(const ResetProgramRequest &request,
                   std::span<PendingResetParameter> pending,
                   const CohortProgramContext &context,
                   std::vector<backend::DeviceFloatStorage> &material_owners) {
  material_owners.reserve(request.slices.size() * 3U);
  const auto patch = [&](std::size_t parameter_index,
                         std::span<const float> values,
                         std::uint64_t fixed_index, std::uint8_t axis,
                         std::string_view label) {
    if (parameter_index >= pending.size()) {
      throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                           "reset target parameter index is outside inventory");
    }
    patch_reset_parameter(pending[parameter_index], values, fixed_index, axis,
                          label, context, material_owners);
  };

  std::vector<std::uint64_t> selected_cohorts;
  selected_cohorts.reserve(request.slices.size());
  for (std::size_t slice_index = 0U; slice_index < request.slices.size();
       ++slice_index) {
    const ResetSliceProgramInput &slice = request.slices[slice_index];
    if (slice.update_cohort_ordinal >= request.cohort_count ||
        (!selected_cohorts.empty() &&
         selected_cohorts.back() >= slice.update_cohort_ordinal)) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "reset cohort selection is not canonical");
    }
    selected_cohorts.push_back(slice.update_cohort_ordinal);
    const std::string suffix = std::to_string(slice_index);
    patch(slice.up_parameter_index, slice.up_projection_row,
          slice.intermediate_index, 0U, "reset.up." + suffix);
    patch(slice.gate_parameter_index, slice.gate_projection_row,
          slice.intermediate_index, 0U, "reset.gate." + suffix);
    patch(slice.down_parameter_index, slice.down_projection_column,
          slice.intermediate_index, 1U, "reset.down." + suffix);
  }
  return selected_cohorts;
}
} // namespace

ResetProgramReceipt execute_reset_program(const ResetProgramRequest &request) {
  require_runtime();
  auto context = create_reset_context(request);
  std::vector<PendingResetParameter> pending;
  pending.reserve(request.parameters.size());
  for (std::size_t index = 0U; index < request.parameters.size(); ++index) {
    pending.push_back(copy_reset_parameter(request, index, context));
  }
  std::vector<backend::DeviceFloatStorage> material_owners;
  const auto selected_cohorts =
      patch_reset_slices(request, pending, context, material_owners);
  std::vector<DeviceIndexStorage> selection_owners;
  selection_owners.reserve(pending.size());
  reencode_reset_q8_parameters(pending, context, selection_owners);
  DeviceIndexStorage const cohorts =
      upload_reset_indices(selected_cohorts, "reset.selected_cohorts");
  Kokkos::parallel_for(
      "kamerton_reset_cohort_products",
      DeviceRange(context.execution_space, 0U,
                  static_cast<std::uint64_t>(selected_cohorts.size())),
      device_program::ResetCohortProducts{
          .first = context.first_products,
          .second = context.second_products,
          .selected_cohorts = cohorts,
      });
  require_successful_launch("optimizer reset cohort update");

  context.execution_space.fence("Kamerton optimizer reset completion");
  require_clean_status(context.status);
  require_completion_control();
  auto candidate_states = publish_reset_parameters(pending);
  const ::kamerton::configuration::TensorShape cohort_shape =
      request.first_beta_product->descriptor().shape();
  return {
      .parameter_states = std::move(candidate_states),
      .first_beta_product =
          owned_view(std::move(context.first_products), cohort_shape),
      .second_beta_product =
          owned_view(std::move(context.second_products), cohort_shape),
  };
}
} // namespace kamerton::kokkos::optimizer::detail

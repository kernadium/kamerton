#include "../../optimizer/device_program/adamw32_step.hpp"
#include "optimizer_device_internal.hpp"

#include <algorithm>
#include <utility>

namespace kamerton::kokkos::optimizer::detail {

Adamw32ProgramReceipt
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One AdamW32 device program execution keeps cohort product advancement parameter launches fence and receipt assembly together; owner=CPP Kokkos
execute_adamw32_program(const Adamw32ProgramRequest &request) {
  require_runtime();
  if ((request.parameters.empty() && request.q8_parameters.empty()) ||
      request.first_beta_product == nullptr ||
      request.second_beta_product == nullptr || request.cohort_count == 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "AdamW32 device program request is incomplete");
  }
  const auto [old_first_products,
              old_second_products] = validate_cohort_products({
      .first = request.first_beta_product,
      .second = request.second_beta_product,
      .cohort_count = request.cohort_count,
      .mismatch_message = "AdamW32 cohort view extent differs from its request",
  });

  const std::size_t cohort_extent =
      native_extent(request.cohort_count, "optimizer cohort extent");
  const backend::DeviceExecutionSpace execution_space;
  const auto frozen = materialize_freeze_control(execution_space, cohort_extent,
                                                 request.frozen_cohorts);
  auto cohorts = allocate_cohort_context(execution_space, cohort_extent,
                                         adamw32_cohort_labels);
  Kokkos::parallel_for("kamerton_adamw32_advance_cohort_products",
                       DeviceRange(execution_space, 0U, request.cohort_count),
                       device_program::AdvanceCohortProducts{
                           .old_first = old_first_products,
                           .old_second = old_second_products,
                           .next_first = cohorts.first_products,
                           .next_second = cohorts.second_products,
                           .frozen = frozen,
                           .status = cohorts.status,
                           .beta_one = request.scalars.beta_one,
                           .beta_two = request.scalars.beta_two,
                       });
  require_successful_launch("AdamW32 cohort update");
  ApplyProgramContext context{
      .cohorts = std::move(cohorts),
      .frozen = frozen,
      .scalars = request.scalars,
  };
  std::vector<Adamw32ParameterProgramReceipt> candidate_states;
  candidate_states.reserve(request.parameters.size() +
                           request.q8_parameters.size());
  for (const auto &input : request.parameters) {
    candidate_states.push_back(apply_fp32_parameter(input, context));
  }
  for (const auto &input : request.q8_parameters) {
    candidate_states.push_back(apply_q8_parameter(input, context));
  }
  complete_adamw32_program(
      backend::detail::ShippingExecutionSpace{
          .space = &context.cohorts.execution_space,
      },
      [&] {
        std::uint32_t host_status = 0U;
        Kokkos::deep_copy(host_status, context.cohorts.status);
        return host_status;
      });
  std::ranges::sort(candidate_states,
                    [](const Adamw32ParameterProgramReceipt &left,
                       const Adamw32ParameterProgramReceipt &right) {
                      return left.parameter_index < right.parameter_index;
                    });
  for (std::size_t index = 0U; index < candidate_states.size(); ++index) {
    if (candidate_states[index].parameter_index != index) {
      throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                           "optimizer program output ordering is incomplete");
    }
  }
  const ::kamerton::configuration::TensorShape cohort_shape =
      request.first_beta_product->descriptor().shape();
  return {
      .parameter_states = std::move(candidate_states),
      .first_beta_product =
          owned_view(std::move(context.cohorts.first_products), cohort_shape),
      .second_beta_product =
          owned_view(std::move(context.cohorts.second_products), cohort_shape),
  };
}
} // namespace kamerton::kokkos::optimizer::detail

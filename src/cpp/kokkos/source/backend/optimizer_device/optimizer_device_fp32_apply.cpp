#include "../../optimizer/device_program/adamw32_step.hpp"
#include "optimizer_device_internal.hpp"

#include <algorithm>
#include <utility>

// Rule: modernize-concat-nested-namespaces
// Reason: clang-format 22 repeatedly expands the joined inline namespace's
// end comment. Keep the same inline namespace/ABI.
// Owner: CPP Kokkos
// NOLINTNEXTLINE(modernize-concat-nested-namespaces)
namespace kamerton::kokkos::optimizer::detail {
inline namespace device_adapter_internal {

Adamw32ParameterProgramReceipt
apply_fp32_parameter(const Adamw32ParameterProgramInput &input,
                     const ApplyProgramContext &context) {
  validate_parameter_program_input(
      input, {
                 .incomplete = "AdamW32 parameter request is incomplete",
                 .mismatch = "AdamW32 parameter inputs disagree",
             });
  const engine::ParameterRegistryEntry &parameter = *input.parameter;
  const engine::GradientRegistryEntry &gradient = *input.gradient;
  if (input.first_moment->descriptor().shape() != parameter.shape() ||
      input.second_moment->descriptor().shape() != parameter.shape()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "AdamW32 parameter inputs disagree");
  }
  const auto &execution_space = context.cohorts.execution_space;
  const auto &next_first_products = context.cohorts.first_products;
  const auto &next_second_products = context.cohorts.second_products;
  const auto &frozen = context.frozen;
  const auto &status = context.cohorts.status;
  const auto &scalars = context.scalars;
  const std::uint64_t element_count = parameter.shape().checked_element_count();
  const std::size_t extent =
      native_extent(element_count, "AdamW32 parameter extent");
  auto next_parameter = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".adamw32.next_parameter", extent);
  auto next_first = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".adamw32.next_first_moment", extent);
  auto next_second = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".adamw32.next_second_moment", extent);
  const backend::DeviceTensorView old_parameter = parameter.view();
  const backend::DeviceTensorView gradient_view = gradient.view();
  const backend::ConstDeviceFloatStorage old_first =
      authenticated_float_storage(*input.first_moment);
  const backend::ConstDeviceFloatStorage old_second =
      authenticated_float_storage(*input.second_moment);
  Kokkos::parallel_for("kamerton_adamw32_update_parameter",
                       DeviceRange(execution_space, 0U, element_count),
                       device_program::UpdateParameter{
                           .old_parameter = old_parameter.storage(),
                           .gradient = gradient_view.storage(),
                           .old_first = old_first,
                           .old_second = old_second,
                           .next_parameter = next_parameter,
                           .next_first = next_first,
                           .next_second = next_second,
                           .next_first_products = next_first_products,
                           .next_second_products = next_second_products,
                           .frozen = frozen,
                           .status = status,
                           .cohort_layout = device_layout(input.cohort_layout),
                           .beta_one = scalars.beta_one,
                           .beta_two = scalars.beta_two,
                           .one_minus_beta_one = scalars.one_minus_beta_one,
                           .one_minus_beta_two = scalars.one_minus_beta_two,
                           .learning_rate = scalars.learning_rate,
                           .epsilon = scalars.epsilon,
                           .decay_multiplier = scalars.decay_multiplier,
                           .apply_weight_decay = input.apply_weight_decay,
                       });
  require_successful_launch("AdamW32 parameter update");
  return {
      .parameter_index = input.parameter_index,
      .parameter_entry = engine::detail::ParameterRegistryBuilder::entry(
          parameter.descriptor(), std::move(next_parameter)),
      .first_moment = owned_view(std::move(next_first), parameter.shape()),
      .second_moment = owned_view(std::move(next_second), parameter.shape()),
  };
}
} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail

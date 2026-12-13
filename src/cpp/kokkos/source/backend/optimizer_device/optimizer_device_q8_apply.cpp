#include "../../optimizer/device_program/hybrid_q8.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"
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
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One hybrid q8 parameter update keeps pointer and inventory validation candidate allocation and UpdateHybridQ8Block launch together; owner=CPP Kokkos
apply_q8_parameter(const HybridQ8ParameterProgramInput &input,
                   const ApplyProgramContext &context) {
  validate_parameter_program_input(
      input, {
                 .incomplete = "hybrid q8 parameter request is incomplete",
                 .mismatch = "hybrid q8 parameter inputs disagree",
             });
  const engine::ParameterRegistryEntry &parameter = *input.parameter;
  const engine::GradientRegistryEntry &gradient = *input.gradient;
  const Q8MomentStorage &first_moment = *input.first_moment;
  const Q8MomentStorage &second_moment = *input.second_moment;
  const std::uint64_t element_count = parameter.shape().checked_element_count();
  const std::uint64_t block_count =
      ::kamerton::optimizer::representation::q8_block_count(element_count);
  if (first_moment.shape() != parameter.shape() ||
      second_moment.shape() != parameter.shape() ||
      first_moment.block_count() != block_count ||
      second_moment.block_count() != block_count) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "hybrid q8 parameter inputs disagree");
  }
  const std::size_t extent =
      native_extent(element_count, "hybrid q8 parameter extent");
  const std::size_t block_extent =
      native_extent(block_count, "hybrid q8 block extent");
  auto next_parameter = allocate_tracked_storage<backend::DeviceFloatStorage>(
      parameter.canonical_name() + ".hybrid_q8.next_parameter", extent);
  auto moments = allocate_q8_moments({
      .prefix = parameter.canonical_name() + ".hybrid_q8",
      .element_extent = extent,
      .block_extent = block_extent,
  });
  const backend::DeviceTensorView old_parameter = parameter.view();
  const backend::DeviceTensorView gradient_view = gradient.view();
  const ConstDeviceByteStorage old_first_code =
      authenticated_byte_storage(first_moment.moment_code());
  const backend::ConstDeviceFloatStorage old_first_scale =
      authenticated_float_storage(first_moment.moment_scale());
  const ConstDeviceByteStorage old_second_code =
      authenticated_byte_storage(second_moment.moment_code());
  const backend::ConstDeviceFloatStorage old_second_scale =
      authenticated_float_storage(second_moment.moment_scale());
  Kokkos::parallel_for(
      "kamerton_hybrid_q8_update_parameter",
      DeviceRange(context.cohorts.execution_space, 0U, block_count),
      device_program::UpdateHybridQ8Block{
          .old_parameter = old_parameter.storage(),
          .gradient = gradient_view.storage(),
          .old_first_code = old_first_code,
          .old_first_scale = old_first_scale,
          .old_second_code = old_second_code,
          .old_second_scale = old_second_scale,
          .next_parameter = next_parameter,
          .next_first_code = moments.first_code,
          .next_first_scale = moments.first_scale,
          .next_second_code = moments.second_code,
          .next_second_scale = moments.second_scale,
          .next_first_products = context.cohorts.first_products,
          .next_second_products = context.cohorts.second_products,
          .frozen = context.frozen,
          .status = context.cohorts.status,
          .cohort_layout = device_layout(input.cohort_layout),
          .element_count = element_count,
          .beta_one = context.scalars.beta_one,
          .beta_two = context.scalars.beta_two,
          .one_minus_beta_one = context.scalars.one_minus_beta_one,
          .one_minus_beta_two = context.scalars.one_minus_beta_two,
          .learning_rate = context.scalars.learning_rate,
          .epsilon = context.scalars.epsilon,
          .decay_multiplier = context.scalars.decay_multiplier,
          .apply_weight_decay = input.apply_weight_decay,
      });
  require_successful_launch("hybrid q8 parameter update");
  return {
      .parameter_index = input.parameter_index,
      .parameter_entry = engine::detail::ParameterRegistryBuilder::entry(
          parameter.descriptor(), std::move(next_parameter)),
      .first_moment =
          publish_q8_moment(std::move(moments.first_code),
                            std::move(moments.first_scale), parameter.shape()),
      .second_moment =
          publish_q8_moment(std::move(moments.second_code),
                            std::move(moments.second_scale), parameter.shape()),
  };
}
} // namespace device_adapter_internal
} // namespace kamerton::kokkos::optimizer::detail

#include "completed_reset_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] std::size_t
find_parameter(const configuration::ParameterShapePlan &plan,
               configuration::GraphParameterRole role,
               std::uint64_t block_number) {
  for (std::uint64_t index = 0U; index < plan.size(); ++index) {
    const auto descriptor = plan.at(index);
    const bool matches =
        descriptor.graph_role() == role &&
        descriptor.block_ordinal().has_value() &&
        static_cast<std::uint64_t>(*descriptor.block_ordinal()) == block_number;
    if (matches) {
      return static_cast<std::size_t>(index);
    }
  }
  fail(CompletedResetValidationRule::selected_parameter_material);
}

[[nodiscard]] std::vector<std::uint32_t>
select_row(const configuration::ParameterShapeDescriptor &descriptor,
           std::span<const std::uint32_t> values, std::uint64_t row) {
  const std::size_t width = dimension(descriptor, 1U);
  if (row > std::numeric_limits<std::size_t>::max() / width) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  const std::size_t start = static_cast<std::size_t>(row) * width;
  if (start > values.size() || width > values.size() - start) {
    fail(CompletedResetValidationRule::event_slice_inventory);
  }
  return {values.begin() + static_cast<std::ptrdiff_t>(start),
          values.begin() + static_cast<std::ptrdiff_t>(start + width)};
}

[[nodiscard]] std::vector<std::uint32_t>
select_column(const configuration::ParameterShapeDescriptor &descriptor,
              std::span<const std::uint32_t> values, std::uint64_t column) {
  const std::size_t rows = dimension(descriptor, 0U);
  const std::size_t columns = dimension(descriptor, 1U);
  if (column >= columns) {
    fail(CompletedResetValidationRule::event_slice_inventory);
  }
  std::vector<std::uint32_t> selected;
  selected.reserve(rows);
  for (std::size_t row = 0U; row < rows; ++row) {
    selected.push_back(
        values[(row * columns) + static_cast<std::size_t>(column)]);
  }
  return selected;
}

[[nodiscard]] std::vector<std::uint32_t>
select_slice(const configuration::ParameterShapeDescriptor &descriptor,
             std::span<const std::uint32_t> values,
             std::uint64_t intermediate_index,
             configuration::GraphParameterRole role) {
  const bool row =
      role == configuration::GraphParameterRole::block_up_projection_weight ||
      role == configuration::GraphParameterRole::block_gate_projection_weight;
  return row ? select_row(descriptor, values, intermediate_index)
             : select_column(descriptor, values, intermediate_index);
}

void require_slice(const CompletedResetContext &context,
                   const configuration::ParameterShapePlan &plan,
                   const CompletedResetEventSliceSnapshot &slice,
                   configuration::GraphParameterRole role,
                   const CompletedResetBinary32Payload &expected) {
  const std::size_t index = find_parameter(plan, role, slice.block_number());
  const auto descriptor = plan.at(index);
  const auto actual = select_slice(
      descriptor, context.after.parameters()[index].parameter().bits(),
      slice.intermediate_index(), role);
  if (!std::ranges::equal(actual, expected.bits())) {
    fail(CompletedResetValidationRule::selected_parameter_material);
  }
}

void require_untouched(const CompletedResetContext &context,
                       const configuration::ParameterShapePlan &plan) {
  for (std::uint64_t ordinal = 0U; ordinal < plan.size(); ++ordinal) {
    const auto descriptor = plan.at(ordinal);
    const auto index = static_cast<std::size_t>(ordinal);
    const auto before = context.before.parameters()[index].parameter().bits();
    const auto after = context.after.parameters()[index].parameter().bits();
    const auto selected =
        selected_elements(descriptor, context.reset_event.selected_slices());
    for (std::size_t element = 0U; element < selected.size(); ++element) {
      if (selected[element] == 0U && before[element] != after[element]) {
        fail(CompletedResetValidationRule::untouched_parameter);
      }
    }
  }
}

} // namespace

void require_parameter_postconditions(
    const CompletedResetContext &context,
    const configuration::ParameterShapePlan &parameter_plan,
    std::span<const CompletedResetMaterialSlice> material) {
  require_untouched(context, parameter_plan);
  for (std::size_t index = 0U;
       index < context.reset_event.selected_slices().size(); ++index) {
    const auto &slice = context.reset_event.selected_slices()[index];
    const auto &replayed = material[index];
    require_slice(context, parameter_plan, slice,
                  configuration::GraphParameterRole::block_up_projection_weight,
                  replayed.up_projection_row());
    require_slice(
        context, parameter_plan, slice,
        configuration::GraphParameterRole::block_gate_projection_weight,
        replayed.gate_projection_row());
    require_slice(
        context, parameter_plan, slice,
        configuration::GraphParameterRole::block_down_projection_weight,
        replayed.down_projection_column());
  }
}

} // namespace kamerton::diagnostics::detail

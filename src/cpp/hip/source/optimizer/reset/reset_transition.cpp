#include "reset_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

struct ResetTarget final {
  const AuthenticatedResetSlice *material;
  std::size_t up_parameter_index;
  std::size_t gate_parameter_index;
  std::size_t down_parameter_index;
  std::size_t update_cohort_ordinal;
};

[[nodiscard]] std::size_t
parameter_index(const engine::ParameterRegistry &parameters,
                std::string_view name,
                configuration::GraphParameterRole expected_role) {
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    const auto &entry = parameters.entries()[index];
    if (entry.canonical_name() == name) {
      if (entry.descriptor().graph_role() != expected_role) {
        throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                             "reset parameter role differs from GRAPH-001");
      }
      return index;
    }
  }
  throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                       "reset parameter is absent from GRAPH-001");
}

[[nodiscard]] std::tuple<std::size_t, std::size_t, std::size_t>
projection_indices(const engine::ParameterRegistry &parameters,
                   std::uint64_t block_number) {
  const std::string prefix =
      block_prefix(static_cast<std::uint32_t>(block_number));
  return {parameter_index(
              parameters, prefix + "up_projection.weight",
              configuration::GraphParameterRole::block_up_projection_weight),
          parameter_index(
              parameters, prefix + "gate_projection.weight",
              configuration::GraphParameterRole::block_gate_projection_weight),
          parameter_index(
              parameters, prefix + "down_projection.weight",
              configuration::GraphParameterRole::block_down_projection_weight)};
}

[[nodiscard]] std::vector<ResetTarget>
resolve_targets(const engine::ParameterRegistry &parameters,
                std::span<const AuthenticatedResetSlice> slices) {
  std::vector<ResetTarget> targets;
  targets.reserve(slices.size());
  for (const auto &slice : slices) {
    const auto [up_parameter_index, gate_parameter_index,
                down_parameter_index] =
        projection_indices(parameters, slice.selection.coordinate.block_number);
    targets.push_back(ResetTarget{
        .material = &slice,
        .up_parameter_index = up_parameter_index,
        .gate_parameter_index = gate_parameter_index,
        .down_parameter_index = down_parameter_index,
        .update_cohort_ordinal =
            native_extent(slice.selection.update_cohort_ordinal),
    });
  }
  return targets;
}

void reset_row(std::vector<float> &parameter, std::size_t row,
               std::size_t width, std::span<const float> material,
               std::vector<std::uint8_t> &changed) {
  const std::size_t start = row * width;
  for (std::size_t offset = 0U; offset < width; ++offset) {
    const std::size_t index = start + offset;
    parameter[index] = material[offset];
    changed[index] = 1U;
  }
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Column reset orders fixed column, row count, then row stride.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void reset_column(std::vector<float> &parameter, std::size_t column,
                  std::size_t row_count, std::size_t column_count,
                  std::span<const float> material,
                  std::vector<std::uint8_t> &changed) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::size_t row = 0U; row < row_count; ++row) {
    const std::size_t index = (row * column_count) + column;
    parameter[index] = material[row];
    changed[index] = 1U;
  }
}

} // namespace

ResetMaterialPlan
build_reset_material_plan(const configuration::ModelConfiguration &model,
                          const engine::ParameterRegistry &parameters,
                          std::span<const AuthenticatedResetSlice> slices) {
  const auto targets = resolve_targets(parameters, slices);
  ResetMaterialPlan transition;
  for (const auto &entry : parameters.entries()) {
    // Replacement-only material: the device chooses between this authenticated
    // slice and the live parameter. Never pre-compose reset parameters here.
    transition.replacement_values.emplace_back(entry.tensor().values().size(),
                                               0.0F);
    transition.changed_elements.emplace_back(entry.tensor().values().size(),
                                             0U);
  }
  transition.selected_cohorts.assign(cohort_count(model), 0U);
  const std::size_t width =
      native_extent(static_cast<std::uint64_t>(model.model_width()));
  const std::size_t intermediate =
      native_extent(static_cast<std::uint64_t>(model.intermediate_width()));
  for (const auto &target : targets) {
    const std::size_t fixed =
        native_extent(target.material->selection.coordinate.intermediate_index);
    reset_row(transition.replacement_values[target.up_parameter_index], fixed,
              width, target.material->up_projection_row,
              transition.changed_elements[target.up_parameter_index]);
    reset_row(transition.replacement_values[target.gate_parameter_index], fixed,
              width, target.material->gate_projection_row,
              transition.changed_elements[target.gate_parameter_index]);
    reset_column(transition.replacement_values[target.down_parameter_index],
                 fixed, width, intermediate,
                 target.material->down_projection_column,
                 transition.changed_elements[target.down_parameter_index]);
    transition.selected_cohorts[target.update_cohort_ordinal] = 1U;
  }
  return transition;
}

CompletedResetTransition apply_reset_transition(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    std::span<const AuthenticatedResetSlice> slices) {
  const auto &model = configuration.model_configuration();
  const auto &optimizer = require_optimizer(configuration);
  validate_compatibility(configuration, state);
  auto logical = validate_state(model, optimizer, parameters, state);
  ResetMaterialPlan transition =
      build_reset_material_plan(model, parameters, slices);
  std::vector<float> first_beta_products(
      state.cohort_ages().first_beta_product().begin(),
      state.cohort_ages().first_beta_product().end());
  std::vector<float> second_beta_products(
      state.cohort_ages().second_beta_product().begin(),
      state.cohort_ages().second_beta_product().end());
  for (std::size_t cohort = 0U; cohort < transition.selected_cohorts.size();
       ++cohort) {
    if (transition.selected_cohorts[cohort] != 0U) {
      first_beta_products[cohort] = 1.0F;
      second_beta_products[cohort] = 1.0F;
    }
  }
  std::vector<OptimizerParameterState> parameter_states;
  parameter_states.reserve(parameters.entries().size());
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    const auto &entry = parameters.entries()[index];
    for (std::size_t element = 0U;
         element < transition.changed_elements[index].size(); ++element) {
      if (transition.changed_elements[index][element] != 0U) {
        logical[index].first_moment[element] = 0.0F;
        logical[index].second_moment[element] = 0.0F;
      } else {
        transition.replacement_values[index][element] =
            entry.tensor().values()[element];
      }
    }
    parameter_states.push_back(OptimizerStateAccess::parameter(
        entry.canonical_name(),
        store_moment(OptimizerMomentKind::first,
                     state.parameter_states()[index].first_moment(),
                     logical[index].first_moment, entry.shape(),
                     transition.changed_elements[index]),
        store_moment(OptimizerMomentKind::second,
                     state.parameter_states()[index].second_moment(),
                     logical[index].second_moment, entry.shape(),
                     transition.changed_elements[index])));
  }
  engine::ParameterRegistry next_parameters = build_parameter_registry(
      parameters, std::move(transition.replacement_values));
  auto ages = OptimizerStateAccess::ages(std::move(first_beta_products),
                                         std::move(second_beta_products),
                                         state.cohort_ages().update_count());
  OptimizerState next_state = OptimizerStateAccess::bound_state(
      configuration, next_parameters, optimizer.optimizer_variant(),
      std::move(parameter_states), std::move(ages));
  static_cast<void>(
      validate_state(model, optimizer, next_parameters, next_state));
  return CompletedResetTransition{
      .parameter_registry = std::move(next_parameters),
      .optimizer_state = std::move(next_state),
  };
}

} // namespace kamerton::hip::optimizer::detail

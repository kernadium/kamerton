#include "diagnostics_internal.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

void authenticate_optimizer_state(
    const FormulaRequest &request, std::size_t parameter_index,
    const DiagnosticOptimizerParameterSnapshot &state) {
  require_parameter_extent(request, parameter_index, state.first_moment());
  require_parameter_extent(request, parameter_index, state.second_moment());
  require_parameter_extent(request, parameter_index,
                           state.first_beta_product());
  require_parameter_extent(request, parameter_index,
                           state.second_beta_product());
}

[[nodiscard]] HypotheticalUpdate
form_hypothesis(const configuration::OptimizerConfiguration &configuration,
                const DiagnosticNumericSeries &gradient,
                const DiagnosticOptimizerParameterSnapshot &state) {
  std::vector<double> updates;
  std::vector<double> next_first_moments;
  updates.reserve(gradient.size());
  next_first_moments.reserve(gradient.size());
  const double beta_one = static_cast<double>(configuration.beta_one());
  const double beta_two = static_cast<double>(configuration.beta_two());
  for (std::size_t index = 0U; index < gradient.size(); ++index) {
    const double gradient_value = gradient.at(index);
    const double next_first = (beta_one * state.first_moment().at(index)) +
                              ((1.0 - beta_one) * gradient_value);
    const double next_second =
        (beta_two * state.second_moment().at(index)) +
        ((1.0 - beta_two) * gradient_value * gradient_value);
    const double first_correction =
        1.0 - (state.first_beta_product().at(index) * beta_one);
    const double second_correction =
        1.0 - (state.second_beta_product().at(index) * beta_two);
    if (first_correction <= 0.0 || second_correction <= 0.0 ||
        next_second < 0.0) {
      throw DiagnosticError(
          DiagnosticErrorCode::invalid_bias_correction,
          "diagnostic optimizer inputs cannot form a next bias correction");
    }
    next_first_moments.push_back(next_first);
    const double numerator = next_first / first_correction;
    const double denominator =
        std::sqrt(next_second / second_correction) +
        static_cast<double>(configuration.optimizer_epsilon());
    updates.push_back(static_cast<double>(configuration.learning_rate()) *
                      numerator / denominator);
  }
  return {
      .updates = DiagnosticNumericSeries(std::move(updates)),
      .next_first_moments =
          DiagnosticNumericSeries(std::move(next_first_moments)),
  };
}

} // namespace

std::optional<HypotheticalUpdate>
hypothetical_update(const FormulaRequest &request,
                    std::size_t parameter_index) {
  if (!request.configuration.optimizer_configuration().has_value() ||
      request.optimizer_snapshot == nullptr) {
    return std::nullopt;
  }
  const DiagnosticNumericSeries *gradient =
      request.engine_snapshot.parameter_gradient(parameter_index);
  const DiagnosticOptimizerParameterSnapshot *state =
      request.optimizer_snapshot->parameter_state(parameter_index);
  if (gradient == nullptr || state == nullptr) {
    return std::nullopt;
  }
  require_parameter_extent(request, parameter_index, *gradient);
  authenticate_optimizer_state(request, parameter_index, *state);
  return form_hypothesis(*request.configuration.optimizer_configuration(),
                         *gradient, *state);
}

const DiagnosticOptimizerParameterSnapshot *
optimizer_state(const FormulaRequest &request, std::size_t parameter_index) {
  if (request.optimizer_snapshot == nullptr) {
    return nullptr;
  }
  const DiagnosticOptimizerParameterSnapshot *state =
      request.optimizer_snapshot->parameter_state(parameter_index);
  if (state != nullptr) {
    authenticate_optimizer_state(request, parameter_index, *state);
  }
  return state;
}

void require_parameter_extent(const FormulaRequest &request,
                              std::size_t parameter_index,
                              const DiagnosticNumericSeries &values) {
  if (parameter_index >= request.parameter_plan.size() ||
      values.size() != request.parameter_plan.at(parameter_index)
                           .shape()
                           .checked_element_count()) {
    throw DiagnosticError(DiagnosticErrorCode::parameter_extent_mismatch,
                          "diagnostic parameter extent disagrees with graph");
  }
}

} // namespace kamerton::diagnostics::detail

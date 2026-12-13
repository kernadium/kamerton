#include "diagnostics_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

// Evaluation-local borrows retain the authenticated parameter/gradient pair.
// Owner: CPP shared.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
struct ParameterBlock final {
  const DiagnosticNumericSeries &parameter;
  const DiagnosticNumericSeries &gradient;
  std::size_t start;
  std::size_t count;
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

[[nodiscard]] std::size_t parameter_index(const FormulaRequest &request) {
  if (request.subject.primary_ordinal() >= request.parameter_plan.size()) {
    throw DiagnosticError(DiagnosticErrorCode::parameter_extent_mismatch,
                          "diagnostic parameter coordinate is invalid");
  }
  return static_cast<std::size_t>(request.subject.primary_ordinal());
}

[[nodiscard]] std::pair<std::size_t, std::size_t>
block_range(const FormulaRequest &request) {
  if (!request.subject.member_ordinal().has_value()) {
    throw DiagnosticError(DiagnosticErrorCode::parameter_extent_mismatch,
                          "diagnostic weight-block coordinate is invalid");
  }
  return weight_block_range(
      request.parameter_plan.at(request.subject.primary_ordinal()),
      *request.subject.member_ordinal());
}

[[nodiscard]] std::optional<ParameterBlock>
parameter_block(const FormulaRequest &request) {
  const std::size_t index = parameter_index(request);
  const DiagnosticNumericSeries *parameter =
      request.engine_snapshot.parameter(index);
  const DiagnosticNumericSeries *gradient =
      request.engine_snapshot.parameter_gradient(index);
  if (parameter == nullptr || gradient == nullptr) {
    return std::nullopt;
  }
  require_parameter_extent(request, index, *parameter);
  require_parameter_extent(request, index, *gradient);
  const auto [start, count] = block_range(request);
  return ParameterBlock{
      .parameter = *parameter,
      .gradient = *gradient,
      .start = start,
      .count = count,
  };
}

[[nodiscard]] DiagnosticUnavailableReasonCode
missing_block_reason(const FormulaRequest &request) {
  return request.engine_snapshot.parameter(parameter_index(request)) == nullptr
             ? DiagnosticUnavailableReasonCode::parameter_source_unavailable
             : DiagnosticUnavailableReasonCode::gradient_source_unavailable;
}

[[nodiscard]] DiagnosticMetric
absolute_mean_metric(const FormulaRequest &request) {
  const auto block = parameter_block(request);
  if (!block.has_value()) {
    return no_evidence(request, missing_block_reason(request));
  }
  return observe_engine(
      request, {
                   absolute_mean(block->parameter, block->start, block->count),
                   absolute_mean(block->gradient, block->start, block->count),
               });
}

[[nodiscard]] DiagnosticMetric
absolute_max_metric(const FormulaRequest &request) {
  const auto block = parameter_block(request);
  if (!block.has_value()) {
    return no_evidence(request, missing_block_reason(request));
  }
  return observe_engine(
      request,
      {
          absolute_maximum(block->parameter, block->start, block->count),
          absolute_maximum(block->gradient, block->start, block->count),
      });
}

[[nodiscard]] DiagnosticMetric
update_ratio_metric(const FormulaRequest &request) {
  const std::size_t index = parameter_index(request);
  const DiagnosticNumericSeries *parameter =
      request.engine_snapshot.parameter(index);
  if (parameter == nullptr) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::parameter_source_unavailable);
  }
  require_parameter_extent(request, index, *parameter);
  const auto hypothesis = hypothetical_update(request, index);
  if (!hypothesis.has_value()) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::update_source_unavailable);
  }
  const auto [start, count] = block_range(request);
  const double weight_mean = absolute_mean(*parameter, start, count);
  const double update_mean = absolute_mean(hypothesis->updates, start, count);
  return observe_combined(
      request,
      {update_mean, update_mean / (weight_mean + weight_ratio_epsilon)});
}

[[nodiscard]] DiagnosticMetric
moment_norms_metric(const FormulaRequest &request) {
  const auto *state = optimizer_state(request, parameter_index(request));
  if (state == nullptr) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::optimizer_moment_source_unavailable);
  }
  const auto [start, count] = block_range(request);
  return observe_optimizer(request,
                           {
                               l2_norm(state->first_moment(), start, count),
                               l2_norm(state->second_moment(), start, count),
                           });
}

[[nodiscard]] std::size_t
nearest_code(float normalized, const DiagnosticNumericSeries &codebook) {
  std::size_t nearest = 0U;
  double distance = std::abs(codebook.at(0U) - static_cast<double>(normalized));
  for (std::size_t code = 1U; code < codebook.size(); ++code) {
    const double candidate =
        std::abs(codebook.at(code) - static_cast<double>(normalized));
    if (candidate < distance) {
      nearest = code;
      distance = candidate;
    }
  }
  return nearest;
}

[[nodiscard]] double
// Range API orders starting offset before element count.
// Owner: CPP shared.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
normalized_round_trip_error(const DiagnosticNumericSeries &next_first,
                            std::size_t start, std::size_t count,
                            const DiagnosticNumericSeries &codebook) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  std::vector<float> logical;
  logical.reserve(count);
  float scale = 0.0F;
  for (std::size_t offset = 0U; offset < count; ++offset) {
    const float value = static_cast<float>(next_first.at(start + offset));
    if (!std::isfinite(value)) {
      throw DiagnosticError(
          DiagnosticErrorCode::invalid_optimizer_parameter_snapshot,
          "diagnostic q8 hypothesis is not finite binary32");
    }
    logical.push_back(value);
    scale = std::max(scale, std::abs(value));
  }
  if (scale == 0.0F) {
    return 0.0;
  }
  double error_sum = 0.0;
  for (const float value : logical) {
    const float normalized = value / scale;
    const std::size_t code = nearest_code(normalized, codebook);
    const float round_trip = scale * static_cast<float>(codebook.at(code));
    error_sum += std::abs(static_cast<double>(round_trip - value));
  }
  return error_sum / static_cast<double>(count) /
         (static_cast<double>(scale) + weight_ratio_epsilon);
}

[[nodiscard]] DiagnosticMetric
quantization_error_metric(const FormulaRequest &request) {
  const std::size_t index = parameter_index(request);
  const auto *state = optimizer_state(request, index);
  if (state == nullptr || request.optimizer_snapshot == nullptr ||
      !state->uses_blockwise_q8()) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::quantization_source_unavailable);
  }
  const DiagnosticNumericSeries *codebook =
      request.optimizer_snapshot->first_moment_codebook();
  if (codebook == nullptr) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::quantization_source_unavailable);
  }
  if (codebook->size() != 256U) {
    throw DiagnosticError(DiagnosticErrorCode::invalid_q8_codebook,
                          "diagnostic q8 codebook must contain 256 values");
  }
  const auto hypothesis = hypothetical_update(request, index);
  if (!hypothesis.has_value()) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::quantization_source_unavailable);
  }
  const auto [start, count] = block_range(request);
  return observe_combined(
      request, {
                   normalized_round_trip_error(hypothesis->next_first_moments,
                                               start, count, *codebook),
               });
}

} // namespace

DiagnosticMetric evaluate_weight_block(const FormulaRequest &request) {
  const std::string_view id = request.field.field_id();
  if (id.ends_with("absolute_mean")) {
    return absolute_mean_metric(request);
  }
  if (id.ends_with("absolute_max")) {
    return absolute_max_metric(request);
  }
  if (id.ends_with("update_to_weight_ratio")) {
    return update_ratio_metric(request);
  }
  if (id.ends_with("moment_norms")) {
    return moment_norms_metric(request);
  }
  if (id.ends_with("quantization_error")) {
    return quantization_error_metric(request);
  }
  throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                        "diagnostic weight-block field identity is invalid");
}

} // namespace kamerton::diagnostics::detail

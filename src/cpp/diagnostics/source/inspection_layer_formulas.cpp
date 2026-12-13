#include "diagnostics_internal.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace kamerton::diagnostics::detail {
namespace {

enum class NeuronCountKind : std::uint8_t { dead, high_error, saturated };

[[nodiscard]] bool
belongs_to_layer(const configuration::ParameterShapeDescriptor &descriptor,
                 std::uint64_t layer, bool include_scale,
                 std::uint64_t block_count) {
  if (layer < block_count) {
    const bool same_block =
        descriptor.block_ordinal().has_value() &&
        static_cast<std::uint64_t>(*descriptor.block_ordinal()) == layer;
    const bool admitted =
        descriptor.kind() == configuration::ParameterKind::matrix_weight ||
        (include_scale &&
         descriptor.graph_role() ==
             configuration::GraphParameterRole::block_normalization_scale);
    return same_block && admitted;
  }
  const auto role = descriptor.graph_role();
  return layer == block_count &&
         (role ==
              configuration::GraphParameterRole::final_normalization_scale ||
          role == configuration::GraphParameterRole::output_projection_weight);
}

void require_layer_shape(const FormulaRequest &request,
                         DiagnosticLayerSignal signal,
                         const DiagnosticNumericMatrix &matrix) {
  const auto &model = request.configuration.model_configuration();
  const std::uint64_t layer = request.subject.primary_ordinal();
  const std::uint64_t block_count =
      static_cast<std::uint64_t>(model.block_count());
  const bool final_gradient =
      signal == DiagnosticLayerSignal::activation_gradient &&
      layer == block_count;
  const std::size_t columns = static_cast<std::size_t>(
      final_gradient ? model.output_width() : model.model_width());
  if (layer > block_count ||
      matrix.row_count() != workload_batch_size(request) ||
      matrix.column_count() != columns) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic layer signal shape is invalid");
  }
}

[[nodiscard]] DiagnosticMetric signal_norm(const FormulaRequest &request,
                                           DiagnosticLayerSignal signal) {
  const auto layer =
      static_cast<std::size_t>(request.subject.primary_ordinal());
  const DiagnosticNumericMatrix *matrix =
      request.engine_snapshot.layer_signal(layer, signal);
  if (matrix == nullptr) {
    const auto reason =
        signal == DiagnosticLayerSignal::activation
            ? DiagnosticUnavailableReasonCode::activation_source_unavailable
            : DiagnosticUnavailableReasonCode::gradient_source_unavailable;
    return no_evidence(request, reason);
  }
  require_layer_shape(request, signal, *matrix);
  return observe_engine(request, {root_mean_square(matrix->values())});
}

template <typename SeriesSquareSum>
[[nodiscard]] std::optional<double>
accumulate_layer_square_sum(const FormulaRequest &request, bool include_scale,
                            std::string_view missing_message,
                            SeriesSquareSum series_square_sum) {
  const std::uint64_t layer = request.subject.primary_ordinal();
  const std::uint64_t blocks = static_cast<std::uint64_t>(
      request.configuration.model_configuration().block_count());
  double square_sum = 0.0;
  bool found = false;
  for (std::uint64_t index = 0U; index < request.parameter_plan.size();
       ++index) {
    const auto descriptor = request.parameter_plan.at(index);
    if (!belongs_to_layer(descriptor, layer, include_scale, blocks)) {
      continue;
    }
    found = true;
    const auto term = series_square_sum(static_cast<std::size_t>(index));
    if (!term.has_value()) {
      return std::nullopt;
    }
    square_sum += *term;
  }
  if (!found) {
    throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                          std::string(missing_message));
  }
  return std::sqrt(square_sum);
}

[[nodiscard]] DiagnosticMetric parameter_norm(const FormulaRequest &request) {
  const auto norm = accumulate_layer_square_sum(
      request, false, "diagnostic layer graph weights are missing",
      [&](std::size_t native_index) -> std::optional<double> {
        const DiagnosticNumericSeries *values =
            request.engine_snapshot.parameter(native_index);
        if (values == nullptr) {
          return std::nullopt;
        }
        require_parameter_extent(request, native_index, *values);
        return sum_of_squares(*values, 0U, values->size());
      });
  if (!norm.has_value()) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::parameter_source_unavailable);
  }
  return observe_engine(request, {*norm});
}

[[nodiscard]] DiagnosticMetric update_norm(const FormulaRequest &request) {
  const auto norm = accumulate_layer_square_sum(
      request, true, "diagnostic layer graph parameters are missing",
      [&](std::size_t native_index) -> std::optional<double> {
        const auto hypothesis = hypothetical_update(request, native_index);
        if (!hypothesis.has_value()) {
          return std::nullopt;
        }
        return sum_of_squares(hypothesis->updates, 0U,
                              hypothesis->updates.size());
      });
  if (!norm.has_value()) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::update_source_unavailable);
  }
  return observe_combined(request, {*norm});
}

[[nodiscard]] const DiagnosticNumericMatrix *
neuron_matrix(const FormulaRequest &request, DiagnosticNeuronSignal signal) {
  const auto block =
      static_cast<std::size_t>(request.subject.primary_ordinal());
  const DiagnosticNumericMatrix *matrix =
      request.engine_snapshot.neuron_signal(block, signal);
  if (matrix == nullptr) {
    return nullptr;
  }
  const auto &model = request.configuration.model_configuration();
  if (matrix->row_count() != workload_batch_size(request) ||
      matrix->column_count() !=
          static_cast<std::size_t>(model.intermediate_width())) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic neuron signal shape is invalid");
  }
  return matrix;
}

template <typename MemberContribution>
[[nodiscard]] DiagnosticMetric
count_matrix_neurons(const FormulaRequest &request,
                     const DiagnosticNumericMatrix &matrix,
                     MemberContribution member_contribution) {
  std::uint64_t count = 0U;
  for (std::size_t member = 0U; member < matrix.column_count(); ++member) {
    count += member_contribution(column(matrix, member));
  }
  return observe_engine(request, {count});
}

template <typename MemberContribution>
[[nodiscard]] DiagnosticMetric
count_signal_neurons(const FormulaRequest &request,
                     DiagnosticNeuronSignal signal,
                     DiagnosticUnavailableReasonCode missing_signal_reason,
                     MemberContribution member_contribution) {
  const auto *matrix = neuron_matrix(request, signal);
  if (matrix == nullptr) {
    return no_evidence(request, missing_signal_reason);
  }
  return count_matrix_neurons(request, *matrix, member_contribution);
}

[[nodiscard]] DiagnosticMetric count_dead(const FormulaRequest &request) {
  return count_signal_neurons(
      request, DiagnosticNeuronSignal::activation,
      DiagnosticUnavailableReasonCode::activation_source_unavailable,
      [](const DiagnosticNumericSeries &values) {
        const double fraction = strict_absolute_fraction(values, zero_absolute);
        return static_cast<std::uint64_t>(fraction > dead_zero_fraction);
      });
}

[[nodiscard]] DiagnosticMetric count_high_error(const FormulaRequest &request) {
  const auto *activation =
      neuron_matrix(request, DiagnosticNeuronSignal::activation);
  if (activation == nullptr) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::activation_source_unavailable);
  }
  const auto *losses = validated_per_sample_losses(request);
  if (losses == nullptr) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::loss_source_unavailable);
  }
  return count_matrix_neurons(
      request, *activation, [losses](const DiagnosticNumericSeries &values) {
        const double correlation = error_correlation(values, *losses);
        return static_cast<std::uint64_t>(correlation > high_error_correlation);
      });
}

[[nodiscard]] DiagnosticMetric count_saturated(const FormulaRequest &request) {
  return count_signal_neurons(
      request, DiagnosticNeuronSignal::gate_preactivation,
      DiagnosticUnavailableReasonCode::gate_source_unavailable,
      [](const DiagnosticNumericSeries &values) {
        const auto [unused, mean_sigmoid] = gate_rates(values);
        static_cast<void>(unused);
        return static_cast<std::uint64_t>(mean_sigmoid > saturated_open_mean) +
               static_cast<std::uint64_t>(mean_sigmoid < saturated_closed_mean);
      });
}

[[nodiscard]] DiagnosticMetric neuron_count(const FormulaRequest &request,
                                            NeuronCountKind kind) {
  const std::uint64_t layer = request.subject.primary_ordinal();
  const std::uint64_t blocks = static_cast<std::uint64_t>(
      request.configuration.model_configuration().block_count());
  if (layer == blocks) {
    return observe_engine(request, {std::uint64_t{0U}});
  }
  if (layer > blocks) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic layer coordinate is invalid");
  }
  if (kind == NeuronCountKind::dead) {
    return count_dead(request);
  }
  if (kind == NeuronCountKind::high_error) {
    return count_high_error(request);
  }
  return count_saturated(request);
}

} // namespace

DiagnosticMetric evaluate_layer(const FormulaRequest &request) {
  constexpr std::array<FieldSuffixDispatch, 7U> table{
      {
          {
              .suffix = "activation_norm",
              .evaluator =
                  &bind_formula_argument<&signal_norm,
                                         DiagnosticLayerSignal::activation>,
          },
          {
              .suffix = "gradient_norm",
              .evaluator = &bind_formula_argument<
                  &signal_norm, DiagnosticLayerSignal::activation_gradient>,
          },
          {.suffix = "weight_norm", .evaluator = &parameter_norm},
          {.suffix = "update_norm", .evaluator = &update_norm},
          {
              .suffix = "dead_neuron_count",
              .evaluator =
                  &bind_formula_argument<&neuron_count, NeuronCountKind::dead>,
          },
          {
              .suffix = "high_error_neuron_count",
              .evaluator = &bind_formula_argument<&neuron_count,
                                                  NeuronCountKind::high_error>,
          },
          {
              .suffix = "saturation_count",
              .evaluator = &bind_formula_argument<&neuron_count,
                                                  NeuronCountKind::saturated>,
          },
      },
  };
  return evaluate_by_field_suffix(
      request, table, "diagnostic per-layer field identity is invalid");
}

} // namespace kamerton::diagnostics::detail

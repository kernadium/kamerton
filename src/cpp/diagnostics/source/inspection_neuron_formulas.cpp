#include "diagnostics_internal.hpp"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] DiagnosticUnavailableReasonCode
missing_reason(DiagnosticNeuronSignal signal) {
  if (signal == DiagnosticNeuronSignal::activation) {
    return DiagnosticUnavailableReasonCode::activation_source_unavailable;
  }
  if (signal == DiagnosticNeuronSignal::gradient) {
    return DiagnosticUnavailableReasonCode::gradient_source_unavailable;
  }
  return DiagnosticUnavailableReasonCode::gate_source_unavailable;
}

[[nodiscard]] std::optional<DiagnosticNumericSeries>
neuron_series(const FormulaRequest &request, DiagnosticNeuronSignal signal) {
  const std::size_t block =
      static_cast<std::size_t>(request.subject.primary_ordinal());
  const DiagnosticNumericMatrix *matrix =
      request.engine_snapshot.neuron_signal(block, signal);
  if (matrix == nullptr) {
    return std::nullopt;
  }
  const auto &model = request.configuration.model_configuration();
  const auto member_ordinal = request.subject.member_ordinal();
  if (matrix->row_count() != workload_batch_size(request) ||
      matrix->column_count() !=
          static_cast<std::size_t>(model.intermediate_width()) ||
      !member_ordinal.has_value()) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic neuron signal shape is invalid");
  }
  return column(*matrix, static_cast<std::size_t>(*member_ordinal));
}

[[nodiscard]] const DiagnosticNumericSeries *
down_projection(const FormulaRequest &request) {
  const auto block = request.subject.primary_ordinal();
  for (std::uint64_t index = 0U; index < request.parameter_plan.size();
       ++index) {
    const auto descriptor = request.parameter_plan.at(index);
    const bool matches =
        descriptor.graph_role() ==
            configuration::GraphParameterRole::block_down_projection_weight &&
        descriptor.block_ordinal().has_value() &&
        static_cast<std::uint64_t>(*descriptor.block_ordinal()) == block;
    if (!matches) {
      continue;
    }
    const auto native_index = static_cast<std::size_t>(index);
    const DiagnosticNumericSeries *values =
        request.engine_snapshot.parameter(native_index);
    if (values != nullptr) {
      require_parameter_extent(request, native_index, *values);
    }
    return values;
  }
  throw DiagnosticError(DiagnosticErrorCode::internal_contract,
                        "diagnostic block down projection is missing");
}

[[nodiscard]] DiagnosticMetric statistics(const FormulaRequest &request,
                                          DiagnosticNeuronSignal signal) {
  const auto values = neuron_series(request, signal);
  if (!values.has_value()) {
    return no_evidence(request, missing_reason(signal));
  }
  return observe_engine(request, signal == DiagnosticNeuronSignal::activation
                                     ? activation_statistics_values(*values)
                                     : gradient_statistics_values(*values));
}

[[nodiscard]] DiagnosticMetric fraction(const FormulaRequest &request,
                                        double threshold) {
  const auto values =
      neuron_series(request, DiagnosticNeuronSignal::activation);
  if (!values.has_value()) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::activation_source_unavailable);
  }
  return observe_engine(request,
                        {strict_absolute_fraction(*values, threshold)});
}

template <typename SecondaryFetcher, typename Evaluator>
[[nodiscard]] DiagnosticMetric observe_activation_with_series(
    const FormulaRequest &request, SecondaryFetcher fetch_secondary,
    DiagnosticUnavailableReasonCode missing_secondary_reason,
    Evaluator evaluate) {
  const auto activation =
      neuron_series(request, DiagnosticNeuronSignal::activation);
  if (!activation.has_value()) {
    return no_evidence(
        request,
        DiagnosticUnavailableReasonCode::activation_source_unavailable);
  }
  const DiagnosticNumericSeries *secondary = fetch_secondary(request);
  if (secondary == nullptr) {
    return no_evidence(request, missing_secondary_reason);
  }
  return observe_engine(request, {evaluate(*activation, *secondary)});
}

[[nodiscard]] DiagnosticMetric contribution(const FormulaRequest &request) {
  return observe_activation_with_series(
      request, &down_projection,
      DiagnosticUnavailableReasonCode::parameter_source_unavailable,
      [&request](const DiagnosticNumericSeries &activation,
                 const DiagnosticNumericSeries &down) {
        const std::size_t width = static_cast<std::size_t>(
            request.configuration.model_configuration().intermediate_width());
        const std::size_t member =
            // Successful neuron_series checked this immutable subject's member.
            // Owner: CPP shared.
            // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
            static_cast<std::size_t>(*request.subject.member_ordinal());
        double square_sum = 0.0;
        for (std::size_t row = 0U; row < down.size() / width; ++row) {
          const double value = down.at((row * width) + member);
          square_sum += value * value;
        }
        return mean_absolute(activation) * std::sqrt(square_sum);
      });
}

[[nodiscard]] DiagnosticMetric correlation(const FormulaRequest &request) {
  return observe_activation_with_series(
      request, &validated_per_sample_losses,
      DiagnosticUnavailableReasonCode::loss_source_unavailable,
      [](const DiagnosticNumericSeries &activation,
         const DiagnosticNumericSeries &losses) {
        return error_correlation(activation, losses);
      });
}

[[nodiscard]] DiagnosticMetric gate_rate(const FormulaRequest &request) {
  const auto gate =
      neuron_series(request, DiagnosticNeuronSignal::gate_preactivation);
  if (!gate.has_value()) {
    return no_evidence(
        request, DiagnosticUnavailableReasonCode::gate_source_unavailable);
  }
  const auto [open_rate, mean_sigmoid] = gate_rates(*gate);
  return observe_engine(request, {open_rate, mean_sigmoid});
}

} // namespace

DiagnosticMetric evaluate_neuron(const FormulaRequest &request) {
  constexpr std::array<FieldSuffixDispatch, 7U> table{
      {
          {
              .suffix = "activation_statistics",
              .evaluator =
                  &bind_formula_argument<&statistics,
                                         DiagnosticNeuronSignal::activation>,
          },
          {
              .suffix = "gradient_statistics",
              .evaluator =
                  &bind_formula_argument<&statistics,
                                         DiagnosticNeuronSignal::gradient>,
          },
          {
              .suffix = "near_zero_fraction",
              .evaluator =
                  [](const FormulaRequest &formula_request) {
                    return fraction(formula_request, near_zero_absolute);
                  },
          },
          {
              .suffix = "zero_fraction",
              .evaluator =
                  [](const FormulaRequest &formula_request) {
                    return fraction(formula_request, zero_absolute);
                  },
          },
          {.suffix = "contribution_score", .evaluator = &contribution},
          {.suffix = "error_correlation_score", .evaluator = &correlation},
          {.suffix = "gate_open_rate", .evaluator = &gate_rate},
      },
  };
  return evaluate_by_field_suffix(
      request, table, "diagnostic per-neuron field identity is invalid");
}

} // namespace kamerton::diagnostics::detail

#include "diagnostics_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace kamerton::diagnostics::detail {
namespace {

struct Distribution final {
  double mean;
  double standard_deviation;
  double square_sum;
  double minimum;
  double maximum;
};

[[nodiscard]] std::size_t require_range(const DiagnosticNumericSeries &values,
                                        std::size_t start, std::size_t count) {
  if (count == 0U || start > values.size() || count > values.size() - start) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic reduction range is outside snapshot");
  }
  return start + count;
}

[[nodiscard]] Distribution distribution(const DiagnosticNumericSeries &values) {
  double sum = 0.0;
  double square_sum = 0.0;
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (std::size_t index = 0U; index < values.size(); ++index) {
    const double value = values.at(index);
    sum += value;
    square_sum += value * value;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  const double count = static_cast<double>(values.size());
  const double mean = sum / count;
  const double variance = std::max((square_sum / count) - (mean * mean), 0.0);
  return {
      .mean = mean,
      .standard_deviation = std::sqrt(variance),
      .square_sum = square_sum,
      .minimum = minimum,
      .maximum = maximum,
  };
}

[[nodiscard]] double mean(const DiagnosticNumericSeries &values) {
  double sum = 0.0;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    sum += values.at(index);
  }
  return sum / static_cast<double>(values.size());
}

[[nodiscard]] double sigmoid(double value) {
  if (value >= 0.0) {
    return 1.0 / (1.0 + std::exp(-value));
  }
  const double exponential = std::exp(value);
  return exponential / (1.0 + exponential);
}

} // namespace

DiagnosticNumericSeries column(const DiagnosticNumericMatrix &matrix,
                               std::size_t column_index) {
  if (column_index >= matrix.column_count()) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic neuron signal column is invalid");
  }
  std::vector<double> values;
  values.reserve(matrix.row_count());
  for (std::size_t row = 0U; row < matrix.row_count(); ++row) {
    values.push_back(matrix.at(row, column_index));
  }
  return DiagnosticNumericSeries(std::move(values));
}

std::vector<DiagnosticRawValue>
activation_statistics_values(const DiagnosticNumericSeries &values) {
  const Distribution observed = distribution(values);
  return {
      observed.mean,
      observed.standard_deviation,
      observed.minimum,
      observed.maximum,
  };
}

std::vector<DiagnosticRawValue>
gradient_statistics_values(const DiagnosticNumericSeries &values) {
  const Distribution observed = distribution(values);
  return {
      observed.mean,
      observed.standard_deviation,
      std::sqrt(observed.square_sum),
  };
}

double root_mean_square(const DiagnosticNumericSeries &values) {
  return std::sqrt(sum_of_squares(values, 0U, values.size()) /
                   static_cast<double>(values.size()));
}

double l2_norm(const DiagnosticNumericSeries &values, std::size_t start,
               std::size_t count) {
  return std::sqrt(sum_of_squares(values, start, count));
}

double absolute_mean(const DiagnosticNumericSeries &values, std::size_t start,
                     std::size_t count) {
  const std::size_t end = require_range(values, start, count);
  double sum = 0.0;
  for (std::size_t index = start; index < end; ++index) {
    sum += std::abs(values.at(index));
  }
  return sum / static_cast<double>(count);
}

double absolute_maximum(const DiagnosticNumericSeries &values,
                        std::size_t start, std::size_t count) {
  const std::size_t end = require_range(values, start, count);
  double maximum = 0.0;
  for (std::size_t index = start; index < end; ++index) {
    maximum = std::max(maximum, std::abs(values.at(index)));
  }
  return maximum;
}

double error_correlation(const DiagnosticNumericSeries &activation,
                         const DiagnosticNumericSeries &per_sample_loss) {
  if (activation.size() != per_sample_loss.size()) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic paired-series shape is invalid");
  }
  const double activation_mean = mean(activation);
  const double loss_mean = mean(per_sample_loss);
  double activation_square_sum = 0.0;
  double loss_centered_square_sum = 0.0;
  double covariance = 0.0;
  for (std::size_t index = 0U; index < activation.size(); ++index) {
    const double activation_value = activation.at(index);
    const double centered_loss = per_sample_loss.at(index) - loss_mean;
    activation_square_sum += activation_value * activation_value;
    loss_centered_square_sum += centered_loss * centered_loss;
    covariance += (activation_value - activation_mean) * centered_loss;
  }
  const double count = static_cast<double>(activation.size());
  const double activation_deviation = std::sqrt(std::max(
      (activation_square_sum / count) - (activation_mean * activation_mean),
      0.0));
  const double loss_deviation = std::sqrt(loss_centered_square_sum / count);
  covariance /= count;
  const double denominator = activation_deviation * loss_deviation;
  return denominator == 0.0 ? 0.0 : std::abs(covariance / denominator);
}

std::pair<double, double> gate_rates(const DiagnosticNumericSeries &values) {
  std::uint64_t open_count = 0U;
  double sigmoid_sum = 0.0;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    const double value = values.at(index);
    open_count += static_cast<std::uint64_t>(value > 0.0);
    sigmoid_sum += sigmoid(value);
  }
  const double count = static_cast<double>(values.size());
  return {static_cast<double>(open_count) / count, sigmoid_sum / count};
}

double mean_absolute(const DiagnosticNumericSeries &values) {
  return absolute_mean(values, 0U, values.size());
}

double strict_absolute_fraction(const DiagnosticNumericSeries &values,
                                double threshold) {
  std::uint64_t selected = 0U;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    selected +=
        static_cast<std::uint64_t>(std::abs(values.at(index)) < threshold);
  }
  return static_cast<double>(selected) / static_cast<double>(values.size());
}

double sum_of_squares(const DiagnosticNumericSeries &values, std::size_t start,
                      std::size_t count) {
  const std::size_t end = require_range(values, start, count);
  double sum = 0.0;
  for (std::size_t index = start; index < end; ++index) {
    const double value = values.at(index);
    sum += value * value;
  }
  return sum;
}

} // namespace kamerton::diagnostics::detail

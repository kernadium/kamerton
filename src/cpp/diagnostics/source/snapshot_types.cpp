#include "kamerton/diagnostics/snapshot.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace kamerton::diagnostics {
namespace {

[[nodiscard]] DiagnosticNumericSeries
validated_matrix_values(std::size_t row_count, std::size_t column_count,
                        std::vector<double> values) {
  const bool overflow =
      row_count != 0U &&
      column_count > std::numeric_limits<std::size_t>::max() / row_count;
  if (row_count == 0U || column_count == 0U || overflow ||
      values.size() != row_count * column_count) {
    throw DiagnosticError(
        DiagnosticErrorCode::invalid_numeric_matrix,
        "diagnostic matrix must match positive row-major extents");
  }
  return DiagnosticNumericSeries(std::move(values));
}

} // namespace

DiagnosticNumericSeries::DiagnosticNumericSeries(std::vector<double> values)
    : values_(std::move(values)) {
  const bool valid =
      !values_.empty() && std::ranges::all_of(values_, [](double value) {
        return std::isfinite(value);
      });
  if (!valid) {
    throw DiagnosticError(
        DiagnosticErrorCode::invalid_numeric_series,
        "diagnostic snapshot series must be nonempty and finite");
  }
}

double DiagnosticNumericSeries::at(std::size_t index) const {
  if (index >= values_.size()) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic series coordinate is outside snapshot");
  }
  return values_[index];
}

DiagnosticNumericMatrix::DiagnosticNumericMatrix(std::size_t row_count,
                                                 std::size_t column_count,
                                                 std::vector<double> values)
    : row_count_(row_count), column_count_(column_count),
      values_(validated_matrix_values(row_count, column_count,
                                      std::move(values))) {}

double DiagnosticNumericMatrix::at(std::size_t row, std::size_t column) const {
  if (row >= row_count_ || column >= column_count_) {
    throw DiagnosticError(DiagnosticErrorCode::snapshot_shape_mismatch,
                          "diagnostic matrix coordinate is outside snapshot");
  }
  return values_.at((row * column_count_) + column);
}

DiagnosticOptimizerParameterSnapshot::DiagnosticOptimizerParameterSnapshot(
    DiagnosticNumericSeries first_moment, DiagnosticNumericSeries second_moment,
    DiagnosticNumericSeries first_beta_product,
    DiagnosticNumericSeries second_beta_product, bool uses_blockwise_q8)
    : first_moment_(std::move(first_moment)),
      second_moment_(std::move(second_moment)),
      first_beta_product_(std::move(first_beta_product)),
      second_beta_product_(std::move(second_beta_product)),
      uses_blockwise_q8_(uses_blockwise_q8) {
  const std::size_t extent = first_moment_.size();
  const bool equal_extents = second_moment_.size() == extent &&
                             first_beta_product_.size() == extent &&
                             second_beta_product_.size() == extent;
  if (!equal_extents) {
    throw DiagnosticError(
        DiagnosticErrorCode::invalid_optimizer_parameter_snapshot,
        "diagnostic optimizer evidence has invalid extents or values");
  }
  bool valid_domain = true;
  for (std::size_t index = 0U; valid_domain && index < extent; ++index) {
    valid_domain = second_moment_.at(index) >= 0.0 &&
                   first_beta_product_.at(index) >= 0.0 &&
                   first_beta_product_.at(index) <= 1.0 &&
                   second_beta_product_.at(index) >= 0.0 &&
                   second_beta_product_.at(index) <= 1.0;
  }
  if (!valid_domain) {
    throw DiagnosticError(
        DiagnosticErrorCode::invalid_optimizer_parameter_snapshot,
        "diagnostic optimizer evidence has invalid extents or values");
  }
}

} // namespace kamerton::diagnostics

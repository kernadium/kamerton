#pragma once

#include <optional>
#include <variant>

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol {

struct ElementwiseViolation final {
  std::uint64_t flat_index;
  std::vector<std::uint64_t> element_index;
  double expected;
  double actual;
  double absolute_error;
  double limit;
};

/** Selected-policy producer values only. This representation performs no
 * comparison, calibration, norm reduction or allowance generation. */
struct NumericComparisonDiagnostic final {
  std::string comparison_id;
  bool passed;
  double reference_norm;
  double error_norm;
  double absolute_limit;
  std::optional<double> relative_limit;
  double effective_limit;
  double maximum_absolute_error;
  std::optional<double> maximum_finite_relative_error;
  std::optional<std::uint64_t> first_violating_flat_index;
  std::optional<std::uint64_t> bf16_mismatch_count;
  std::optional<std::uint64_t> bf16_permitted_mismatch_count;
  std::optional<std::uint64_t> maximum_nonexempt_bf16_code_distance;
  std::vector<std::string> failure_reason_ids;
  std::optional<double> max_abs_limit;
  std::optional<ElementwiseViolation> elementwise_violation;
};

struct ToleranceComparisonVerdict final {
  std::vector<NumericComparisonDiagnostic> comparisons;
  std::vector<std::string> exact_failure_reason_ids;
};

/** Reason and ordered detail IDs must come from the selected-policy producer.
 * The writer never fabricates a reason when qualification is unavailable. */
struct ComparisonNoEvidence final {
  std::string reason_id;
  std::vector<std::string> detail_ids;
};

using ToleranceComparisonResult =
    std::variant<ToleranceComparisonVerdict, ComparisonNoEvidence>;

[[nodiscard]] bool
tolerance_result_passed(const ToleranceComparisonResult &result);
[[nodiscard]] detail::JsonValue
tolerance_result_json(const ToleranceComparisonResult &result);

} // namespace kamerton::contracts::protocol

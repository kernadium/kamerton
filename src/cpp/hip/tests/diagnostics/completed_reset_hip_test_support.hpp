#pragma once

#include "doctest/doctest.h"

#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/diagnostics/error.hpp"

namespace kamerton::diagnostics::completed_reset_hip_test_support {

inline constexpr std::string_view completed_reset_rule_prefix =
    "diagnostics.completed_reset.";

[[nodiscard]] inline std::string
completed_reset_rule_id(const DiagnosticError &error) {
  if (error.code() != DiagnosticErrorCode::completed_reset_validation) {
    return "another error code";
  }
  const auto rule = error.completed_reset_rule();
  return rule.has_value() ? std::string(identifier(*rule))
                          : "no completed-reset rule";
}

template <typename CaseTarget> struct CompletedResetMutationCase final {
  std::string_view case_id;
  std::function<void(CaseTarget &)> edit;
  std::string_view rule;

  template <typename FieldsType, typename FieldType, typename Value>
  [[nodiscard]] static std::function<void(CaseTarget &)>
  set_header_field(FieldType FieldsType::*field, Value &&value) {
    return [field, updated = FieldType(std::forward<Value>(value))](
               CaseTarget &target) { target.fields.*field = updated; };
  }
};

template <typename CaseTarget, typename FieldType, typename Value>
[[nodiscard]] inline std::function<void(CaseTarget &)>
set_field(FieldType CaseTarget::*member, Value &&value) {
  return [member, updated = FieldType(std::forward<Value>(value))](
             CaseTarget &target) { target.*member = updated; };
}

template <typename CaseTarget, typename MakeBaseline, typename EvaluateOutcome>
inline void run_completed_reset_mutation_cases(
    std::span<const CompletedResetMutationCase<CaseTarget>> cases,
    const MakeBaseline &make_baseline, const EvaluateOutcome &evaluate_outcome,
    std::string_view rule_prefix = {}) {
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    auto state = make_baseline();
    row.edit(state);
    const std::string observed = evaluate_outcome(state);
    const std::string expected =
        row.rule == "admitted"
            ? std::string("admitted")
            : std::string(rule_prefix) + std::string(row.rule);
    REQUIRE_EQ(observed, expected);
  }
}

} // namespace kamerton::diagnostics::completed_reset_hip_test_support

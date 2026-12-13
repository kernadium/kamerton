#include "kamerton/contracts/protocol/tolerance_result.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <set>
#include <utility>

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;

[[noreturn]] void invalid() {
  throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                      "typed tolerance result is not the closed projection");
}

using configuration::json_fields::append;

wire::JsonValue strings(std::span<const std::string> values) {
  wire::JsonValue::Array result;
  for (const auto &value : values) {
    if (value.empty()) {
      invalid();
    }
    result.push_back({.storage = value});
  }
  return {.storage = std::move(result)};
}

wire::JsonValue number(double value) {
  if (!std::isfinite(value) || value < 0.0) {
    invalid();
  }
  return {.storage = wire::JsonNumber{.lexeme = {}, .value = value}};
}

wire::JsonValue signed_number(double value) {
  if (!std::isfinite(value)) {
    invalid();
  }
  return {.storage = wire::JsonNumber{.lexeme = {}, .value = value}};
}

wire::JsonValue optional_number(const std::optional<double> &value) {
  return value.has_value() ? number(*value)
                           : wire::JsonValue{.storage = nullptr};
}

wire::JsonValue uint64_json(std::uint64_t value) {
  // Reuse the family parser's canonical integer/precision constraints; do
  // not silently round a large exact count through a binary64 conversion.
  const auto text = std::to_string(value);
  return wire::parse_protocol_json(std::as_bytes(std::span(text)));
}

wire::JsonValue integer(const std::optional<std::uint64_t> &value) {
  return value.has_value() ? uint64_json(*value)
                           : wire::JsonValue{.storage = nullptr};
}

wire::JsonValue
optional_violation(const std::optional<ElementwiseViolation> &violation) {
  if (!violation.has_value()) {
    return {.storage = nullptr};
  }
  wire::JsonValue::Array coordinates;
  coordinates.reserve(violation->element_index.size());
  for (const std::uint64_t axis : violation->element_index) {
    coordinates.push_back(uint64_json(axis));
  }
  wire::JsonObject object;
  append(object, "flat_index", uint64_json(violation->flat_index));
  append(object, "element_index", {.storage = std::move(coordinates)});
  append(object, "expected", signed_number(violation->expected));
  append(object, "actual", signed_number(violation->actual));
  append(object, "absolute_error", number(violation->absolute_error));
  append(object, "limit", number(violation->limit));
  return {.storage = std::move(object)};
}

template <typename Value, typename Encode>
void append_fields(wire::JsonObject &object,
                   std::initializer_list<std::pair<const char *, Value>> fields,
                   Encode encode) {
  for (const auto &[name, value] : fields) {
    append(object, name, encode(value));
  }
}

wire::JsonValue diagnostic_json(const NumericComparisonDiagnostic &diagnostic) {
  if (diagnostic.comparison_id.empty() ||
      (diagnostic.passed && !diagnostic.failure_reason_ids.empty())) {
    invalid();
  }
  wire::JsonObject object;
  append(object, "comparison_id", {.storage = diagnostic.comparison_id});
  append(object, "passed", {.storage = diagnostic.passed});
  append_fields<double>(
      object,
      {
          {"reference_norm", diagnostic.reference_norm},
          {"error_norm", diagnostic.error_norm},
          {"absolute_limit", diagnostic.absolute_limit},
          {"effective_limit", diagnostic.effective_limit},
          {"maximum_absolute_error", diagnostic.maximum_absolute_error},
      },
      number);
  append_fields<std::optional<double>>(
      object,
      {
          {"relative_limit", diagnostic.relative_limit},
          std::pair("maximum_finite_relative_error",
                    diagnostic.maximum_finite_relative_error),
          {"max_abs_limit", diagnostic.max_abs_limit},
      },
      optional_number);
  append_fields<std::optional<std::uint64_t>>(
      object,
      {
          std::pair("first_violating_flat_index",
                    diagnostic.first_violating_flat_index),
          {"bf16_mismatch_count", diagnostic.bf16_mismatch_count},
          std::pair("bf16_permitted_mismatch_count",
                    diagnostic.bf16_permitted_mismatch_count),
          std::pair("maximum_nonexempt_bf16_code_distance",
                    diagnostic.maximum_nonexempt_bf16_code_distance),
      },
      integer);
  append(object, "failure_reason_ids", strings(diagnostic.failure_reason_ids));
  append(object, "elementwise_violation",
         optional_violation(diagnostic.elementwise_violation));
  return {.storage = std::move(object)};
}

wire::JsonValue verdict_json(const ToleranceComparisonVerdict &verdict) {
  if (verdict.comparisons.empty()) {
    invalid();
  }
  std::set<std::string> names;
  wire::JsonValue::Array comparisons;
  for (const auto &diagnostic : verdict.comparisons) {
    if (!names.insert(diagnostic.comparison_id).second) {
      invalid();
    }
    comparisons.push_back(diagnostic_json(diagnostic));
  }
  wire::JsonObject object;
  const bool passed = verdict.exact_failure_reason_ids.empty() &&
                      std::ranges::all_of(verdict.comparisons,
                                          &NumericComparisonDiagnostic::passed);
  append(object, "status", {.storage = std::string(passed ? "pass" : "fail")});
  append(object, "comparisons", {.storage = std::move(comparisons)});
  append(object, "exact_failure_reason_ids",
         strings(verdict.exact_failure_reason_ids));
  return {.storage = std::move(object)};
}
} // namespace

wire::JsonValue tolerance_result_json(const ToleranceComparisonResult &result) {
  if (const auto *verdict = std::get_if<ToleranceComparisonVerdict>(&result)) {
    return verdict_json(*verdict);
  }
  const auto &missing = std::get<ComparisonNoEvidence>(result);
  if (missing.reason_id.empty()) {
    invalid();
  }
  wire::JsonObject object;
  append(object, "status", {.storage = std::string("no_evidence")});
  append(object, "reason_id", {.storage = missing.reason_id});
  append(object, "detail_ids", strings(missing.detail_ids));
  return {.storage = std::move(object)};
}

bool tolerance_result_passed(const ToleranceComparisonResult &result) {
  // Validate before inspecting a verdict. NoEvidence and an empty verdict can
  // never acquire PASS by vacuous truth or another passing role.
  static_cast<void>(tolerance_result_json(result));
  const auto *verdict = std::get_if<ToleranceComparisonVerdict>(&result);
  return verdict != nullptr && verdict->exact_failure_reason_ids.empty() &&
         std::ranges::all_of(verdict->comparisons,
                             &NumericComparisonDiagnostic::passed);
}

} // namespace kamerton::contracts::protocol

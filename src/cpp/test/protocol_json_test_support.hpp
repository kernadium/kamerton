#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/tolerance_result.hpp"
#include "test_assertion_support.hpp"

namespace kamerton::test {

[[nodiscard]] inline contracts::protocol::detail::JsonValue
parse_protocol_json_text(std::string_view text) {
  return contracts::protocol::detail::parse_protocol_json(bytes_of(text));
}

[[nodiscard]] inline contracts::protocol::detail::JsonValue &
mutable_field(contracts::protocol::detail::JsonObject &object,
              std::string_view name) {
  const auto found = std::ranges::find(object.names, name);
  if (found == object.names.end()) {
    throw std::runtime_error("missing protocol JSON field: " +
                             std::string(name));
  }
  return object.values.at(
      static_cast<std::size_t>(found - object.names.begin()));
}

[[nodiscard]] inline contracts::protocol::detail::JsonValue &
mutable_field(contracts::protocol::detail::JsonValue &value,
              std::string_view name) {
  return mutable_field(
      std::get<contracts::protocol::detail::JsonObject>(value.storage), name);
}

inline void append_field(contracts::protocol::detail::JsonObject &object,
                         std::string name,
                         contracts::protocol::detail::JsonValue entry) {
  object.names.push_back(std::move(name));
  object.values.push_back(std::move(entry));
}

inline void append_field(contracts::protocol::detail::JsonValue &value,
                         std::string name,
                         contracts::protocol::detail::JsonValue entry) {
  append_field(std::get<contracts::protocol::detail::JsonObject>(value.storage),
               std::move(name), std::move(entry));
}

inline void erase_field(contracts::protocol::detail::JsonObject &object,
                        std::string_view name) {
  const auto found = std::ranges::find(object.names, name);
  if (found == object.names.end()) {
    throw std::runtime_error("missing protocol JSON field: " +
                             std::string(name));
  }
  const auto position = found - object.names.begin();
  object.names.erase(found);
  object.values.erase(object.values.begin() + position);
}

inline void erase_field(contracts::protocol::detail::JsonValue &value,
                        std::string_view name) {
  erase_field(std::get<contracts::protocol::detail::JsonObject>(value.storage),
              name);
}

[[nodiscard]] inline contracts::protocol::detail::JsonValue::Array &
mutable_array_field(contracts::protocol::detail::JsonValue &value,
                    std::string_view name) {
  return std::get<contracts::protocol::detail::JsonValue::Array>(
      mutable_field(value, name).storage);
}

[[nodiscard]] inline contracts::protocol::detail::JsonValue
with_replaced_string_field(contracts::protocol::detail::JsonValue object,
                           std::string_view field, std::string replacement) {
  mutable_field(object, field) = {.storage = std::move(replacement)};
  return object;
}

[[nodiscard]] inline const contracts::protocol::detail::JsonObject &
required_object(const contracts::protocol::detail::JsonObject &object,
                std::string_view field, std::string_view owner) {
  return contracts::protocol::detail::require_object(
      contracts::protocol::detail::required(object, field, owner), field);
}

[[nodiscard]] inline const contracts::protocol::detail::JsonValue::Array &
required_array(const contracts::protocol::detail::JsonObject &object,
               std::string_view field, std::string_view owner) {
  return contracts::protocol::detail::require_array(
      contracts::protocol::detail::required(object, field, owner), field);
}

struct FailedExecutionReport final {
  contracts::protocol::detail::JsonObject root;
  contracts::protocol::detail::JsonObject error;
};

template <typename ExecutionResultLike>
[[nodiscard]] inline FailedExecutionReport
expect_failed_execution_report(const ExecutionResultLike &result,
                               std::int64_t expected_exit_code,
                               std::string_view expected_reason_code,
                               std::string_view detail_field = "error") {
  namespace wire = contracts::protocol::detail;
  expect(static_cast<std::int64_t>(result.exit_code()) == expected_exit_code,
         "unexpected execution exit code");
  expect(result.outputs().empty(),
         "failed execution must publish zero output payloads");
  auto root = wire::require_object(
      wire::parse_protocol_json(result.report_bytes()), "report");
  auto detail = required_object(root, detail_field, "report");
  expect(
      wire::require_string(wire::required(detail, "reason_code", detail_field),
                           "reason") == expected_reason_code,
      "unexpected report reason_code");
  return {.root = std::move(root), .error = std::move(detail)};
}

[[nodiscard]] inline contracts::protocol::NumericComparisonDiagnostic
synthetic_passing_diagnostic(std::string comparison_id,
                             double reference_norm = 0.0,
                             double absolute_limit = 0.0,
                             double effective_limit = 0.0) {
  return {.comparison_id = std::move(comparison_id),
          .passed = true,
          .reference_norm = reference_norm,
          .error_norm = 0.0,
          .absolute_limit = absolute_limit,
          .relative_limit = std::nullopt,
          .effective_limit = effective_limit,
          .maximum_absolute_error = 0.0,
          .maximum_finite_relative_error = std::nullopt,
          .first_violating_flat_index = std::nullopt,
          .bf16_mismatch_count = std::nullopt,
          .bf16_permitted_mismatch_count = std::nullopt,
          .maximum_nonexempt_bf16_code_distance = std::nullopt,
          .failure_reason_ids = {},
          .max_abs_limit = std::nullopt,
          .elementwise_violation = std::nullopt};
}

} // namespace kamerton::test

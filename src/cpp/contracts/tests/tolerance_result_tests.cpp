#include "doctest/doctest.h"

#include <limits>

#include "../../test/protocol_json_test_support.hpp"
#include "kamerton/contracts/protocol/tolerance_result.hpp"

namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;

namespace {
protocol::NumericComparisonDiagnostic diagnostic() {
  return kamerton::test::synthetic_passing_diagnostic("role", 2.0, 1.0, 1.0);
}
} // namespace

TEST_CASE("Should preserve optional diagnostics when typed comparison values "
          "are projected without numerical operations") {
  // Given: producer-supplied values, including an absent finite relative ratio.
  protocol::ToleranceComparisonVerdict verdict{{diagnostic()}, {}};
  // When: the native shared owner projects exactly the closed protocol fields.
  const auto value = protocol::tolerance_result_json(verdict);
  const auto &root = wire::require_object(value, "result");
  const auto &rows = wire::require_array(
      wire::required(root, "comparisons", "result"), "rows");
  const auto &row = wire::require_object(rows.front(), "diagnostic");
  // Then: all sixteen fields exist, absent stays null, and zero stays numeric.
  CHECK(row.names.size() == 16U);
  CHECK(wire::is_null(
      wire::required(row, "maximum_finite_relative_error", "row")));
  CHECK(wire::is_null(wire::required(row, "relative_limit", "row")));
  CHECK(wire::is_null(wire::required(row, "max_abs_limit", "row")));
  CHECK(wire::is_null(wire::required(row, "elementwise_violation", "row")));
  CHECK(protocol::tolerance_result_passed(verdict));
  verdict.comparisons.front().maximum_finite_relative_error = 0.0;
  const auto zero = protocol::tolerance_result_json(verdict);
  const auto &zero_root = wire::require_object(zero, "result");
  const auto &zero_row = wire::require_object(
      wire::require_array(wire::required(zero_root, "comparisons", "result"),
                          "rows")
          .front(),
      "row");
  CHECK_FALSE(wire::is_null(
      wire::required(zero_row, "maximum_finite_relative_error", "row")));
  CHECK(wire::canonicalize_protocol_json(zero) ==
        wire::canonicalize_protocol_json(
            wire::parse_protocol_json(wire::canonicalize_protocol_json(zero))));
}

TEST_CASE("Should preserve ordered NoEvidence when a projection-only control "
          "supplies an existing canonical reason") {
  // Given: an explicit test producer; no evaluator execution is claimed.
  const protocol::ComparisonNoEvidence missing{
      "comparison_role_closure",
      {"candidate:missing:first", "candidate:missing:second"}};
  // When: evidence is projected under its own non-verdict variant.
  const auto value = protocol::tolerance_result_json(missing);
  const auto &object = wire::require_object(value, "no evidence");
  const auto &details = wire::require_array(
      wire::required(object, "detail_ids", "no evidence"), "details");
  // Then: no empty/vacuous/global PASS replaces the source reason or order.
  CHECK_FALSE(protocol::tolerance_result_passed(missing));
  CHECK(object.names.size() == 3U);
  CHECK(wire::require_string(details[0], "first") == "candidate:missing:first");
  CHECK(wire::require_string(details[1], "second") ==
        "candidate:missing:second");
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(
                      protocol::ComparisonNoEvidence{{}, {}})),
                  protocol::ProtocolError);
}

TEST_CASE("Should refuse malformed typed diagnostics when nonfinite values "
          "or incomplete comparison sets would hide failure") {
  // Given: otherwise valid selected-policy producer values.
  protocol::ToleranceComparisonVerdict verdict{{diagnostic()}, {}};
  // When: empty/duplicate/nonfinite/unsafe exact-count inputs are substituted.
  // Then: the representation refuses; it never derives a tolerance or a PASS.
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(
                      protocol::ToleranceComparisonVerdict{})),
                  protocol::ProtocolError);
  verdict.comparisons.push_back(verdict.comparisons.front());
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(verdict)),
                  protocol::ProtocolError);
  verdict.comparisons.pop_back();
  verdict.comparisons.front().error_norm =
      std::numeric_limits<double>::infinity();
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(verdict)),
                  protocol::ProtocolError);
  verdict.comparisons.front() = diagnostic();
  verdict.comparisons.front().first_violating_flat_index =
      std::numeric_limits<std::uint64_t>::max();
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(verdict)),
                  protocol::ProtocolError);
  verdict.comparisons.front() = diagnostic();
  verdict.exact_failure_reason_ids = {"exact_update_count"};
  CHECK_FALSE(protocol::tolerance_result_passed(verdict));
}

TEST_CASE("Should project and validate closed elementwise violation fields "
          "when per-element limit diagnostics are populated") {
  // Given: a failed comparison carrying max_abs_limit and signed coordinates.
  auto failed = diagnostic();
  failed.passed = false;
  failed.first_violating_flat_index = 3U;
  failed.failure_reason_ids = {"elementwise_limit"};
  failed.max_abs_limit = 0.05;
  failed.elementwise_violation =
      protocol::ElementwiseViolation{.flat_index = 3U,
                                     .element_index = {1U, 1U},
                                     .expected = -2.0,
                                     .actual = -2.5,
                                     .absolute_error = 0.5,
                                     .limit = 0.05};
  const protocol::ToleranceComparisonVerdict verdict{{failed}, {}};
  // When: projected through the shared C++ protocol owner and re-parsed.
  const auto encoded = wire::canonicalize_protocol_json(
      protocol::tolerance_result_json(verdict));
  const auto reparsed = wire::parse_protocol_json(encoded);
  const auto &root = wire::require_object(reparsed, "result");
  const auto &row = wire::require_object(
      wire::require_array(wire::required(root, "comparisons", "result"), "rows")
          .front(),
      "row");
  const auto &violation = wire::require_object(
      wire::required(row, "elementwise_violation", "row"), "violation");
  // Then: all six closed coordinate fields survive with signed values intact.
  CHECK(row.names.size() == 16U);
  CHECK(violation.names.size() == 6U);
  CHECK(wire::require_array(
            wire::required(violation, "element_index", "violation"), "index")
            .size() == 2U);
  CHECK_FALSE(protocol::tolerance_result_passed(verdict));
  // And invalid domains are refused rather than silently rounded or passed.
  auto bad_limit = failed;
  bad_limit.max_abs_limit = -0.1;
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(
                      protocol::ToleranceComparisonVerdict{{bad_limit}, {}})),
                  protocol::ProtocolError);
  auto bad_expected = failed;
  bad_expected.elementwise_violation->expected =
      std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(
      static_cast<void>(protocol::tolerance_result_json(
          protocol::ToleranceComparisonVerdict{{bad_expected}, {}})),
      protocol::ProtocolError);
  auto bad_index = failed;
  bad_index.elementwise_violation->flat_index =
      std::numeric_limits<std::uint64_t>::max();
  CHECK_THROWS_AS(static_cast<void>(protocol::tolerance_result_json(
                      protocol::ToleranceComparisonVerdict{{bad_index}, {}})),
                  protocol::ProtocolError);
}

#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../test/test_expect_support.hpp"
#include "diagnostics_test_support.hpp"
#include "kamerton/diagnostics/reset_plan.hpp"

namespace diagnostics = kamerton::diagnostics;
namespace support = kamerton::diagnostics::test_support;

namespace {

class FixedPolicy final : public diagnostics::DiagnosticResetPolicy {
public:
  FixedPolicy(std::string identity,
              std::vector<diagnostics::DiagnosticNeuronCoordinate> selections)
      : identity_(std::move(identity)), selections_(std::move(selections)) {}

  [[nodiscard]] std::string_view policy_identity_sha256() const override {
    return identity_;
  }
  [[nodiscard]] std::vector<diagnostics::DiagnosticNeuronCoordinate>
  select(const diagnostics::DiagnosticInspection &) const override {
    ++call_count_;
    return selections_;
  }
  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }

private:
  std::string identity_;
  std::vector<diagnostics::DiagnosticNeuronCoordinate> selections_;
  mutable std::size_t call_count_ = 0U;
};

class SubstitutingIdentityPolicy final
    : public diagnostics::DiagnosticResetPolicy {
public:
  [[nodiscard]] std::string_view policy_identity_sha256() const override {
    return identity_;
  }
  [[nodiscard]] std::vector<diagnostics::DiagnosticNeuronCoordinate>
  select(const diagnostics::DiagnosticInspection &) const override {
    identity_ = "identity-substituted-during-selection";
    return {{0U, 0U}};
  }

private:
  mutable std::string identity_{support::policy_identity};
};

template <typename Operation>
void require_error(Operation &&operation,
                   diagnostics::DiagnosticErrorCode expected) {
  ::kamerton::test::expect_error_code<diagnostics::DiagnosticError>(
      std::forward<Operation>(operation), expected,
      "diagnostic operation refused with wrong code",
      "diagnostic operation did not refuse");
}

} // namespace

TEST_CASE(
    "Should match frozen raw formulas when complete snapshots are inspected") {
  GIVEN("an admitted training configuration and complete immutable evidence") {
    const auto configuration = support::diagnostic_configuration();
    const support::CompleteEngineSnapshot engine(configuration);
    const support::CompleteOptimizerSnapshot optimizer(configuration);

    WHEN("the complete diagnostic registry is inspected twice") {
      const auto first =
          diagnostics::inspect(configuration, engine, &optimizer);
      const auto second =
          diagnostics::inspect(configuration, engine, &optimizer);

      THEN("all 19 fields, exact known bits, and identities are stable") {
        CHECK(first.metrics().size() == 63U);
        std::set<std::string_view> fields;
        for (const auto &metric : first.metrics()) {
          fields.insert(metric.field().field_id());
        }
        CHECK(fields.size() == 19U);
        CHECK(first.inspection_identity_sha256() ==
              second.inspection_identity_sha256());
        CHECK(support::finite_bits(support::metric(first, "per_neuron:0:0",
                                                   "activation_statistics")) ==
              0x3ff5'5555'5555'5555ULL);
        CHECK(support::finite_bits(support::metric(first, "per_neuron:0:0",
                                                   "activation_statistics"),
                                   1U) == 0x3ff3'f49c'0b9a'd4dcULL);
        CHECK(support::finite_bits(
                  support::metric(first, "per_layer:0", "activation_norm")) ==
              0x4000'5476'6607'9ba7ULL);
        const auto &dead =
            support::metric(first, "per_layer:0", "dead_neuron_count");
        CHECK(std::get<std::uint64_t>(dead.raw_numbers()->front()) == 1U);
      }
    }
  }
}

namespace {

// Exact analytical error_correlation_score for losses={1,2,4} and
// activation[:,0]={1,0,3} is 11/14 (0x3fe9'2492'4924'9249 in binary64).
// FMA contraction shifts the final variance term by at most 1 binary64 ULP
// (0x3fe9'2492'4924'9249 contracted vs 0x3fe9'2492'4924'924a uncontracted).
[[nodiscard]] bool within_one_positive_binary64_ulp(double observed,
                                                    double exact) noexcept {
  if (!std::isfinite(observed) || observed < 0.0 || !std::isfinite(exact) ||
      exact < 0.0) {
    return false;
  }
  const auto observed_bits = std::bit_cast<std::uint64_t>(observed);
  const auto exact_bits = std::bit_cast<std::uint64_t>(exact);
  const std::uint64_t ulp_distance = observed_bits >= exact_bits
                                         ? observed_bits - exact_bits
                                         : exact_bits - observed_bits;
  return ulp_distance <= 1U;
}

} // namespace

TEST_CASE("Should match analytical error correlation score within one binary64 "
          "ULP when diagnostic inspection runs") {
  GIVEN(
      "an admitted training configuration and complete diagnostic snapshots") {
    const auto configuration = support::diagnostic_configuration();
    const support::CompleteEngineSnapshot engine(configuration);
    const support::CompleteOptimizerSnapshot optimizer(configuration);

    WHEN("the complete diagnostic registry is inspected") {
      const auto inspection =
          diagnostics::inspect(configuration, engine, &optimizer);

      THEN("error correlation score matches exact 11/14 within 1 ULP and "
           "larger shifts are rejected") {
        constexpr double exact_correlation = 11.0 / 14.0;
        const double observed =
            std::bit_cast<double>(support::finite_bits(support::metric(
                inspection, "per_neuron:0:0", "error_correlation_score")));
        const auto exact_bits = std::bit_cast<std::uint64_t>(exact_correlation);
        CHECK(within_one_positive_binary64_ulp(observed, exact_correlation));
        CHECK_FALSE(within_one_positive_binary64_ulp(
            std::bit_cast<double>(exact_bits + 2U), exact_correlation));
        CHECK_FALSE(within_one_positive_binary64_ulp(
            std::bit_cast<double>(exact_bits - 2U), exact_correlation));
        CHECK_FALSE(within_one_positive_binary64_ulp(
            std::numeric_limits<double>::quiet_NaN(), exact_correlation));
      }
    }
  }
}

TEST_CASE("Should authenticate policy before callback when a reset plan is "
          "proposed") {
  GIVEN("one inspected two-neuron block and an unsorted caller policy") {
    const auto configuration = support::diagnostic_configuration();
    const support::CompleteEngineSnapshot engine(configuration);
    const auto inspection = diagnostics::inspect(configuration, engine);
    const FixedPolicy policy(std::string(support::policy_identity),
                             {{0U, 1U}, {0U, 0U}});

    WHEN("the advisory plan is proposed") {
      const auto plan = diagnostics::propose_reset_plan(inspection, policy);

      THEN("selection is private, sorted, bound, and non-executing") {
        REQUIRE(plan.selections().size() == 2U);
        CHECK(plan.advisory_only());
        CHECK(plan.selections()[0] ==
              diagnostics::DiagnosticNeuronCoordinate(0U, 0U));
        CHECK(plan.selections()[1] ==
              diagnostics::DiagnosticNeuronCoordinate(0U, 1U));
        CHECK(plan.inspection_identity_sha256() ==
              inspection.inspection_identity_sha256());
        CHECK(policy.call_count() == 1U);
      }
    }
  }

  GIVEN("a policy with an unauthenticated identity") {
    const auto configuration = support::diagnostic_configuration();
    const support::CompleteEngineSnapshot engine(configuration);
    const auto inspection = diagnostics::inspect(configuration, engine);
    const FixedPolicy policy("not-a-digest", {{0U, 0U}});

    WHEN("planning crosses the caller boundary") {
      THEN("the identity refusal wins before external code executes") {
        require_error(
            [&] {
              static_cast<void>(
                  diagnostics::propose_reset_plan(inspection, policy));
            },
            diagnostics::DiagnosticErrorCode::invalid_identity);
        CHECK(policy.call_count() == 0U);
      }
    }
  }

  GIVEN("a stateful policy that substitutes its identity during selection") {
    const auto configuration = support::diagnostic_configuration();
    const support::CompleteEngineSnapshot engine(configuration);
    const auto inspection = diagnostics::inspect(configuration, engine);
    const SubstitutingIdentityPolicy policy;

    WHEN("the authenticated policy callback mutates its own identity") {
      const auto plan = diagnostics::propose_reset_plan(inspection, policy);

      THEN("the plan retains the identity authenticated before the callback") {
        CHECK(plan.policy_identity_sha256() == support::policy_identity);
      }
    }
  }
}

TEST_CASE("Should reject duplicate and excessive selections when policy output "
          "is invalid") {
  // When: support::diagnostic_configuration exercises the stated case inputs.
  const auto configuration = support::diagnostic_configuration();
  const support::CompleteEngineSnapshot engine(configuration);
  const auto inspection = diagnostics::inspect(configuration, engine);

  GIVEN("a duplicate inspected coordinate") {
    const FixedPolicy duplicate(std::string(support::policy_identity),
                                {{0U, 0U}, {0U, 0U}});
    THEN("membership validation refuses the duplicate") {
      require_error(
          [&] {
            static_cast<void>(
                diagnostics::propose_reset_plan(inspection, duplicate));
          },
          diagnostics::DiagnosticErrorCode::invalid_reset_selection);
    }
  }

  GIVEN("more coordinates than the finite inspected roster") {
    const FixedPolicy excessive(std::string(support::policy_identity),
                                {{0U, 0U}, {0U, 1U}, {1U, 0U}});
    THEN("count precedence refuses before coordinate membership") {
      require_error(
          [&] {
            static_cast<void>(
                diagnostics::propose_reset_plan(inspection, excessive));
          },
          diagnostics::DiagnosticErrorCode::reset_selection_count_exceeded);
    }
  }
}

TEST_CASE("Should reject optimizer evidence when moment extents disagree") {
  GIVEN("a shorter second moment than the other immutable optimizer series") {
    WHEN("the optimizer snapshot value is constructed") {
      THEN("the typed snapshot refusal wins before indexed access") {
        require_error(
            [] {
              static_cast<void>(
                  diagnostics::DiagnosticOptimizerParameterSnapshot(
                      diagnostics::DiagnosticNumericSeries({1.0, 2.0}),
                      diagnostics::DiagnosticNumericSeries({1.0}),
                      diagnostics::DiagnosticNumericSeries({1.0, 1.0}),
                      diagnostics::DiagnosticNumericSeries({1.0, 1.0}), false));
            },
            diagnostics::DiagnosticErrorCode::
                invalid_optimizer_parameter_snapshot);
      }
    }
  }
}

TEST_CASE("Should expose no completed-reset rule when a general diagnostic "
          "error is observed") {
  GIVEN("every error code outside completed-reset validation") {
    constexpr std::array general_codes{
        diagnostics::DiagnosticErrorCode::invalid_identity,
        diagnostics::DiagnosticErrorCode::invalid_numeric_series,
        diagnostics::DiagnosticErrorCode::invalid_numeric_matrix,
        diagnostics::DiagnosticErrorCode::invalid_optimizer_parameter_snapshot,
        diagnostics::DiagnosticErrorCode::engine_configuration_mismatch,
        diagnostics::DiagnosticErrorCode::optimizer_evidence_requires_training,
        diagnostics::DiagnosticErrorCode::snapshot_binding_mismatch,
        diagnostics::DiagnosticErrorCode::subject_roster_overflow,
        diagnostics::DiagnosticErrorCode::snapshot_shape_mismatch,
        diagnostics::DiagnosticErrorCode::parameter_extent_mismatch,
        diagnostics::DiagnosticErrorCode::invalid_q8_codebook,
        diagnostics::DiagnosticErrorCode::invalid_bias_correction,
        diagnostics::DiagnosticErrorCode::allocation_failed,
        diagnostics::DiagnosticErrorCode::reset_selection_count_exceeded,
        diagnostics::DiagnosticErrorCode::invalid_reset_selection,
        diagnostics::DiagnosticErrorCode::internal_contract,
    };

    WHEN("the optional completed-reset rule is queried") {
      THEN("no completed-reset rule is reported") {
        for (const auto code : general_codes) {
          const diagnostics::DiagnosticError error(code, "general refusal");
          CHECK_FALSE(error.completed_reset_rule().has_value());
        }
      }
    }
  }

  GIVEN("every completed-reset validation rule") {
    WHEN("the rule-specific error constructor is used") {
      THEN("the matching typed rule is present") {
        for (std::uint8_t index = 0U; index < 22U; ++index) {
          const auto rule =
              static_cast<diagnostics::CompletedResetValidationRule>(index);
          const diagnostics::DiagnosticError error(rule);
          REQUIRE(error.completed_reset_rule().has_value());
          CHECK(*error.completed_reset_rule() == rule);
          CHECK(error.code() ==
                diagnostics::DiagnosticErrorCode::completed_reset_validation);
        }
      }
    }
  }

  GIVEN("the completed-reset code passed through the generic constructor") {
    WHEN("the reserved code is normalized") {
      const diagnostics::DiagnosticError error(
          diagnostics::DiagnosticErrorCode::completed_reset_validation,
          "generic construction cannot forge a completed-reset rule");

      THEN("the value is a general internal-contract error") {
        CHECK(error.code() ==
              diagnostics::DiagnosticErrorCode::internal_contract);
        CHECK_FALSE(error.completed_reset_rule().has_value());
      }
    }
  }
}

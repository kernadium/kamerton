#include "doctest/doctest.h"

#include <array>
#include <set>

#include "../../source/engine/graph/graph_error_boundary.hpp"
#include "../../source/runner/capability/private_capabilities.hpp"
#include "../../source/runner/training/training_residency.hpp"
#include "capability_test_support.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "process_fixture_support.hpp"
#include "registration_proposal.hpp"
#include "selftest/private_selftest_test_support.hpp"

TEST_CASE("Should retain complete mode-less Kokkos routes when route "
          "assessments compose") {
  namespace protocol = kamerton::contracts::protocol;
  namespace wire = protocol::detail;
  // Given: the engine's two source-owned complete numeric route proposals.
  // When: the actual proposal and admission produce their shared
  // denominator.
  const auto residency =
      kamerton::kokkos::runner::detail::proposed_training_state_residency();
  const auto result = protocol::unassessed_repeatability_json(residency);
  const auto &rows = wire::require_array(result, "repeatability");
  REQUIRE(rows.size() == 2U);
  for (const auto &row : rows) {
    const auto &record = wire::require_object(row, "assessment");
    const auto &route =
        wire::required(record, "resolved_execution", "assessment");
    const auto execution = wire::parse_requested_execution(route);
    // Then: only the two remaining numeric identities appear, never mode
    // aliases.
    CHECK(wire::require_object(route, "execution").names.size() == 11U);
    CHECK(execution.target().configuration_id ==
          (execution.data_types().compute == "bf16"
               ? kamerton::kokkos::runner::detail::registration_proposal::
                     bf16_execution[3U]
               : kamerton::kokkos::runner::detail::registration_proposal::
                     fp32_execution[3U]));
    CHECK(wire::require_string(wire::required(record, "status", "assessment"),
                               "status") == "not_assessed");
  }
}

TEST_CASE("Should preserve prerequisites and unknown answers when route "
          "availability is assessed") {
  namespace contracts = kamerton::contracts;
  namespace engine = kamerton::kokkos::engine;
  namespace detail = kamerton::kokkos::runner::detail;
  using Answer = contracts::CapabilityAnswer;
  // Given: injected HOST observations, not discovery experiments or GPU proof.
  for (const auto type :
       {Answer::proven_false, Answer::proven_true, Answer::not_claimed}) {
    for (const bool scalar_arithmetic : {false, true}) {
      engine::detail::CapabilityAssessment assessment{
          .runtime = {},
          .scalar_witnesses = {},
          .snapshot = contracts::CapabilitySnapshot(
              scalar_arithmetic, "host_scalar_mechanism",
              {contracts::DataTypeCapability(
                   contracts::ElementDataType::bfloat16,
                   {.type_present = type}),
               contracts::DataTypeCapability(
                   contracts::ElementDataType::binary32,
                   {.type_present = type})},
              false, false, false)};
      detail::capability_detail::Binding binding{};
      binding.assessment = &assessment;
      detail::PrivateCapabilityRegistration row{};
      row.dtype = "fp32";
      row.predicate_kind = "route_available";
      // When: the actual shared Kokkos composite evaluates the existing dtype
      // and FP32 optimizer-state host-arithmetic prerequisites.
      const auto actual =
          detail::capability_detail::predicate_value(binding, row);
      // Then: unknown is never false/unsupported; assessment status is no
      // input.
      const auto expected =
          type == Answer::not_claimed
              ? Answer::not_claimed
              : contracts::capability_answer(type == Answer::proven_true &&
                                             scalar_arithmetic);
      CHECK(actual == expected);
    }
  }
}

namespace capability_test {
namespace contracts = kamerton::contracts;
namespace detail = kamerton::kokkos::runner::detail;
namespace engine = kamerton::kokkos::engine;
namespace wire = kamerton::contracts::protocol::detail;

TEST_CASE(
    "Should reject FP16 declarations when any recipe dtype selects them") {
  // Given: recognized FP16 tokens in every requested execution dtype slot.
  const auto inputs =
      kamerton::kokkos::runner::test_support::private_selftest_inputs();
  for (const std::string_view field : {"master_dtype", "compute_dtype",
                                       "accumulation_dtype", "storage_dtype"}) {
    auto execution = wire::parse_protocol_json(
        wire::canonicalize_protocol_json(inputs.execution));
    kamerton::kokkos::runner::process_fixture::replace(
        execution, field, {.storage = std::string("fp16")});
    const auto admitted = request(execution);
    // When: dispatch refuses the recipe before any capability/device query.
    const auto result = kamerton::kokkos::runner::execute_request(admitted, {});
    const auto report = wire::parse_protocol_json(result.report_bytes());
    const auto &root = wire::require_object(report, "report");
    const auto &error =
        wire::require_object(wire::required(root, "error", "report"), "error");
    // Then: missing capability proof is not fabricated into an exit-5 refusal.
    CAPTURE(field);
    CHECK(result.exit_code() == 2U);
    CHECK(result.outputs().empty());
    CHECK(text(error, "reason_code") == "fp16_not_in_training_recipe");
    CHECK_NOTHROW(
        wire::require_exact_fields(error,
                                   std::array{std::string_view{"reason_code"},
                                              std::string_view{"message"}},
                                   "error"));
    CHECK(wire::is_null(wire::required(root, "refusal", "report")));
  }
}

TEST_CASE("Should probe every available resident route when synthetic device "
          "assessments vary") {
  // Given: projection-only observations, not physical capability evidence.
  for (const std::string scenario :
       {"all_routes", "missing_bf16", "wrong_architecture"}) {
    CAPTURE(scenario);
    auto observed = observation();
    if (scenario == "missing_bf16") {
      observed.runtime.bfloat16_store_add.front().observed_stored_bits ^= 1U;
    }
    if (scenario == "wrong_architecture") {
      observed.runtime.runtime_architecture = "absent";
    }
    observed = engine::detail::assess_runtime_capability(observed.runtime);
    std::set<std::string> executed;
    // When: the same route assessor invokes only typed available routes.
    const auto result =
        detail::observe_resident_prediction(observed, [&](const auto &route) {
          CHECK(executed
                    .insert(wire::parse_requested_execution(route)
                                .data_types()
                                .compute)
                    .second);
        });
    const auto &rows = wire::require_array(result, "resident");
    // Then: every admitted route has one truthful status; unselected is not
    // unavailable.
    REQUIRE(rows.size() == 2U);
    for (const auto &value : rows) {
      const auto &row = wire::require_object(value, "resident row");
      const auto dtype = wire::parse_requested_execution(
                             wire::required(row, "resolved_execution", "row"))
                             .data_types()
                             .compute;
      const bool available = scenario == "all_routes" ||
                             (scenario == "missing_bf16" && dtype == "fp32");
      CHECK(text(row, "status") == (available ? "implemented" : "not_started"));
      CHECK(executed.contains(dtype) == available);
    }
  }
}

TEST_CASE("Should propagate a resident execution failure when an available "
          "synthetic route probe throws") {
  // Given: available synthetic observations and a deliberately failing probe
  // dependency.
  const auto observed = observation();
  std::size_t calls = 0U;
  // When: the available route's probe fails during actual execution.
  // Then: failure is not downgraded to not_started or a partial success report.
  CHECK_THROWS_AS(static_cast<void>(detail::observe_resident_prediction(
                      observed,
                      [&](const auto &) {
                        ++calls;
                        throw std::runtime_error("planted_probe_failure");
                      })),
                  std::runtime_error);
  CHECK(calls == 1U);
}

TEST_CASE("Should preserve graph allocation error identities when shared graph "
          "entry conversion catches host failures") {
  // Given: the same error boundary used by ordinary and resident graphs.
  for (const bool length : {false, true}) {
    CAPTURE(length);
    // When: allocation or extent failure occurs inside graph
    // construction/execution.
    try {
      engine::detail::graph_error_boundary([&] {
        if (length) {
          throw std::length_error("planted_extent");
        }
        throw std::bad_alloc();
      });
      FAIL("graph failure was swallowed");
    } catch (const engine::EngineError &error) {
      // Then: both routes retain the exact established engine error code.
      CHECK(error.code() ==
            (length ? engine::EngineErrorCode::extent_unrepresentable
                    : engine::EngineErrorCode::allocation_failed));
    }
  }
}

} // namespace capability_test

TEST_CASE("Should reject contradictory capability snapshots when injected "
          "observations disagree") {
  using namespace capability_test;
  // Given: one coherent injected same-device storage assessment.
  const auto valid = observation();
  CHECK_NOTHROW(detail::require_capability_observation(valid));
  for (const std::string_view defect :
       {"dtype_order", "library", "matrix", "storage_vote", "fp32_vote",
        "ordinal"}) {
    CAPTURE(defect);
    auto observed = observation();
    auto rows = observed.snapshot.data_type_capabilities();
    const auto dtype = defect == "dtype_order"
                           ? contracts::ElementDataType::binary32
                           : contracts::ElementDataType::bfloat16;
    rows[0U] = contracts::DataTypeCapability(
        dtype,
        {
            .type_present = defect == "storage_vote"
                                ? contracts::CapabilityAnswer::not_claimed
                                : contracts::CapabilityAnswer::proven_true,
            .library_accelerated =
                defect == "library" ? contracts::CapabilityAnswer::proven_true
                                    : contracts::CapabilityAnswer::not_claimed,
            .native_matrix_core_on_this_device =
                defect == "matrix" ? contracts::CapabilityAnswer::proven_true
                                   : contracts::CapabilityAnswer::not_claimed,
        });
    if (defect == "fp32_vote" || defect == "ordinal") {
      rows[1U] = contracts::DataTypeCapability(
          contracts::ElementDataType::binary32, {});
    }
    if (defect == "ordinal") {
      observed.runtime.device_ordinal = -1;
      rows[0U] = contracts::DataTypeCapability(
          contracts::ElementDataType::bfloat16, {});
    }
    observed.snapshot = engine::CapabilitySnapshot{
        valid.snapshot.strict_scalar_semantics_supported(),
        valid.snapshot.strict_scalar_provider_identity(),
        rows,
        true,
        false,
        false};
    // When: either closure or the independently observed storage vote changes.
    // Then: its exact contradiction branch fires, not a later publication
    // check.
    const auto message =
        defect == "storage_vote" || defect == "fp32_vote" || defect == "ordinal"
            ? "capability type presence contradicts executed storage probes"
            : "capability observation contradicts compiled cpp_kokkos routes";
    CHECK_THROWS_WITH_AS(detail::require_capability_observation(observed),
                         message, kamerton::kokkos::runner::RunnerError);
  }
}

TEST_CASE("Should distinguish missing storage proof when an executed mismatch "
          "loses its witness") {
  using namespace capability_test;
  // Given: an injected same-device FP32 and BF16 assessment, without a GPU
  // query.
  auto runtime = observation().runtime;
  runtime.binary32_store_add.observed_stored_bits ^= 1U;
  // When: a bound executed word differs, then the witness is removed.
  // Then: mismatch is evidenced false; missing proof stays not_claimed.
  CHECK(runtime.binary32_type_answer() ==
        contracts::CapabilityAnswer::proven_false);
  runtime.binary32_store_add = {};
  CHECK(runtime.binary32_type_answer() ==
        contracts::CapabilityAnswer::not_claimed);
  runtime = observation().runtime;
  runtime.bfloat16_store_add[0U].observed_stored_bits ^= 1U;
  CHECK(runtime.bfloat16_type_answer() ==
        contracts::CapabilityAnswer::proven_false);
  runtime.bfloat16_store_add = {};
  CHECK(runtime.bfloat16_type_answer() ==
        contracts::CapabilityAnswer::not_claimed);
}

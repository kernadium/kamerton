#include "doctest/doctest.h"

#include "../../../source/runner/capability/capability_route.hpp"
#include "../apply_optimizer/apply_optimizer_test_support.hpp"
#include "../report_surgery.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace support = runner::apply_optimizer_test_support;
namespace training = runner::train_step_test_support;
namespace graph = runner::graph_process_test_support;
namespace native = kamerton::hip::engine::test_support;
namespace surgery = runner::report_surgery;
using surgery::member;

constexpr training::TrainingCase row{.bf16 = true,
                                     .loss = "mean_squared_error",
                                     .optimizer = "adamw32",
                                     .width = 16U};

void check_apply_report(support::ApplyFixture fixture,
                        const detail::JsonValue &report, unsigned expected,
                        std::string_view message) {
  fixture.inputs.back() = training::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      detail::canonicalize_protocol_json(report));
  const auto result =
      runner::execute_request(support::request_for(fixture), fixture.inputs);
  CHECK(result.exit_code() == expected);
  CHECK(result.outputs().empty());
  const auto refusal = detail::parse_protocol_json(result.report_bytes());
  CHECK(
      std::get<std::string>(member(member(refusal, "error"), "message").storage)
          .find(message) != std::string::npos);
}

TEST_CASE(
    "Should classify genuine wrong and refused producers as missing authority "
    "only after validating their outcome envelopes when a producer outcome is "
    "valid but cannot supply the requested authority") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture(row);
  const auto applied =
      // When: runner::execute_request exercises the stated case inputs.
      runner::execute_request(support::request_for(fixture), fixture.inputs);
  // Then: the checks verify classify genuine wrong and refused producers as
  // missing authority only after validating their outcome envelopes.
  REQUIRE(applied.exit_code() == 0U);
  check_apply_report(fixture,
                     detail::parse_protocol_json(applied.report_bytes()), 2U,
                     "successful allowed producer");
  const auto request = support::request_for(fixture);
  const auto refused =
      runner::refusal_result(request, detail::device_target_identity_refusal());
  auto report = detail::parse_protocol_json(refused.report_bytes());
  check_apply_report(fixture, report, 2U, "successful allowed producer");
  member(member(report, "refusal"), "explanation") = {.storage = nullptr};
  check_apply_report(fixture, report, 4U, "");
  const auto failed = runner::execute_request(
      runner::test_support::valid_request("backward"), {});
  REQUIRE(failed.exit_code() != 0U);
  report = detail::parse_protocol_json(failed.report_bytes());
  check_apply_report(fixture, report, 2U, "successful allowed producer");
  member(member(report, "error"), "message") = {.storage = nullptr};
  check_apply_report(fixture, report, 4U, "");
}

TEST_CASE("Should reject a genuine backward report as parameter state "
          "authority through the ordinary backward consumer when backward "
          "output is supplied as parameter-state authority") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture(row);
  const auto initial = training::training_fixture(row);
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  for (const auto role : {"parameters", "input", "target"}) {
    inputs.push_back(training::named(initial.inputs, role));
  }
  inputs.push_back(training::json_input(
      "parameter_state_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      training::copy_bytes(fixture.inputs.back().bytes())));
  auto text = graph::backward_request(true, row.loss, inputs);
  native::replace_once(text, graph::configuration(true, row.loss),
                       fixture.configuration);
  const auto result =
      // When: runner::execute_request exercises the stated case inputs.
      runner::execute_request(::kamerton::contracts::protocol::parse_request(
                                  runner::test_support::bytes(text)),
                              inputs);
  // Then: the checks verify reject a genuine backward report as parameter state
  // authority through the ordinary backward consumer.
  CHECK(result.exit_code() == 2U);
  CHECK(result.outputs().empty());
  const auto report = detail::parse_protocol_json(result.report_bytes());
  CHECK(std::get<std::string>(
            member(member(report, "error"), "message").storage) ==
        "state authority requires a successful allowed producer");
}

TEST_CASE("Should distinguish valid producer execution substitution from a "
          "malformed execution identity when a producer execution tuple is "
          "foreign or malformed") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture(row);
  // When: detail::parse_protocol_json exercises the stated case inputs.
  // Then: the checks verify distinguish valid producer execution substitution
  // from a malformed execution identity.
  auto report = detail::parse_protocol_json(fixture.inputs.back().bytes());
  member(report, "resolved_execution") = detail::parse_protocol_json(
      runner::test_support::bytes(training::execution(false)));
  check_apply_report(fixture, report, 2U, "execution resolution differs");
  member(member(report, "resolved_execution"),
         "backend_id") = {.storage = nullptr};
  check_apply_report(fixture, report, 4U, "");
}

TEST_CASE("Should distinguish missing or duplicate required snapshots from "
          "malformed duplicate artifact roles when required snapshots are "
          "missing or duplicated") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture(row);
  for (const unsigned mutation : {0U, 1U, 2U, 3U}) {
    CAPTURE(mutation);
    // When: detail::parse_protocol_json exercises the stated case inputs.
    // Then: the checks verify distinguish missing or duplicate required
    // snapshots from malformed duplicate artifact roles.
    auto report = detail::parse_protocol_json(fixture.inputs.back().bytes());
    auto &array = std::get<detail::JsonValue::Array>(
        (mutation < 2U ? member(member(report, "provenance"), "snapshots")
                       : member(report, "outputs"))
            .storage);
    if (mutation % 2U == 0U) {
      array.clear();
    } else {
      const auto first = array.front();
      array.push_back(first);
    }
    check_apply_report(fixture, report, mutation == 3U ? 4U : 2U, "");
  }
}

TEST_CASE("Should distinguish known disallowed snapshot phases and types from "
          "unknown format enums when snapshot phases or types are disallowed "
          "or unknown") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture(row);
  for (const auto field : {"producer_verb", "phase", "type"}) {
    for (const bool malformed : {false, true}) {
      CAPTURE(field);
      CAPTURE(malformed);
      // When: detail::parse_protocol_json exercises the stated case inputs.
      // Then: the checks verify distinguish known disallowed snapshot phases
      // and types from unknown format enums.
      auto report = detail::parse_protocol_json(fixture.inputs.back().bytes());
      auto &snapshot = surgery::element(
          member(member(report, "provenance"), "snapshots"), 0U);
      auto &phase = member(snapshot, "snapshot_identity");
      const std::string_view name(field);
      const std::string replacement = malformed                 ? "unknown"
                                      : name == "producer_verb" ? "train-step"
                                      : name == "phase" ? "forward"
                                                        : "activation_cache_v1";
      member(phase, field) = {.storage = replacement};
      if (!malformed && name == "type") {
        member(phase, "phase") = {.storage = std::string("forward")};
        member(phase, "producer_verb") = {.storage = std::string("forward")};
        member(phase, "payload_artifact_name") = {
            .storage = std::string("activation_cache")};
        member(snapshot, "target_artifact_identity") = {.storage = nullptr};
      }
      check_apply_report(fixture, report, malformed ? 4U : 2U, "");
    }
  }
}

} // namespace

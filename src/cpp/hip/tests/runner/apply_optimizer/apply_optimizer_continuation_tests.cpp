#include "doctest/doctest.h"

#include "../../../source/runner/training/training_internal.hpp"
#include "../report_surgery.hpp"
#include "../reset/reset_test_support.hpp"
#include "apply_optimizer_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace support = runner::apply_optimizer_test_support;
namespace training = runner::train_step_test_support;
namespace graph = runner::graph_process_test_support;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace reset = runner::reset_test_support;
namespace detail = runner::detail;
namespace surgery = runner::report_surgery;

[[nodiscard]] runner::ExecutionResult
run(const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return process::run_execution_process("apply-continuation",
                                        native::text(request.canonical_json()),
                                        request, inputs);
}

[[nodiscard]] ::kamerton::artifacts::ArtifactPayload
relocate(const ::kamerton::artifacts::ArtifactPayload &payload,
         std::string_view role) {
  return process::relocate_input(payload, role);
}

[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest
configured_request(std::string_view request, const std::string &configuration) {
  auto document =
      detail::parse_protocol_json(runner::test_support::bytes(request));
  const auto admitted_configuration =
      detail::parse_protocol_json(runner::test_support::bytes(configuration));
  surgery::member(document, "requested_execution") =
      surgery::member(admitted_configuration, "execution_configuration");
  return ::kamerton::contracts::protocol::parse_request(
      detail::canonicalize_protocol_json(document));
}

[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest backward_request(
    const support::ApplyFixture &fixture,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto text =
      graph::backward_request(fixture.row.bf16, fixture.row.loss, inputs);
  native::replace_once(text,
                       graph::configuration(fixture.row.bf16, fixture.row.loss),
                       fixture.configuration);
  return configured_request(text, fixture.configuration);
}

[[nodiscard]] std::vector<::kamerton::artifacts::ArtifactPayload>
backward_inputs(const support::ApplyFixture &fixture,
                const runner::ExecutionResult &producer, bool reset_producer) {
  const auto sources = training::training_fixture(fixture.row);
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs{
      relocate(training::named(producer.outputs(), "next_parameters"),
               "parameters"),
      training::named(sources.inputs, "input"),
      training::named(sources.inputs, "target"),
      training::json_input(
          "parameter_state_report",
          ::kamerton::contracts::protocol::engine_protocol_contract_id,
          {producer.report_bytes().begin(), producer.report_bytes().end()}),
  };
  if (reset_producer) {
    inputs.push_back(
        relocate(training::named(producer.outputs(), "neuron_reset_event"),
                 "last_reset_event"));
  }
  return inputs;
}

[[nodiscard]] support::ApplyFixture
continue_fixture(support::ApplyFixture fixture,
                 const runner::ExecutionResult &producer, bool reset_producer) {
  const auto inputs = backward_inputs(fixture, producer, reset_producer);
  const auto gradient = run(backward_request(fixture, inputs), inputs);
  for (auto &input : fixture.inputs) {
    const auto &role = input.reference().name();
    if (role == "parameters" || role == "optimizer_state" ||
        role == "optimizer_state_tensorpack" || role == "neuron_reset_ledger") {
      input =
          relocate(training::named(producer.outputs(), "next_" + role), role);
    } else if (role == "gradient_snapshot") {
      input = relocate(training::named(gradient.outputs(), role), role);
    } else if (role == "gradient_snapshot_report") {
      input = training::json_input(
          role, ::kamerton::contracts::protocol::engine_protocol_contract_id,
          {gradient.report_bytes().begin(), gradient.report_bytes().end()});
    }
  }
  if (reset_producer) {
    fixture.inputs.push_back(training::named(inputs, "last_reset_event"));
  }
  return fixture;
}

[[nodiscard]] std::string after_count(const runner::ExecutionResult &result) {
  return surgery::after_evidence_field(result, "update_count");
}

void apply_gradient_inputs(support::ApplyFixture &fixture,
                           const runner::ExecutionResult &gradient) {
  for (auto &input : fixture.inputs) {
    if (input.reference().name() == "gradient_snapshot") {
      input = relocate(training::named(gradient.outputs(), "gradient_snapshot"),
                       "gradient_snapshot");
    } else if (input.reference().name() == "gradient_snapshot_report") {
      input = training::json_input(
          "gradient_snapshot_report",
          ::kamerton::contracts::protocol::engine_protocol_contract_id,
          training::copy_bytes(gradient.report_bytes()));
    }
  }
}

[[nodiscard]] runner::ExecutionResult
run_single_reset(const training::TrainingCase &row) {
  const std::array selected{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 1U}};
  const auto source =
      reset::reset_fixture(row, reset::selection_json(selected));
  return run(
      ::kamerton::contracts::protocol::parse_request(
          runner::test_support::bytes(reset::reset_request(source, true))),
      source.inputs);
}

TEST_CASE("Should complete a later generation ordinary backward and apply "
          "chain when a later generation consumes ordinary backward output") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const bool bf16 : {true}) {
    CAPTURE(bf16);
    auto fixture = support::initial_fixture({.bf16 = bf16,
                                             .loss = "mean_squared_error",
                                             .optimizer = "adamw32",
                                             .width = 16U});
    const auto initial_result =
        // When: run exercises the stated case inputs.
        run(support::request_for(fixture), fixture.inputs);
    fixture = continue_fixture(std::move(fixture), initial_result, false);
    const auto second = run(support::request_for(fixture), fixture.inputs);
    // Then: the checks verify complete a later generation ordinary backward and
    // apply chain.
    CHECK(after_count(initial_result) == "1");
    CHECK(after_count(second) == "2");
  }
}

TEST_CASE("Should require generation authority even when every ordinary update "
          "cohort is frozen") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  const auto configuration =
      native::admit_payload(training::configuration_json(row, true));
  const std::string freeze =
      support::frozen_all_cohorts_json(configuration.model_configuration());
  auto fixture = support::initial_fixture(row, freeze);
  const auto initial_result =
      // When: run exercises the stated case inputs.
      run(support::request_for(fixture), fixture.inputs);
  // Then: the checks verify require generation authority even.
  CHECK(std::ranges::equal(
      training::named(initial_result.outputs(), "next_parameters").bytes(),
      training::named(fixture.inputs, "parameters").bytes()));
  fixture = continue_fixture(std::move(fixture), initial_result, false);
  const auto second = run(support::request_for(fixture), fixture.inputs);
  CHECK(after_count(second) == "2");
  auto inputs = backward_inputs(fixture, initial_result, false);
  inputs.pop_back(); // A bare graph remains legal but cannot invent the later
                     // generation.
  const auto bare = run(backward_request(fixture, inputs), inputs);
  apply_gradient_inputs(fixture, bare);
  const auto rejected =
      runner::execute_request(support::request_for(fixture), fixture.inputs);
  CHECK(rejected.exit_code() == 2U);
  CHECK(rejected.outputs().empty());
}

TEST_CASE(
    "Should preserve historical reset authority across two ordinary apply "
    "generations when two apply generations retain an earlier reset record") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  auto fixture = support::initial_fixture(row);
  const std::array selected{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 1U}};
  const auto reset_fixture =
      reset::reset_fixture(row, reset::selection_json(selected));
  CHECK(reset_fixture.configuration != fixture.configuration);
  const auto reset_result =
      // When: run exercises the stated case inputs.
      run(::kamerton::contracts::protocol::parse_request(
              runner::test_support::bytes(
                  reset::reset_request(reset_fixture, row.bf16))),
          reset_fixture.inputs);
  fixture = continue_fixture(std::move(fixture), reset_result, true);
  const auto initial_result =
      run(support::request_for(fixture), fixture.inputs);
  fixture = continue_fixture(std::move(fixture), initial_result, false);
  const auto second = run(support::request_for(fixture), fixture.inputs);
  // Then: the checks verify preserve historical reset authority across two
  // ordinary apply generations.
  CHECK(after_count(initial_result) == "1");
  CHECK(after_count(second) == "2");
  CHECK(std::ranges::equal(
      training::named(initial_result.outputs(), "next_neuron_reset_ledger")
          .bytes(),
      training::named(second.outputs(), "next_neuron_reset_ledger").bytes()));
}

TEST_CASE("Should refuse malformed or stale parameter producer authority "
          "before ordinary backward when parameter producer authority is "
          "malformed or stale") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto fixture = support::initial_fixture({.bf16 = true,
                                                 .loss = "mean_squared_error",
                                                 .optimizer = "adamw32",
                                                 .width = 16U});
  const auto initial_result =
      // When: run exercises the stated case inputs.
      run(support::request_for(fixture), fixture.inputs);
  for (const auto field :
       {"parameter_generation_id", "update_count", "parameters"}) {
    auto inputs = backward_inputs(fixture, initial_result, false);
    auto report = detail::parse_protocol_json(initial_result.report_bytes());
    auto &after =
        surgery::member(surgery::member(surgery::member(report, "provenance"),
                                        "update_evidence"),
                        "after");
    if (std::string_view(field) == "parameters") {
      surgery::member(surgery::member(after, field),
                      "sha256") = {.storage = std::string(64U, '0')};
    } else {
      surgery::member(after, field) = {.storage = std::string("invalid")};
    }
    inputs.back() = training::json_input(
        "parameter_state_report",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        detail::canonicalize_protocol_json(report));
    const auto result =
        runner::execute_request(backward_request(fixture, inputs), inputs);
    // Then: the checks verify refuse malformed or stale parameter producer
    // authority before ordinary backward.
    CHECK(result.exit_code() ==
          (std::string_view(field) == "parameters" ? 2U : 4U));
    CHECK(result.outputs().empty());
  }
}

TEST_CASE("Should classify authenticated reset substitution as identity and "
          "malformed reset event as format before ordinary backward when reset "
          "producer authority is substituted or malformed") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  const auto fixture = support::initial_fixture(row);
  const auto producer = run_single_reset(row);
  for (const bool malformed : {false, true}) {
    auto inputs = backward_inputs(fixture, producer, true);
    auto event = detail::parse_protocol_json(inputs.back().bytes());
    surgery::member(event, "post_neuron_reset_generation_ledger_sha256") = {
        .storage = std::string(64U, '0')};
    inputs.back() = training::json_input(
        "last_reset_event", inputs.back().reference().contract_id(),
        malformed ? runner::test_support::bytes("{}")
                  : detail::canonicalize_protocol_json(event));
    // When: ordinary backward executes with a substituted or malformed reset
    // event.
    const auto result =
        runner::execute_request(backward_request(fixture, inputs), inputs);
    // Then: the checks verify classify authenticated reset substitution as
    // identity and malformed reset event as format before ordinary backward.
    CHECK(result.exit_code() == (malformed ? 4U : 2U));
    CHECK(result.outputs().empty());
    if (!malformed) {
      auto report = detail::parse_protocol_json(result.report_bytes());
      CHECK(std::get<std::string>(
                surgery::member(surgery::member(report, "error"), "message")
                    .storage) == "parameter producer content does not join its "
                                 "authenticated artifact");
    }
  }
}

[[nodiscard]] support::ApplyFixture
device_fixture(const training::TrainingCase &row) {
  auto fixture = support::initial_fixture(row);
  const auto source = training::training_fixture(row);
  const std::array inputs{training::named(source.inputs, "parameters"),
                          training::named(source.inputs, "input"),
                          training::named(source.inputs, "target")};
  const auto gradient = run(backward_request(fixture, inputs), inputs);
  apply_gradient_inputs(fixture, gradient);
  return fixture;
}

[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest
device_apply_request(const support::ApplyFixture &fixture) {
  return configured_request(
      native::text(support::request_for(fixture).canonical_json()),
      fixture.configuration);
}

TEST_CASE("Should complete ordinary HIP backward and apply with resident AdamW "
          "and threshold q8 when resident HIP gradients feed AdamW32 or "
          "threshold-q8 apply") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    const training::TrainingCase row{.bf16 = true,
                                     .loss = "mean_squared_error",
                                     .optimizer = optimizer,
                                     .width = 64U};
    auto fixture = device_fixture(row);
    const auto initial_result =
        // When: run exercises the stated case inputs.
        run(device_apply_request(fixture), fixture.inputs);
    const auto source = training::training_fixture(row);
    const auto composed =
        run(::kamerton::contracts::protocol::parse_request(
                runner::test_support::bytes(graph::on_device(
                    training::train_step_request(source, true)))),
            source.inputs);
    // Then: the checks verify complete ordinary HIP backward and apply with
    // resident AdamW and threshold q8.
    REQUIRE(composed.exit_code() == 0U);
    for (const auto &output : initial_result.outputs()) {
      CHECK(std::ranges::equal(
          output.bytes(),
          training::named(composed.outputs(), output.reference().name())
              .bytes()));
    }
    fixture = continue_fixture(std::move(fixture), initial_result, false);
    const auto second = run(device_apply_request(fixture), fixture.inputs);
    CHECK(after_count(second) == "2");
    const auto reset_result = run_single_reset(row);
    fixture = continue_fixture(std::move(fixture), reset_result, true);
    const auto post_reset = run(device_apply_request(fixture), fixture.inputs);
    CHECK(after_count(post_reset) == "1");
  }
}

} // namespace

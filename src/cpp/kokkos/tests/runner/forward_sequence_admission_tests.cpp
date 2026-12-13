#include "doctest/doctest.h"

#include "../../../test/forward_sequence_test_support.hpp"
#include "../../../test/protocol_json_test_support.hpp"
#include "../../source/runner/graph/graph_request.hpp"
#include "kamerton/kokkos/runner/dispatch.hpp"
#include "kamerton/kokkos/runner/process.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "process_fixture_support.hpp"

namespace {
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace runner = kamerton::kokkos::runner;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;

wire::JsonValue sequence_configuration() {
  auto configured = fixture::current_configuration(
      fixture::configuration::NumericDataType::fp32,
      fixture::configuration::OptimizerVariant::adamw32, false);
  fixture::replace(configured, "optimizer_configuration", {.storage = nullptr});
  fixture::replace(configured, "workload_configuration",
                   fixture::json(R"({"batch_size":1,"loss_identity":null})"));
  return configured;
}

void set_sequence_inputs(
    wire::JsonValue &document,
    std::span<const kamerton::artifacts::ArtifactPayload> inputs) {
  wire::JsonValue::Array rows;
  for (const auto &input : inputs) {
    const auto &reference = input.reference();
    rows.push_back(protocol::artifact_reference_json(
        {reference.name(), reference.contract_id(), reference.media_type(),
         "inputs/" + reference.name(), reference.byte_count(),
         reference.sha256()}));
  }
  fixture::replace(document, "inputs", {.storage = std::move(rows)});
}

wire::JsonValue sequence_document(const wire::JsonValue &configured,
                                  std::span<const std::byte> control) {
  auto document = fixture::json(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"sequence_admission","requested_execution":{},"verb":"forward"})");
  fixture::replace(document, "configuration", configured);
  fixture::replace(
      document, "requested_execution",
      fixture::execution(fixture::configuration::NumericDataType::fp32));
  const auto payload = fixture::payload("forward_sequence_control",
                                        {control.begin(), control.end()});
  const std::array inputs{fixture::scalar("parameters", 1.0F), payload,
                          fixture::scalar("step_00000000_input", 0.25F),
                          fixture::scalar("step_00000001_input", -0.5F)};
  set_sequence_inputs(document, inputs);
  fixture::replace(
      document, "expected_outputs",
      fixture::json(
          R"([{"contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"output","path":"outputs/output.tpk"}])"));
  return document;
}

constexpr std::string_view valid_control =
    R"({"forward_count":3,"schema":"kamerton.forward-sequence-control/v1"})";

TEST_CASE("Should refuse non-inference sequence configuration when ordinary "
          "admission sees incompatible work") {
  // Given: independent verb, optimizer, loss and output mutations of a valid
  // sequence.
  for (const std::string mutation : {"verb", "optimizer", "loss", "outputs"}) {
    CAPTURE(mutation);
    auto configured = sequence_configuration();
    auto document =
        sequence_document(configured, std::as_bytes(std::span(valid_control)));
    if (mutation == "verb") {
      fixture::replace(document, "verb",
                       {.storage = std::string("dump-activations")});
    } else if (mutation == "optimizer") {
      const auto training = fixture::current_configuration(
          fixture::configuration::NumericDataType::fp32,
          fixture::configuration::OptimizerVariant::adamw32, true);
      fixture::replace(
          configured, "optimizer_configuration",
          wire::required(wire::require_object(training, "training"),
                         "optimizer_configuration", "training"));
    } else if (mutation == "loss") {
      fixture::replace(
          configured, "workload_configuration",
          fixture::json(
              R"({"batch_size":1,"loss_identity":"mean_squared_error"})"));
    } else {
      fixture::replace(document, "expected_outputs", fixture::json("[]"));
    }
    fixture::replace(document, "configuration", configured);
    const auto request =
        protocol::parse_request(wire::canonicalize_protocol_json(document));
    const auto admitted = runner::admit_configuration(request);
    // When: the typed runner guard validates the mutated sequence.
    // Then: it rejects each row before device work.
    CHECK_THROWS_AS(
        runner::detail::validate_forward_sequence(request, admitted),
        runner::RunnerError);
    try {
      runner::detail::validate_forward_sequence(request, admitted);
    } catch (const runner::RunnerError &error) {
      CHECK(error.code() == runner::RunnerErrorCode::invalid_operation_shape);
    }
  }
}

TEST_CASE("Should classify authentic malformed control as usage when tensor "
          "files and the Kokkos context are absent") {
  // Given: authentic control contents, deliberately missing every tensor file.
  const std::array<std::string_view, 5U> controls{
      R"({"forward_count":2,"forward_count":3,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":02,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":9007199254740992,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"extra":0,"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"})",
      "\xEF\xBB\xBF{\"forward_count\":2}"};
  REQUIRE_FALSE(Kokkos::is_initialized());
  for (const auto control : controls) {
    CAPTURE(control);
    const auto bytes = std::as_bytes(std::span(control));
    const auto document = sequence_document(sequence_configuration(), bytes);
    const auto directory = fixture::process::case_directory("control-pre-read");
    std::filesystem::create_directory(directory / "inputs");
    fixture::process::write_fixture(
        directory / "inputs/forward_sequence_control", bytes);
    fixture::process::write_fixture(directory / "request.json",
                                    wire::canonicalize_protocol_json(document));
    const auto request_path = (directory / "request.json").string();
    const auto report_path = (directory / "outputs/report.json").string();
    const std::array<std::string_view, 5U> arguments{
        "forward", "--request", request_path, "--report", report_path};
    // When: the real process entry performs file admission, not a reconstructed
    // parser.
    CHECK(runner::run_process("kamerton-engine-cpp_kokkos", arguments) == 2);
    const auto report =
        wire::parse_protocol_json(kamerton::artifacts::read_bounded_file(
            report_path, fixture::maximum_fixture_bytes));
    const auto &root = wire::require_object(report, "report");
    const auto &error =
        kamerton::test::required_object(root, "error", "report");
    // Then: content fails before missing tensor I/O or runtime initialization.
    CHECK(wire::require_string(wire::required(error, "reason_code", "error"),
                               "reason") == "invalid_protocol_record");
    CHECK(kamerton::test::required_array(root, "outputs", "report").empty());
    CHECK_FALSE(Kokkos::is_initialized());
  }
}

TEST_CASE("Should publish an actual Kokkos forward prefix when the session "
          "maximum is unbounded") {
  // Given: a two-step forward sequence paired with a session-maximum control.
  auto configured = sequence_configuration();
  auto initialization = configured;
  fixture::replace(initialization, "workload_configuration",
                   {.storage = nullptr});
  const std::array<std::string_view, 2U> init_outputs{"initial_parameters",
                                                      "initialization_record"};
  const auto initial = fixture::run(
      "init", initialization,
      {fixture::control("initialization_input",
                        R"({"parameter_seed":"0x0000000000000123"})")},
      init_outputs);
  const auto parameters = fixture::renamed(
      fixture::output(initial, "initial_parameters"), "parameters");
  const std::array<std::string_view, 1U> outputs{"output"};
  const auto expected =
      fixture::run("forward", configured,
                   {parameters, fixture::scalar("input", 0.25F)}, outputs);
  const auto control = fixture::control(
      "forward_sequence_control",
      R"({"forward_count":2147483647,"schema":"kamerton.forward-sequence-control/v1"})");
  const std::array inputs{parameters, control,
                          fixture::scalar("step_00000000_input", 0.25F),
                          fixture::scalar("step_00000001_input", -0.5F)};
  auto document = sequence_document(configured, control.bytes());
  set_sequence_inputs(document, inputs);
  const auto request =
      protocol::parse_request(wire::canonicalize_protocol_json(document));
  std::vector<kamerton::artifacts::ArtifactPayload> bound_inputs;
  for (std::size_t index = 0U; index < inputs.size(); ++index) {
    bound_inputs.emplace_back(
        request.inputs()[index],
        std::vector<std::byte>(inputs[index].bytes().begin(),
                               inputs[index].bytes().end()));
  }
  const auto admitted = runner::admit_configuration(request);
  const Kokkos::ScopeGuard runtime;
  // Construction retains K inputs and weights, never maximum-sized work
  // storage.
  const auto prepared = runner::detail::prepare_forward_sequence(
      request, admitted, bound_inputs,
      protocol::ForwardSequenceMode::session_maximum);
  // When: a single-step prefix executes under the unbounded session limit.
  const auto result =
      kamerton::test::run_single_step_prefix_session<runner::RunnerError>(
          *prepared, 2147483647U);
  // Then: the first step output matches reference forward and extra steps fail.
  CHECK(result.exit_code() == 0U);
  REQUIRE(result.outputs().size() == 1U);
  CHECK(std::ranges::equal(result.outputs().front().bytes(),
                           fixture::output(expected, "output").bytes()));
  CHECK_THROWS_AS(prepared->run(1U), runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(prepared->finish_completed_prefix()),
                  runner::RunnerError);
  const auto overrun = runner::detail::prepare_forward_sequence(
      request, admitted, bound_inputs,
      protocol::ForwardSequenceMode::session_maximum);
  overrun->run(1U);
  CHECK_THROWS_AS(overrun->run(2147483647U), runner::RunnerError);
  CHECK_THROWS_AS(static_cast<void>(overrun->finish_completed_prefix()),
                  runner::RunnerError);
}
} // namespace

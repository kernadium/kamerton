#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../../source/runner/runner_internal.hpp"
#include "../engine/engine_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/initialization.hpp"
#include "runner_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace config = kamerton::configuration;
namespace support = runner::test_support;
namespace engine_support = kamerton::hip::engine::test_support;

constexpr std::string_view seed_text =
    R"({"parameter_seed":"0x0000000000000007"})";

[[nodiscard]] std::string initialization_configuration(bool training) {
  return "{\"contract_id\":\"kamerton:configuration:1.0\",\"execution_"
         "configuration\":" +
         support::execution_json() +
         R"(,"model_configuration":{"block_count":1,"input_width":1,"intermediate_width":1,"model_width":1,"output_bias":true,"output_width":1,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":)" +
         (training ? std::string(engine_support::current_optimizer_payload)
                   : "null") +
         ",\"workload_configuration\":null}";
}

TEST_CASE("Should refuse ordinary initialization when its injected capacity is "
          "too small") {
  // Given: the real ordinary producer and its null init workload.
  const auto admitted =
      engine_support::admit_payload(initialization_configuration(false));
  // When: initialization would create state/carrier copies beyond one byte.
  try {
    static_cast<void>(runner::create_initialization_artifacts(
        admitted, engine_support::initialization(0U), "outputs/parameters",
        std::nullopt,
        kamerton::hip::engine::capacity::MaterializationLimit{
            1U, "TEST_ONLY:ordinary"}));
    FAIL("ordinary initialization must refuse before copies");
  } catch (const kamerton::hip::engine::EngineError &error) {
    // Then: it reaches the production guard before initializing parameters.
    CHECK(error.code() ==
          kamerton::hip::engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what()).contains("TEST_ONLY:ordinary"));
  }
}

[[nodiscard]] std::string declaration(std::string_view name,
                                      std::string_view contract, bool tensor) {
  return "{\"name\":\"" + std::string(name) + "\",\"contract_id\":\"" +
         std::string(contract) + "\",\"media_type\":\"" +
         (tensor ? "application/vnd.kamerton.tensorpack.v1"
                 : "application/json") +
         "\",\"path\":\"outputs/" + std::string(name) + "\"}";
}

[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest
initialization_request(bool training, std::string_view seed = seed_text) {
  const auto seed_bytes = support::bytes(seed);
  const ::kamerton::contracts::protocol::ArtifactReference input(
      "initialization_input",
      std::string(::kamerton::contracts::protocol::engine_protocol_contract_id),
      "application/json", "seed.json", std::to_string(seed_bytes.size()),
      kamerton::cryptography::sha256_hex(seed_bytes));
  std::string outputs =
      "[" + declaration("initial_parameters", "kamerton:tensorpack:1.0", true) +
      "," +
      declaration("initialization_record", "kamerton:initialization:1.0",
                  false);
  if (training) {
    outputs += "," +
               declaration("initial_optimizer_state_tensorpack",
                           "kamerton:tensorpack:1.0", true) +
               "," +
               declaration("initial_neuron_reset_ledger",
                           "kamerton:optimizer_state:1.0", false) +
               "," +
               declaration("initial_optimizer_state",
                           "kamerton:optimizer_state:1.0", false);
  }
  outputs += "]";
  auto request = support::request_json("init", false, false,
                                       initialization_configuration(training));
  engine_support::replace_once(request, "\"inputs\":[]",
                               "\"inputs\":[" + support::artifact_json(input) +
                                   "]");
  engine_support::replace_once(request, "\"expected_outputs\":[]",
                               "\"expected_outputs\":" + outputs);
  return ::kamerton::contracts::protocol::parse_request(
      support::bytes(request));
}

[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload &
find_output(const runner::ExecutionResult &result, std::string_view name) {
  const auto found =
      std::ranges::find_if(result.outputs(), [&](const auto &output) {
        return output.reference().name() == name;
      });
  if (found == result.outputs().end()) {
    throw std::runtime_error("required init output is absent");
  }
  return *found;
}

void check_failed_publication(
    const runner::ExecutionResult &result,
    const ::kamerton::artifacts::PublicationReceipt &receipt,
    std::uint8_t expected_exit) {
  CHECK(result.exit_code() == expected_exit);
  CHECK(result.outputs().empty());
  CHECK(receipt.artifacts().size() == 1U);
}

TEST_CASE("Should preserve protocol failure classes when runner I/O and "
          "admission errors reach reporting") {
  // Given: the same typed runner errors used by execute_request's catch owner.
  struct ErrorRow final {
    runner::RunnerErrorCode code;
    std::uint8_t exit;
  };
  constexpr std::array rows{
      ErrorRow{.code = runner::RunnerErrorCode::output_set_mismatch,
               .exit = 1U},
      ErrorRow{.code = runner::RunnerErrorCode::output_commit_failed,
               .exit = 4U},
      ErrorRow{.code = runner::RunnerErrorCode::invalid_json_format,
               .exit = 4U},
      ErrorRow{.code = runner::RunnerErrorCode::invalid_operation_shape,
               .exit = 2U},
      ErrorRow{.code = runner::RunnerErrorCode::invalid_artifact, .exit = 2U}};
  const auto request = initialization_request(false);
  for (const auto &row : rows) {
    CAPTURE(runner::identifier(row.code));
    // When: the actual ordinary error classifier supplies the report exit.
    const auto code = runner::detail::runner_error_exit_code(row.code);
    CHECK(code == row.exit);
    const auto result = runner::failure_result(
        request, {.exit_code = code,
                  .reason_code = std::string(runner::identifier(row.code)),
                  .message = "Retained error-classification regression.",
                  .reached_route = std::nullopt});
    support::MemoryWriter writer;
    const ::kamerton::artifacts::PublicationPlan plan(
        request, {.request_directory = "/runner-error",
                  .report_destination = "/runner-error/outputs/report.json"});
    const auto receipt = runner::publish_artifacts(plan, result, writer);
    // Then: the existing publication owner accepts precisely a failure report,
    // without any init/numerical artifact; filesystem failures are never usage.
    check_failed_publication(result, receipt, row.exit);
  }
}

TEST_CASE("Should publish ordinary initialization parity when graph and "
          "training requests execute") {
  // Given: exact ordinary request inputs, never golden execution authority.
  for (const bool training : {false, true}) {
    CAPTURE(training);
    const auto request = initialization_request(training);
    const std::array inputs{::kamerton::artifacts::ArtifactPayload(
        request.inputs().front(), support::bytes(seed_text))};
    const auto configuration =
        engine_support::admit_payload(initialization_configuration(training));
    const auto seed = config::parse_initialization_input(
        inputs.front().bytes(), inputs.front().bytes().size(),
        inputs.front().reference().sha256());
    const auto native = runner::create_initialization_artifacts(
        configuration, seed, "outputs/initial_parameters",
        training ? std::optional<std::string>(
                       "outputs/initial_optimizer_state_tensorpack")
                 : std::nullopt);
    // When: the real request executor produces one complete branch and
    // publication authenticates its report.
    const auto result = runner::execute_request(request, inputs);
    support::MemoryWriter writer;
    const ::kamerton::artifacts::PublicationPlan plan(
        request, {.request_directory = "/ordinary-init",
                  .report_destination = "/ordinary-init/outputs/report.json"});
    const auto receipt = runner::publish_artifacts(plan, result, writer);
    // Then: published bytes match the same native path, with no invented
    // optimizer artifacts.
    engine_support::expect(result.exit_code() == 0U, "ordinary init failed");
    engine_support::expect(result.outputs().size() == (training ? 5U : 2U),
                           "ordinary init branch output count differs");
    engine_support::expect(receipt.artifacts().size() ==
                               result.outputs().size() + 1U,
                           "ordinary init publication count differs");
    engine_support::expect(
        std::ranges::equal(find_output(result, "initial_parameters").bytes(),
                           native.parameters.bytes()),
        "request/native parameters differ");
    engine_support::expect(
        std::ranges::equal(find_output(result, "initialization_record").bytes(),
                           native.initialization_record.canonical_bytes()),
        "request/native initialization lineage differs");
    if (native.optimizer_state.has_value()) {
      const auto &state = native.optimizer_state->payloads();
      engine_support::expect(
          std::ranges::equal(
              find_output(result, "initial_optimizer_state").bytes(),
              state.descriptor_bytes()),
          "request/native descriptor differs");
      engine_support::expect(
          std::ranges::equal(
              find_output(result, "initial_optimizer_state_tensorpack").bytes(),
              state.state_tensorpack_bytes()),
          "request/native optimizer TensorPack differs");
      engine_support::expect(
          std::ranges::equal(
              find_output(result, "initial_neuron_reset_ledger").bytes(),
              state.neuron_reset_generation_ledger_bytes()),
          "request/native root ledger differs");
    }
  }
}

TEST_CASE("Should expose no init outputs when seed encoding or input inventory "
          "is invalid") {
  // Given: authenticated malformed/noncanonical seed payloads and a missing
  // payload.
  const std::array<std::string_view, 3U> seeds{
      R"({"parameter_seed":"0x0000000000000007"} )", "{",
      R"({"parameter_seed":"0xFFFFFFFFFFFFFFFF"})"};
  // When: runner::execute_request exercises the stated case inputs.
  for (std::size_t row = 0U; row < seeds.size(); ++row) {
    CAPTURE(row);
    const auto request = initialization_request(false, seeds[row]);
    const std::array inputs{::kamerton::artifacts::ArtifactPayload(
        request.inputs().front(), support::bytes(seeds[row]))};
    const auto result = runner::execute_request(request, inputs);
    engine_support::expect(result.exit_code() == (row == 2U ? 2U : 4U),
                           "invalid seed failure classification differs");
    engine_support::expect(result.outputs().empty(),
                           "invalid seed exposed ordinary output");
  }
  const auto absent =
      runner::execute_request(initialization_request(false), {});
  // Then: exact JSON encoding refuses as format; invalid semantic seed
  // refuses as usage.
  CHECK(absent.exit_code() == 2U);
  CHECK(absent.outputs().empty());
}

TEST_CASE("Should report reached route failure when an admitted executable "
          "operation is unfinished") {
  // Given: the current ordinary selftest route, without a fabricated capability
  // predicate.
  const auto request = support::valid_request("selftest");
  // When: ordinary dispatch reaches an unimplemented process body.
  const auto result = runner::execute_request(request, {});
  support::MemoryWriter writer;
  const ::kamerton::artifacts::PublicationPlan plan(
      request, {.request_directory = "/ordinary-forward",
                .report_destination = "/ordinary-forward/outputs/report.json"});
  const auto receipt = runner::publish_artifacts(plan, result, writer);
  // Then: the current failed report is publishable, with no ordinary output or
  // capability pass.
  CHECK(result.exit_code() == 1U);
  CHECK(result.outputs().empty());
  CHECK(receipt.artifacts().size() == 1U);
  const auto report = engine_support::text(result.report_bytes());
  CHECK(report.find("\"reason_code\":\"operation_not_implemented\"") !=
        std::string::npos);
  CHECK(report.find("\"reached_route\":\"cpp_hip.selftest\"") !=
        std::string::npos);
}

TEST_CASE("Should reject unsupported dump verbs when ordinary requests are "
          "dispatched") {
  // Given: unsupported dump verb names.
  for (const auto *const verb : {"dump-weights", "dump-gradients"}) {
    CAPTURE(verb);
    // When: runner::execute_request exercises the stated case inputs.
    const auto result =
        runner::execute_request(support::valid_request(verb), {});
    // Then: no compatibility route silently executes.
    CHECK(result.exit_code() == 2U);
    CHECK(result.outputs().empty());
  }
}

} // namespace

#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/runner/ordinary_session_process.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "train_step_test_support.hpp"
#include "train_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace json = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace training = runner::train_step_test_support;
namespace train = runner::train_test_support;
namespace surgery = runner::report_surgery;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 8U};

TEST_CASE("Should refuse training copies when the injected capacity precedes "
          "state decoding") {
  // Given: the actual ordinary training capacity owner and a bounded shape.
  const auto configuration =
      native::admit_payload(training::configuration_json(base_row, true));
  const kamerton::hip::engine::capacity::MaterializationLimit limit{
      1U, "TEST_ONLY:training"};
  // When: host admission is required before any decoded primary/moment copies.
  try {
    json::require_training_host_materialization(configuration, limit);
    FAIL("known training copies must refuse");
  } catch (const kamerton::hip::engine::EngineError &error) {
    // Then: native capacity refusal preserves its typed allocation reason.
    CHECK(error.code() ==
          kamerton::hip::engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what()).contains("TEST_ONLY:training"));
  }
}

/** One refused train invocation prepared on disk. */
using PreparedTrain = surgery::PreparedProcessRequest;

[[nodiscard]] PreparedTrain prepared(const train::TrainFixture &fixture) {
  auto inputs = train::request_inputs(fixture);
  auto request = train::train_request(fixture, base_row.bf16, inputs);
  return {.inputs = std::move(inputs), .request = std::move(request)};
}

void rename_step(train::TrainFixture &fixture, std::size_t index,
                 const std::string &name) {
  auto &input = fixture.steps.at(index);
  input = process::tensor_input(name, training::copy_bytes(input.bytes()));
}

[[nodiscard]] PreparedTrain empty_sequence() {
  return prepared(train::train_fixture(base_row, 0U));
}

[[nodiscard]] PreparedTrain ordinal_gap() {
  auto fixture = train::train_fixture(base_row, 2U);
  rename_step(fixture, 2U, train::step_role(2U, "input"));
  rename_step(fixture, 3U, train::step_role(2U, "target"));
  return prepared(fixture);
}

[[nodiscard]] PreparedTrain incomplete_pair() {
  auto fixture = train::train_fixture(base_row, 1U);
  fixture.steps.pop_back();
  return prepared(fixture);
}

[[nodiscard]] PreparedTrain short_ordinal() {
  auto fixture = train::train_fixture(base_row, 1U);
  rename_step(fixture, 0U, "step_0000000_input");
  return prepared(fixture);
}

[[nodiscard]] PreparedTrain unknown_suffix() {
  auto fixture = train::train_fixture(base_row, 1U);
  rename_step(fixture, 1U, "step_00000000_label");
  return prepared(fixture);
}

[[nodiscard]] PreparedTrain
with_train_mutation(const surgery::RefusalMutator &mutate) {
  auto fixture = train::train_fixture(base_row, 1U);
  mutate(fixture.configuration, fixture.shared);
  return prepared(fixture);
}

[[nodiscard]] PreparedTrain missing_freeze_selection() {
  return with_train_mutation([](auto &, auto &inputs) {
    process::erase_input(inputs, "freeze_selection");
  });
}

[[nodiscard]] PreparedTrain extra_output() {
  return surgery::with_extra_expected_output(
      prepared(train::train_fixture(base_row, 1U)),
      training::output_declaration("output", training::tensor_contract,
                                   training::tensor_media));
}

[[nodiscard]] PreparedTrain noncanonical_freeze() {
  return prepared(
      train::train_fixture(base_row, 1U, R"({"frozen_cohort_ordinals": []})"));
}

TEST_CASE("Should publish no training artifacts when train admission fails or "
          "an optional authority or route is unsupported") {
  // Given: one otherwise ordinary initial train with a single defect or
  // unsupported authority or route per case.
  constexpr surgery::RefusalTarget target{
      .case_prefix = "train-refusal",
      .verb = "train",
      .subject = "train",
      .artifact_description = "a training artifact",
      .require_empty_train_steps = true,
  };
  std::vector<surgery::ProcessRefusalCase> cases;
  surgery::append_refusal_group(
      cases, 2, "usage_or_configuration_error", "invalid_operation_shape",
      {
          {"empty_sequence", empty_sequence},
          {"ordinal_gap", ordinal_gap},
          {"incomplete_pair", incomplete_pair},
          {"short_ordinal", short_ordinal},
          {"unknown_suffix", unknown_suffix},
          {"missing_freeze_selection", missing_freeze_selection},
          {"extra_output", extra_output},
      });
  surgery::append_refusal_group(cases, 4, "io_or_format_error",
                                "invalid_json_format",
                                {{"noncanonical_freeze", noncanonical_freeze}});
  surgery::append_common_state_refusal_cases(
      cases, surgery::CommonStateRefusalAdapter{
                 .prepare = with_train_mutation,
                 .foreign_initialization_inputs = {},
                 .missing_message = "train fixture has no such input",
                 .reset_history_case_id = "last_reset_event_supplied",
             });
  // When: the ordinary executable admits each request.
  const auto executed = surgery::run_refusal_cases(target, cases);
  // Then: each publishes only the classified failure report.
  surgery::expect_refused_reports(target, executed);
}

void expect_narrow_width_process_refusal(std::string_view verb,
                                         std::string_view request_text) {
  const auto directory =
      process::case_directory("narrow-width-" + std::string(verb));
  std::filesystem::create_directory(directory / "outputs");
  process::write_fixture(directory / "request.json",
                         runner::test_support::bytes(request_text));
  // No tensor/state files exist on disk, proving refusal precedes file I/O.
  CHECK(process::run_executable(directory, verb) == 2);
  const auto report_bytes = kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", 65536U);
  const auto document = json::parse_protocol_json(report_bytes);
  const auto &report = json::require_object(document, "report");
  const auto &error =
      json::require_object(json::required(report, "error", "report"), "error");
  CHECK(json::require_string(json::required(report, "status", "report"),
                             "status") == "usage_or_configuration_error");
  CHECK(json::require_string(json::required(error, "reason_code", "error"),
                             "reason_code") == "invalid_operation_shape");
  const auto &message = json::require_string(
      json::required(error, "message", "error"), "message");
  CHECK(message.contains("hipBLASLt"));
  CHECK(message.contains(">= 8"));
  CHECK(json::require_array(json::required(report, "outputs", "report"),
                            "outputs")
            .empty());
  CHECK(
      std::distance(std::filesystem::directory_iterator(directory / "outputs"),
                    std::filesystem::directory_iterator{}) == 1);
}

void expect_narrow_width_validation_refusal(
    std::string_view request_text,
    void (*validate)(const kamerton::contracts::protocol::RunnerRequest &,
                     const kamerton::configuration::AdmittedConfiguration &)) {
  const auto parsed = kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(request_text));
  const auto admitted = json::admit_configuration(parsed);
  try {
    validate(parsed, admitted);
    FAIL("narrow width below 8 must refuse at admission");
  } catch (const runner::RunnerError &error) {
    CHECK(error.code() == runner::RunnerErrorCode::invalid_operation_shape);
    const std::string_view message(error.what());
    CHECK(message.contains("hipBLASLt"));
    CHECK(message.contains(">= 8"));
  }
}

TEST_CASE("Should refuse narrow models below width 8 at admission when "
          "backward or training requests validate") {
  // Given: width-4 requests for backward, train-step, and train plus single-
  // axis width-7 mutations for input_width, model_width, and
  // intermediate_width.
  const training::TrainingCase narrow_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 4U};
  const auto narrow_step_fixture = training::training_fixture(narrow_row);
  const auto narrow_step_req =
      training::train_step_request(narrow_step_fixture, true);
  const auto narrow_train_fixture = train::train_fixture(narrow_row, 1U);
  const auto narrow_train_inputs = train::request_inputs(narrow_train_fixture);
  const auto narrow_train_req =
      train::train_request(narrow_train_fixture, true, narrow_train_inputs);
  namespace graph = runner::graph_process_test_support;
  const auto bwd_inputs = graph::inputs_for(true, "mean_squared_error");
  std::string narrow_bwd_req = graph::as_backward(
      graph::request_json(true, "mean_squared_error", bwd_inputs),
      "mean_squared_error");
  native::replace_once(narrow_bwd_req, "\"input_width\":8",
                       "\"input_width\":4");

  // When: one-shot processes, session input admission, and direct validators
  // inspect each narrow-width request without tensor files on disk.
  // Then: every backward/training surface refuses pre-load and pre-READY with
  // exit 2 / invalid_operation_shape naming hipBLASLt and >= 8.
  expect_narrow_width_process_refusal("backward", narrow_bwd_req);
  expect_narrow_width_process_refusal("train-step", narrow_step_req);
  expect_narrow_width_process_refusal("train", narrow_train_req);

  // And: session input admission refuses narrow train before READY or file I/O.
  const auto parsed_narrow_train = kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(narrow_train_req));
  const auto empty_dir = process::case_directory("narrow-width-session-train");
  try {
    static_cast<void>(json::read_process_inputs(
        parsed_narrow_train, empty_dir, std::nullopt,
        kamerton::runner::TrainSchedule::fixed_session()));
    FAIL("session train input admission must refuse width below 8 pre-READY");
  } catch (const runner::RunnerError &error) {
    CHECK(error.code() == runner::RunnerErrorCode::invalid_operation_shape);
    CHECK(std::string_view(error.what()).contains(">= 8"));
  }

  // And: each individual axis below 8 refuses across backward and training,
  // while exact (8, 8, 8) is admitted.
  std::string width8_req = prepared(train::train_fixture(base_row, 1U)).request;
  native::replace_once(width8_req, "\"intermediate_width\":9",
                       "\"intermediate_width\":8");
  const auto parsed_width8 = kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(width8_req));
  CHECK_NOTHROW(json::validate_train_shape(
      parsed_width8, json::admit_configuration(parsed_width8),
      kamerton::runner::TrainInvocationMode::one_shot));
  std::string width8_step_req =
      training::train_step_request(training::training_fixture(base_row), true);
  native::replace_once(width8_step_req, "\"intermediate_width\":9",
                       "\"intermediate_width\":8");
  const auto parsed_width8_step = kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(width8_step_req));
  CHECK_NOTHROW(json::validate_train_step_request(
      parsed_width8_step, json::admit_configuration(parsed_width8_step)));
  for (const auto &[from, to] :
       std::array<std::pair<std::string_view, std::string_view>, 3U>{{
           {"\"input_width\":8", "\"input_width\":7"},
           {"\"model_width\":8", "\"model_width\":7"},
           {"\"intermediate_width\":8", "\"intermediate_width\":7"},
       }}) {
    std::string mutated = width8_req;
    native::replace_once(mutated, from, to);
    expect_narrow_width_validation_refusal(
        mutated, [](const auto &req, const auto &cfg) {
          json::validate_train_shape(
              req, cfg, kamerton::runner::TrainInvocationMode::one_shot);
        });
  }
  expect_narrow_width_validation_refusal(narrow_bwd_req,
                                         json::validate_backward_request);
  expect_narrow_width_validation_refusal(narrow_step_req,
                                         json::validate_train_step_request);
}

} // namespace

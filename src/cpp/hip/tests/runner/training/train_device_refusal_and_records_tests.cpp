#include "doctest/doctest.h"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/training/train_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../reset/reset_test_support.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "train_device_test_support.hpp"
#include "train_step_test_support.hpp"
#include "train_test_support.hpp"
#include "training_continuation_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace json = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace reset = runner::reset_test_support;
namespace training = runner::train_step_test_support;
namespace train = runner::train_test_support;
namespace continuation = runner::training_continuation_test_support;
namespace surgery = runner::report_surgery;
namespace tensorpack = kamerton::tensorpack;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 16U};
constexpr std::string_view one_coordinate =
    R"({"selected_coordinates":[{"block_number":"1","intermediate_index":"2"}]})";

[[nodiscard]] surgery::PreparedProcessRequest
prepared_train(const train::TrainFixture &fixture) {
  auto inputs = train::request_inputs(fixture);
  auto request = train::train_request(fixture, base_row.bf16, inputs);
  return {.inputs = std::move(inputs), .request = std::move(request)};
}

[[nodiscard]] surgery::PreparedProcessRequest
with_train_mutation(const surgery::RefusalMutator &mutate) {
  auto fixture = train::train_fixture(base_row, 1U);
  mutate(fixture.configuration, fixture.shared);
  return prepared_train(fixture);
}

[[nodiscard]] surgery::PreparedProcessRequest foreign_step_record_name() {
  // PROTOCOL-001 tensor_content: the step tensor is named input whatever the
  // role; a same-length foreign name keeps the file inside its byte bound.
  auto fixture = train::train_fixture(base_row, 1U);
  const auto values = train::step_input_values(base_row, 0U);
  const std::array records{
      process::record<float>("delta", values, {1U, base_row.width})};
  fixture.steps.front() = process::tensor_input(
      train::step_role(0U, "input"),
      tensorpack::write_tensor_pack(records, process::budget));
  return prepared_train(fixture);
}

TEST_CASE("Should refuse device training copies when the injected capacity "
          "precedes state decoding") {
  // Given: the actual device training capacity owner and a bounded shape.
  const auto configuration =
      native::admit_payload(training::configuration_json(base_row, true));
  const kamerton::hip::engine::capacity::MaterializationLimit limit{
      1U, "TEST_ONLY:training"};
  kamerton::hip::backend::HipDeviceExecutor executor;
  // When: device capacity admission is required before decoded state copies.
  // Then: native capacity refusal preserves its typed allocation error.
  CHECK_THROWS_AS(
      json::require_training_capacity(configuration, executor, limit),
      kamerton::hip::engine::EngineError);
}

TEST_CASE("Should publish no training artifacts when device train sees a "
          "foreign step record or continued state without report") {
  // Given: a single-step train fixture with a foreign step tensor name or a
  // device-produced continued state supplied without its producer report.
  constexpr surgery::RefusalTarget target{
      .case_prefix = "train-device-refusal",
      .verb = "train",
      .subject = "train",
      .artifact_description = "a training artifact",
      .require_empty_train_steps = true,
  };
  std::vector<surgery::ProcessRefusalCase> cases;
  surgery::append_refusal_group(
      cases, 2, "usage_or_configuration_error", "invalid_operation_shape",
      {{"foreign_step_record_name", foreign_step_record_name}});
  cases.push_back(surgery::continued_state_without_report_case(
      with_train_mutation,
      [] {
        auto fixture = train::train_fixture(base_row, 1U);
        const auto inputs = train::request_inputs(fixture);
        return process::run_process_case(
            "train", "train",
            train::train_request(fixture, base_row.bf16, inputs), inputs, 0,
            "first train of the continuation fixture failed");
      },
      "train fixture has no such input"));
  // When: the ordinary executable admits each device-backed refusal case.
  const auto executed = surgery::run_refusal_cases(target, cases);
  // Then: each publishes only the classified refusal report.
  surgery::expect_refused_reports(target, executed);
}

TEST_CASE("Should publish no state artifacts when reset or train-step receives "
          "continued state without a producer report") {
  // Given: device-produced continued states supplied to reset-neurons and
  // train-step without their authenticating producer report.
  constexpr surgery::RefusalTarget reset_target{"reset-device-refusal",
                                                "reset-neurons", "reset",
                                                "a state artifact or event"};
  const std::vector<surgery::ProcessRefusalCase> reset_cases{
      surgery::continued_state_without_report_case(
          [](const surgery::RefusalMutator &mutate) {
            auto fixture = reset::reset_fixture(base_row, one_coordinate);
            mutate(fixture.configuration, fixture.inputs);
            auto request = reset::reset_request(fixture, base_row.bf16);
            return surgery::PreparedProcessRequest{
                .inputs = std::move(fixture.inputs),
                .request = std::move(request)};
          },
          training::ordinary_train_step_producer(base_row),
          "reset fixture has no such input")};
  constexpr surgery::RefusalTarget step_target{"train-step-device-refusal",
                                               "train-step", "train-step",
                                               "a training artifact"};
  const std::vector<surgery::ProcessRefusalCase> step_cases{
      surgery::continued_state_without_report_case(
          [](const surgery::RefusalMutator &mutate) {
            auto fixture = training::training_fixture(base_row);
            mutate(fixture.configuration, fixture.inputs);
            auto request = training::train_step_request(fixture, base_row.bf16);
            return surgery::PreparedProcessRequest{
                .inputs = std::move(fixture.inputs),
                .request = std::move(request)};
          },
          training::ordinary_train_step_producer(base_row),
          "refusal fixture has no such input")};
  // When: the ordinary executable admits each continued-state refusal request.
  const auto reset_executed =
      surgery::run_refusal_cases(reset_target, reset_cases);
  const auto step_executed =
      surgery::run_refusal_cases(step_target, step_cases);
  // Then: both publish only the classified usage refusal report.
  surgery::expect_refused_reports(reset_target, reset_executed);
  surgery::expect_refused_reports(step_target, step_executed);
}

TEST_CASE("Should bind fresh per-step generations when GPU train repeats "
          "identical batches") {
  // Given: the exact same input/target twice, executed also as two ordinary
  // train-step transactions with authenticated state continuation.
  auto fixture = training::training_fixture(base_row);
  auto sequence = train::one_step_fixture(fixture);
  sequence.steps.push_back(continuation::relocate(
      sequence.steps[0U], train::step_role(1U, "input")));
  sequence.steps.push_back(continuation::relocate(
      sequence.steps[1U], train::step_role(1U, "target")));
  const auto inputs = train::request_inputs(sequence);
  // When: the private sequence and the persisted train-step chain execute.
  const auto trained =
      continuation::run(train::train_request(sequence, true, inputs), inputs);
  const auto initial_update = continuation::run(
      training::train_step_request(fixture, true), fixture.inputs);
  fixture = continuation::continued(std::move(fixture), initial_update);
  const auto resumed_update = continuation::run(
      training::train_step_request(fixture, true), fixture.inputs);
  // Then: every record joins the matching public step and its stored loss.
  const std::array results{&initial_update, &resumed_update};
  continuation::expect_step_records(trained, results);
}

} // namespace

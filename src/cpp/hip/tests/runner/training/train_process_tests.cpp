#include "doctest/doctest.h"

#include "../../../source/runner/application/application_internal.hpp"
#include "train_process_test_support.hpp"

using namespace kamerton::hip::runner::train_process_test_support;

namespace {

TEST_CASE("Should publish the train-step final state when a one-step train "
          "consumes the same state and content") {
  for (const training::TrainingCase &row :
       training::standard_training_cases()) {
    CAPTURE(row.bf16);
    CAPTURE(row.loss);
    CAPTURE(row.optimizer);
    // Given: one initial state and one input/target content identity, once as
    // train-step roles and once as step_00000000 roles.
    const auto base = training::training_fixture(row);
    const auto fixture = train::one_step_fixture(base);
    const auto step_directory = process::case_directory("train-step");
    training::retain(step_directory,
                     training::train_step_request(base, row.bf16), base.inputs);
    expect(process::run_executable(step_directory, "train-step") == 0,
           "reference train-step process failed");
    // When: a one-step train executes in its own process.
    const auto directory = run_train(row, fixture);
    // Then: the four final-state artifacts are the train-step's, byte for
    // byte (PROTOCOL-001 composition_case), and the step loss is the stored
    // binary32 loss of the train-step backward output.
    std::array<std::vector<std::byte>, 4U> reference;
    for (std::size_t index = 0U; index < final_state_roles.size(); ++index) {
      reference.at(index) = published(step_directory, final_state_roles[index]);
    }
    expect_final_state(directory, reference);
    const auto backward =
        process::output_pack(step_directory, "backward_output");
    const auto loss_record = std::ranges::find(backward.records(), "loss",
                                               &tensorpack::TensorRecord::name);
    expect(loss_record != backward.records().end() &&
               loss_record->payload().size() == 4U,
           "train-step backward output has no scalar loss");
    std::uint32_t loss_word = 0U;
    for (std::size_t byte = 0U; byte < 4U; ++byte) {
      loss_word |= std::to_integer<std::uint32_t>(loss_record->payload()[byte])
                   << (8U * byte);
    }
    const auto step_report = report_of(step_directory);
    const auto &step_evidence =
        member(member(step_report, "provenance"), "update_evidence");
    expect_train_report(
        directory, fixture,
        {.final_state = reference,
         .loss_bits = {loss_word},
         .generations = {text(member(member(step_evidence, "before"),
                                     "parameter_generation_id")),
                         text(member(member(step_evidence, "after"),
                                     "parameter_generation_id"))}});
  }
}

TEST_CASE("Should chain private state in ordinal order when a multi-step train "
          "lists its steps out of order") {
  struct ChainRow final {
    training::TrainingCase row;
    std::size_t steps{};
  };
  for (const ChainRow &chain :
       {ChainRow{.row = {.bf16 = true,
                         .loss = "mean_squared_error",
                         .optimizer = "adamw32",
                         .width = 16U},
                 .steps = 3U},
        ChainRow{.row = {.bf16 = true,
                         .loss = "softmax_cross_entropy",
                         .optimizer = "adamw32",
                         .width = 16U},
                 .steps = 3U},
        ChainRow{.row = {.bf16 = true,
                         .loss = "mean_squared_error",
                         .optimizer = "hybrid_blockwise_adamw8bit",
                         .width = 64U},
                 .steps = 2U}}) {
    const auto &row = chain.row;
    CAPTURE(row.bf16);
    CAPTURE(row.loss);
    CAPTURE(row.optimizer);
    // Given: distinct step pairs listed in reverse physical order, targets
    // before inputs.
    const auto fixture = train::train_fixture(row, chain.steps);
    std::vector<std::size_t> order;
    for (std::size_t index = fixture.steps.size(); index > 0U; --index) {
      order.push_back(index - 1U);
    }
    // When: the ordinary executable trains every step.
    const auto directory = run_train(row, fixture, order);
    // Then: each step consumed its predecessor's private state in ordinal
    // order, exactly as the native composition, and the reverse order is a
    // different trajectory, so the comparison discriminates ordering.
    const auto expected = native_train(row, fixture);
    expect_final_state(directory, expected.final_state);
    expect_train_report(directory, fixture, expected);
    expect(native_train(row, fixture, true).final_state.front() !=
               expected.final_state.front(),
           "step order does not change the trajectory of this fixture");
  }
}

struct TwoStepTrainCase final {
  training::TrainingCase row;
  train::TrainFixture fixture;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  ::kamerton::contracts::protocol::RunnerRequest request;
};

[[nodiscard]] TwoStepTrainCase two_step_train_case() {
  const training::TrainingCase row{.bf16 = true,
                                   .loss = "mean_squared_error",
                                   .optimizer = "adamw32",
                                   .width = 16U};
  auto fixture = train::train_fixture(row, 2U);
  auto inputs = train::request_inputs(fixture);
  auto request = parsed(fixture, row.bf16, inputs);
  return {.row = row,
          .fixture = std::move(fixture),
          .inputs = std::move(inputs),
          .request = std::move(request)};
}

TEST_CASE("Should publish byte-identical train results when the native and "
          "process routes execute one request") {
  // Given: one two-step train request and its authenticated inputs.
  const auto train_case = two_step_train_case();
  // When: the same request runs in process and through the executable.
  const auto result =
      runner::execute_request(train_case.request, train_case.inputs);
  const auto directory = run_train(train_case.row, train_case.fixture);
  // Then: the report and every output agree byte for byte (train binds no
  // producer identity).
  expect(result.exit_code() == 0U, "native train failed");
  surgery::expect_matches_published(result, directory, true);
}

TEST_CASE("Should reject a train report when its step records do not join "
          "the update evidence") {
  // Given: an authenticated two-step train result and one defect per row.
  const auto train_case = two_step_train_case();
  const auto &inputs = train_case.inputs;
  const auto &request = train_case.request;
  const auto valid = runner::completed_train_result(
      request, json::execute_train_request(
                   request, json::admit_configuration(request), inputs));
  const auto ordinary = runner::execute_request(request, inputs);
  CHECK(std::ranges::equal(valid.report_bytes(), ordinary.report_bytes()));
  expect(valid.exit_code() == 0U, "valid train fixture failed");
  json::authenticate_report(request, valid);
  auto incomplete = json::execute_train_request(
      request, json::admit_configuration(request), inputs);
  incomplete.train_steps.pop_back();
  // The composition boundary itself rejects incomplete private step records.
  support::expect_runner_error(
      [&] {
        try {
          static_cast<void>(
              runner::completed_train_result(request, std::move(incomplete)));
        } catch (const runner::RunnerError &error) {
          CHECK(json::runner_error_exit_code(error.code()) == 1U);
          throw;
        }
      },
      runner::RunnerErrorCode::output_set_mismatch);
  const std::array rows{
      ReaderRow{.case_id = "record_missing",
                .edit =
                    [](json::JsonValue &report) {
                      std::get<json::JsonValue::Array>(steps_of(report).storage)
                          .pop_back();
                    }},
      ReaderRow{
          .case_id = "ordinal_renumbered",
          .edit =
              [](json::JsonValue &report) {
                member(element(steps_of(report), 0U), "step_ordinal").storage =
                    std::string("00000001");
              }},
      ReaderRow{.case_id = "generation_chain_broken",
                .edit =
                    [](json::JsonValue &report) {
                      member(element(steps_of(report), 1U),
                             "incoming_parameter_generation_id")
                          .storage = std::string(64U, 'a');
                    }},
      ReaderRow{
          .case_id = "foreign_input_identity",
          .edit =
              [](json::JsonValue &report) {
                auto &record = element(steps_of(report), 0U);
                member(member(record, "input_artifact_identity"), "sha256")
                    .storage = text(member(
                    member(record, "target_artifact_identity"), "sha256"));
              }},
      ReaderRow{.case_id = "loss_as_text",
                .edit =
                    [](json::JsonValue &report) {
                      member(element(steps_of(report), 0U), "loss").storage =
                          std::string("0.5");
                    }},
      ReaderRow{.case_id = "extra_record_field",
                .edit =
                    [](json::JsonValue &report) {
                      auto &record = std::get<json::JsonObject>(
                          element(steps_of(report), 0U).storage);
                      record.names.emplace_back("update_evidence");
                      record.values.push_back({.storage = nullptr});
                    }},
      ReaderRow{.case_id = "update_count_off_by_one",
                .edit =
                    [](json::JsonValue &report) {
                      member(member(member(member(report, "provenance"),
                                           "update_evidence"),
                                    "after"),
                             "update_count")
                          .storage = std::string("3");
                    }},
      ReaderRow{.case_id = "private_snapshot_exposed",
                .edit = [](json::JsonValue &report) {
                  std::get<json::JsonValue::Array>(
                      member(member(report, "provenance"), "snapshots").storage)
                      .push_back({.storage = json::JsonObject{}});
                }}};
  for (const auto &reader_row : rows) {
    CAPTURE(reader_row.case_id);
    const auto result = surgery::edited(valid, reader_row.edit);
    // When: the cpp_hip report reader authenticates the edited report.
    // Then: it refuses the report as an output-set mismatch.
    support::expect_runner_error(
        [&] { json::authenticate_report(request, result); },
        runner::RunnerErrorCode::output_set_mismatch);
  }
}

} // namespace

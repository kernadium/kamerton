#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../runner_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "reset_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace process = runner::process_test_support;
namespace training = runner::train_step_test_support;
namespace reset = runner::reset_test_support;
namespace surgery = runner::report_surgery;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 2U};
constexpr std::string_view one_coordinate =
    R"({"selected_coordinates":[{"block_number":"1","intermediate_index":"2"}]})";

/** One refused reset invocation prepared on disk. */
using PreparedReset = surgery::PreparedProcessRequest;

[[nodiscard]] PreparedReset prepared(reset::ResetFixture fixture) {
  auto request = reset::reset_request(fixture, base_row.bf16);
  return {.inputs = std::move(fixture.inputs), .request = std::move(request)};
}

[[nodiscard]] PreparedReset with_selection(std::string_view selection) {
  return prepared(reset::reset_fixture(base_row, selection));
}

[[nodiscard]] PreparedReset
with_reset_mutation(const surgery::RefusalMutator &mutate) {
  auto fixture = reset::reset_fixture(base_row, one_coordinate);
  mutate(fixture.configuration, fixture.inputs);
  return prepared(std::move(fixture));
}

[[nodiscard]] PreparedReset batch_workload() {
  // A reset has no batch: NAMESPACE-001 null_rule forbids a workload.
  return with_reset_mutation([](std::string &configuration, auto &) {
    configuration = training::configuration_json(base_row, true);
  });
}

[[nodiscard]] PreparedReset missing_selection() {
  return with_reset_mutation([](auto &, auto &inputs) {
    process::erase_input(inputs, "reset_selection");
  });
}

[[nodiscard]] PreparedReset freeze_instead_of_selection() {
  return with_reset_mutation([](auto &, auto &inputs) {
    process::erase_input(inputs, "reset_selection");
    inputs.push_back(training::json_input(
        "freeze_selection",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        runner::test_support::bytes(training::empty_freeze)));
  });
}

[[nodiscard]] PreparedReset expected_event_supplied_as_output_only() {
  // The event is produced, never declared twice or supplied as an expectation.
  return surgery::with_extra_expected_output(
      prepared(reset::reset_fixture(base_row, one_coordinate)),
      training::output_declaration("output", training::tensor_contract,
                                   training::tensor_media));
}

TEST_CASE("Should publish no reset artifacts when reset admission fails or an "
          "optional authority or route is unsupported") {
  // Given: one otherwise ordinary initial-state reset with a single defect or
  // unsupported authority or route per case.
  constexpr surgery::RefusalTarget target{"reset-refusal", "reset-neurons",
                                          "reset", "a state artifact or event"};
  constexpr std::string_view usage = "usage_or_configuration_error";
  constexpr std::string_view shape = "invalid_operation_shape";
  std::vector<surgery::ProcessRefusalCase> cases;

  surgery::append_common_state_refusal_cases(
      cases,
      {
          with_reset_mutation,
          [] {
            return reset::reset_fixture(base_row, one_coordinate, 8U).inputs;
          },
          "reset fixture has no such input",
          "last_reset_event_supplied",
      });

  const auto append_selections =
      [&](int exit_code, std::string_view status, std::string_view reason,
          std::initializer_list<std::pair<std::string_view, std::string_view>>
              specs) {
        for (const auto &[case_id, selection] : specs) {
          cases.push_back(
              {.case_id = case_id,
               .prepare = [selection] { return with_selection(selection); },
               .exit_code = exit_code,
               .status = status,
               .reason = reason});
        }
      };

  append_selections(
      2, usage, shape,
      {
          {"empty_selection", R"({"selected_coordinates":[]})"},
          {"descending_selection",
           R"({"selected_coordinates":[{"block_number":"1","intermediate_index":"2"},{"block_number":"0","intermediate_index":"0"}]})"},
          {"duplicate_coordinate",
           R"({"selected_coordinates":[{"block_number":"0","intermediate_index":"1"},{"block_number":"0","intermediate_index":"1"}]})"},
          {"block_outside_model",
           R"({"selected_coordinates":[{"block_number":"2","intermediate_index":"0"}]})"},
          {"intermediate_outside_model",
           R"({"selected_coordinates":[{"block_number":"0","intermediate_index":"3"}]})"},
          {"noncanonical_decimal",
           R"({"selected_coordinates":[{"block_number":"01","intermediate_index":"2"}]})"},
      });
  append_selections(
      2, usage, "invalid_request_schema",
      {
          {"numeric_coordinate",
           R"({"selected_coordinates":[{"block_number":1,"intermediate_index":"2"}]})"},
          {"extra_coordinate_field",
           R"({"selected_coordinates":[{"block_number":"1","intermediate_index":"2","neuron_reset_generation":"1"}]})"},
      });
  append_selections(
      4, "io_or_format_error", "invalid_json_format",
      {{"noncanonical_selection_bytes",
        R"({"selected_coordinates": [{"block_number":"1","intermediate_index":"2"}]})"}});

  surgery::append_refusal_group(
      cases, 2, usage, shape,
      {
          {"batch_workload", batch_workload},
          {"missing_selection", missing_selection},
          {"freeze_instead_of_selection", freeze_instead_of_selection},
          {"extra_output", expected_event_supplied_as_output_only},
      });
  // When: the ordinary executable admits each request.
  const auto executed = surgery::run_refusal_cases(target, cases);
  // Then: each publishes only the classified failure report.
  surgery::expect_refused_reports(target, executed);
}

} // namespace

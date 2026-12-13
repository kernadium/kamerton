#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
#include "kamerton/artifacts/filesystem.hpp"
#include "train_step_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace process = runner::process_test_support;
namespace training = runner::train_step_test_support;
namespace surgery = runner::report_surgery;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 8U};

/** One refused train-step invocation prepared on disk. */
using PreparedRequest = surgery::PreparedProcessRequest;

[[nodiscard]] PreparedRequest prepared(training::TrainingFixture fixture) {
  auto request = training::train_step_request(fixture, base_row.bf16);
  return {.inputs = std::move(fixture.inputs), .request = std::move(request)};
}

[[nodiscard]] PreparedRequest unsorted_freeze() {
  return prepared(training::training_fixture(
      base_row, 7U, R"({"frozen_cohort_ordinals":["2","0"]})"));
}

[[nodiscard]] PreparedRequest freeze_beyond_plan() {
  // The width-8 plan has 2*8 + 2*(8+9) + 3 = 53 cohorts: 53 is outside it.
  return prepared(training::training_fixture(
      base_row, 7U, R"({"frozen_cohort_ordinals":["53"]})"));
}

[[nodiscard]] PreparedRequest noncanonical_freeze() {
  return prepared(training::training_fixture(
      base_row, 7U, R"({"frozen_cohort_ordinals": []})"));
}

[[nodiscard]] PreparedRequest
with_train_step_mutation(const surgery::RefusalMutator &mutate) {
  auto fixture = training::training_fixture(base_row);
  mutate(fixture.configuration, fixture.inputs);
  return prepared(std::move(fixture));
}

[[nodiscard]] PreparedRequest missing_freeze_selection() {
  return with_train_step_mutation([](auto &, auto &inputs) {
    process::erase_input(inputs, "freeze_selection");
  });
}

TEST_CASE("Should publish no training artifacts when train-step admission "
          "fails or an optional authority is unsupported") {
  // Given: one otherwise ordinary initial train-step with a single defect or
  // unsupported optional authority per case.
  constexpr surgery::RefusalTarget target{"train-step-refusal", "train-step",
                                          "train-step", "a training artifact"};
  std::vector<surgery::ProcessRefusalCase> cases;
  surgery::append_refusal_group(
      cases, 2, "usage_or_configuration_error", "invalid_operation_shape",
      {
          {"unsorted_freeze", unsorted_freeze},
          {"freeze_beyond_plan", freeze_beyond_plan},
          {"missing_freeze_selection", missing_freeze_selection},
      });
  surgery::append_refusal_group(cases, 4, "io_or_format_error",
                                "invalid_json_format",
                                {{"noncanonical_freeze", noncanonical_freeze}});
  surgery::append_common_state_refusal_cases(
      cases, {
                 with_train_step_mutation,
                 [] { return training::training_fixture(base_row, 8U).inputs; },
                 "refusal fixture has no such input",
                 "reset_history_requested",
             });
  // When: the ordinary executable admits each request.
  const auto executed = surgery::run_refusal_cases(target, cases);
  // Then: each publishes only the classified failure report.
  surgery::expect_refused_reports(target, executed);
}

} // namespace

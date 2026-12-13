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
#include "../apply_optimizer/apply_optimizer_test_support.hpp"
#include "../process_test_support.hpp"
#include "../reset/reset_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "train_step_test_support.hpp"
#include "train_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace json = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace training = runner::train_step_test_support;

struct ReadLimitCase final {
  std::string_view verb;
  std::string_view role;
};

constexpr std::array read_limit_cases{
    ReadLimitCase{"train-step", "parameters"},
    ReadLimitCase{"train-step", "optimizer_state_tensorpack"},
    ReadLimitCase{"train", "parameters"},
    ReadLimitCase{"train", "optimizer_state_tensorpack"},
    ReadLimitCase{"apply-optimizer", "parameters"},
    ReadLimitCase{"apply-optimizer", "optimizer_state_tensorpack"},
    ReadLimitCase{"apply-optimizer", "gradient_snapshot"},
    ReadLimitCase{"reset-neurons", "parameters"},
    ReadLimitCase{"reset-neurons", "optimizer_state_tensorpack"},
};

/** Read-path controls, not successful model execution. Tiny initial-state bytes
 * are deliberately foreign to the larger request. The invalid local selection
 * must refuse after every input read but before state adoption or GPU work. */
[[nodiscard]] training::TrainingFixture read_limit_fixture() {
  auto fixture =
      training::training_fixture({.bf16 = true,
                                  .loss = "mean_squared_error",
                                  .optimizer = "adamw32",
                                  .width = 8U},
                                 7U, R"({"frozen_cohort_ordinals":["1","0"]})");
  for (auto *configuration :
       {&fixture.configuration, &fixture.initial_configuration}) {
    native::replace_once(*configuration, "\"model_width\":8",
                         "\"model_width\":850");
    native::replace_once(*configuration, "\"intermediate_width\":9",
                         "\"intermediate_width\":851");
  }
  return fixture;
}

[[nodiscard]] std::string read_limit_request(training::TrainingFixture fixture,
                                             const ReadLimitCase &row) {
  if (row.verb == "train-step") {
    return training::train_step_request(fixture, true);
  }
  if (row.verb == "train") {
    runner::train_test_support::TrainFixture sequence{
        .initial_configuration = fixture.initial_configuration,
        .configuration = fixture.configuration,
        .shared = {},
        .steps = {}};
    for (auto &input : fixture.inputs) {
      const auto &role = input.reference().name();
      if (role == "input" || role == "target") {
        sequence.steps.push_back(process::tensor_input(
            runner::train_test_support::step_role(0U, role),
            training::copy_bytes(input.bytes())));
      } else {
        sequence.shared.push_back(std::move(input));
      }
    }
    const auto inputs = runner::train_test_support::request_inputs(sequence);
    return runner::train_test_support::train_request(sequence, true, inputs);
  }
  if (row.verb == "reset-neurons") {
    runner::reset_test_support::ResetFixture reset{
        .configuration = fixture.initial_configuration, .inputs = {}};
    for (auto &input : fixture.inputs) {
      const auto &role = input.reference().name();
      if (role != "input" && role != "target" && role != "freeze_selection") {
        reset.inputs.push_back(std::move(input));
      }
    }
    return runner::reset_test_support::reset_request(reset, true);
  }
  runner::apply_optimizer_test_support::ApplyFixture apply{
      .row = {.bf16 = true,
              .loss = "mean_squared_error",
              .optimizer = "adamw32",
              .width = 2U},
      .configuration = fixture.configuration,
      .inputs = {}};
  for (auto &input : fixture.inputs) {
    if (input.reference().name() != "input" &&
        input.reference().name() != "target") {
      apply.inputs.push_back(std::move(input));
    }
  }
  return native::text(runner::apply_optimizer_test_support::request_for(apply)
                          .canonical_json());
}

[[nodiscard]] std::string run_read_limit_case(const ReadLimitCase &row,
                                              bool over_budget) {
  auto fixture = read_limit_fixture();
  if (row.verb == "apply-optimizer") {
    fixture.inputs.push_back(
        process::tensor_input("gradient_snapshot", {std::byte{0U}}));
    fixture.inputs.push_back(training::json_input(
        "gradient_snapshot_report", "kamerton:engine_protocol:1.0",
        runner::test_support::bytes("{}")));
  } else if (row.verb == "reset-neurons") {
    fixture.inputs.push_back(training::json_input(
        "reset_selection", "kamerton:engine_protocol:1.0",
        runner::test_support::bytes(R"({"selected_coordinates":[]})")));
  }
  const auto configuration = native::admit_payload(fixture.configuration);
  const auto bound =
      row.role == "optimizer_state_tensorpack"
          ? kamerton::hip::optimizer::maximum_state_tensorpack_bytes(
                configuration)
          : kamerton::hip::engine::maximum_parameter_state_bytes(
                configuration.model_configuration());
  constexpr std::uint64_t above_old_limit = 16U * 1024U * 1024U + 1U;
  REQUIRE(bound > above_old_limit);
  auto replacement = process::tensor_input(
      std::string(row.role), std::vector<std::byte>(static_cast<std::size_t>(
                                 over_budget ? bound + 1U : above_old_limit)));
  auto found = std::ranges::find_if(fixture.inputs, [&](const auto &input) {
    return input.reference().name() == row.role;
  });
  REQUIRE(found != fixture.inputs.end());
  *found = std::move(replacement);
  auto request = read_limit_request(fixture, row);
  const auto directory = process::case_directory(row.verb);
  std::filesystem::create_directory(directory / "outputs");
  const auto parsed = kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(request));
  for (const auto &reference : parsed.inputs()) {
    const auto original_role =
        reference.name().starts_with("step_")
            ? reference.name().substr(reference.name().find_last_of('_') + 1U)
            : reference.name();
    process::write_fixture(
        directory / reference.path(),
        training::named(fixture.inputs, original_role).bytes());
  }
  process::write_fixture(directory / "request.json",
                         runner::test_support::bytes(request));
  const auto exit_code = process::run_executable(directory, row.verb);
  REQUIRE(exit_code == (over_budget ? 4 : 2));
  const auto document =
      json::parse_protocol_json(kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", 1U << 20U));
  const auto &report = json::require_object(document, "report");
  const auto &error =
      json::require_object(json::required(report, "error", "report"), "error");
  REQUIRE(json::require_array(json::required(report, "outputs", "report"),
                              "outputs")
              .empty());
  return json::require_string(json::required(error, "reason_code", "error"),
                              "reason");
}

TEST_CASE(
    "Should read large tensor inputs when each role fits its model bound") {
  // Given: the ordinary training/reset/apply roles and their model-derived read
  // limits.
  for (const auto &row : read_limit_cases) {
    CAPTURE(row.verb);
    CAPTURE(row.role);
    // When: a >16MiB role is read, then an intentionally invalid local
    // selection is parsed.

    // Then: selection refusal proves the read completed
    // without claiming valid model execution.
    CHECK(run_read_limit_case(row, false) == "invalid_operation_shape");
  }
}

TEST_CASE("Should refuse tensor input reads when their role exceeds its model "
          "bound") {
  // Given: the same per-role transport cases, not a valid large-model numerical
  // fixture.
  for (const auto &row : read_limit_cases) {
    CAPTURE(row.verb);
    CAPTURE(row.role);
    // When: an otherwise identical input exceeds its own role bound by one
    // byte.

    // Then: file-read refusal precedes selection/state/GPU work.
    CHECK(run_read_limit_case(row, true) ==
          "input_artifact_authentication_failed");
  }
}

} // namespace

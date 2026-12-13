// One fixture; owner=HIP
// One resumed train-step fixture joins cross-process state identity, reset
// lineage and generation refusals with exact two-step continuation. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <limits>

#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/training/training_internal.hpp"
#include "../graph_process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../reset/reset_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "train_test_support.hpp"
#include "training_continuation_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace training = runner::train_step_test_support;
namespace train = runner::train_test_support;
namespace reset = runner::reset_test_support;
namespace process = runner::process_test_support;
namespace native = kamerton::hip::engine::test_support;
namespace detail = runner::detail;
namespace surgery = runner::report_surgery;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 16U};

using runner::training_continuation_test_support::continued;
using runner::training_continuation_test_support::relocate;
using runner::training_continuation_test_support::replace;
using runner::training_continuation_test_support::run;

void expect_refusal(const training::TrainingFixture &fixture, int expected) {
  const auto text = training::train_step_request(fixture, true);
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(text));
  const auto directory =
      process::case_directory("train-step-continuation-refusal");
  training::retain(directory, text, fixture.inputs);
  CHECK(process::run_executable(directory, "train-step") == expected);
  for (const auto &output : request.expected_outputs()) {
    CHECK_FALSE(std::filesystem::exists(directory / output.path()));
  }
  for (const auto &input : fixture.inputs) {
    CHECK(std::ranges::equal(::kamerton::artifacts::read_bounded_file(
                                 directory / input.reference().path(),
                                 process::maximum_artifact_bytes),
                             input.bytes()));
  }
}

[[nodiscard]] std::string count(const runner::ExecutionResult &result) {
  return surgery::after_evidence_field(result, "update_count");
}

TEST_CASE("Should match two-step train when ordinary train-step resumes its "
          "producer state") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const auto &row :
       {base_row,
        training::TrainingCase{.bf16 = true,
                               .loss = "mean_squared_error",
                               .optimizer = "hybrid_blockwise_adamw8bit",
                               .width = 64U}}) {
    auto fixture = training::training_fixture(row);
    auto reference = train::one_step_fixture(fixture);
    reference.steps.push_back(
        relocate(reference.steps[0U], train::step_role(1U, "input")));
    reference.steps.push_back(
        relocate(reference.steps[1U], train::step_role(1U, "target")));
    const auto train_inputs = train::request_inputs(reference);
    // When: run exercises the stated case inputs.
    const auto expected = run(
        train::train_request(reference, row.bf16, train_inputs), train_inputs);
    const auto initial_result =
        run(training::train_step_request(fixture, row.bf16), fixture.inputs);
    fixture = continued(std::move(fixture), initial_result);
    const auto second =
        run(training::train_step_request(fixture, row.bf16), fixture.inputs);
    // Then: the checks verify match two-step train.
    CHECK(count(second) == "2");
    for (const auto &output : expected.outputs()) {
      CHECK(std::ranges::equal(
          output.bytes(),
          training::named(second.outputs(), output.reference().name())
              .bytes()));
    }
  }
}

TEST_CASE("Should retain historical reset authority when train-step resumes "
          "twice under a compatible workload") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const std::array selected{
      reset::Coordinate{.block_number = 0U, .intermediate_index = 1U}};
  const auto source =
      reset::reset_fixture(base_row, reset::selection_json(selected));
  const auto reset_result =
      // When: run exercises the stated case inputs.
      run(reset::reset_request(source, true), source.inputs);
  auto fixture = continued(training::training_fixture(base_row), reset_result);
  replace(fixture, relocate(training::named(reset_result.outputs(),
                                            "neuron_reset_event"),
                            "last_reset_event"));
  const auto initial_result =
      run(training::train_step_request(fixture, true), fixture.inputs);
  fixture = continued(std::move(fixture), initial_result);
  const auto historical = fixture;
  // A producer's MSE workload is historical, not a restriction on compatible
  // current CE work. The four state artifacts and reset lineage stay exact.
  auto changed_row = base_row;
  changed_row.loss = "softmax_cross_entropy";
  fixture.configuration = training::configuration_json(changed_row, true);
  replace(fixture,
          training::named(training::graph_sources(changed_row), "target"));
  const auto second =
      run(training::train_step_request(fixture, true), fixture.inputs);
  // Then: the checks verify retain historical reset authority.
  CHECK(count(initial_result) == "1");
  CHECK(count(second) == "2");
  CHECK(std::ranges::equal(
      training::named(initial_result.outputs(), "next_neuron_reset_ledger")
          .bytes(),
      training::named(second.outputs(), "next_neuron_reset_ledger").bytes()));
  for (const bool malformed : {false, true}) {
    auto rejected = historical;
    if (malformed) {
      replace(rejected,
              training::json_input(
                  "last_reset_event",
                  ::kamerton::contracts::protocol::engine_protocol_contract_id,
                  runner::test_support::bytes("{}")));
    } else {
      std::erase_if(rejected.inputs, [](const auto &input) {
        return input.reference().name() == "last_reset_event";
      });
    }
    expect_refusal(rejected, malformed ? 4 : 2);
  }
}

TEST_CASE("Should bind every current state member when continued train-step "
          "publishes") {
  // Given: the explicit source-state and input fixtures declared for this case.

  auto fixture = training::training_fixture(base_row);
  const auto initial_result =
      // When: run exercises the stated case inputs.
      // Then: the checks verify bind every current state member.
      run(training::train_step_request(fixture, true), fixture.inputs);
  const auto original = continued(std::move(fixture), initial_result);
  for (const std::string_view role :
       {"parameters", "optimizer_state", "optimizer_state_tensorpack",
        "neuron_reset_ledger"}) {
    auto changed = original;
    auto document = detail::parse_protocol_json(initial_result.report_bytes());
    auto &after =
        surgery::member(surgery::member(surgery::member(document, "provenance"),
                                        "update_evidence"),
                        "after");
    surgery::member(surgery::member(after, role),
                    "sha256") = {.storage = std::string(64U, '0')};
    for (auto &output : std::get<detail::JsonValue::Array>(
             surgery::member(document, "outputs").storage)) {
      if (std::get<std::string>(surgery::member(output, "name").storage) ==
          "next_" + std::string(role)) {
        surgery::member(output, "sha256") = {.storage = std::string(64U, '0')};
      }
    }
    replace(changed,
            training::json_input(
                "parameter_state_report",
                ::kamerton::contracts::protocol::engine_protocol_contract_id,
                detail::canonicalize_protocol_json(document)));
    expect_refusal(changed, 2);
  }
  for (const std::string_view role :
       {"parameter_state_report", "optimizer_state", "initialization_record"}) {
    auto changed = original;
    replace(changed,
            training::json_input(
                std::string(role),
                training::named(changed.inputs, role).reference().contract_id(),
                runner::test_support::bytes("{}")));
    expect_refusal(changed, 4);
  }
  auto corrupt = original;
  auto bytes = training::copy_bytes(
      training::named(corrupt.inputs, "optimizer_state_tensorpack").bytes());
  bytes.back() ^= std::byte{1};
  replace(corrupt, process::tensor_input("optimizer_state_tensorpack",
                                         std::move(bytes)));
  expect_refusal(corrupt, 4);
  auto nonfinite = original;
  std::vector<float> values(base_row.width, 0.0F);
  values.front() = std::numeric_limits<float>::infinity();
  const std::array records{
      process::record<float>("input", values, {1U, base_row.width})};
  replace(nonfinite, process::tensor_input(
                         "input", kamerton::tensorpack::write_tensor_pack(
                                      records, process::budget)));
  expect_refusal(nonfinite, 3);
}

TEST_CASE("Should require producer generation when continued train-step "
          "freezes every cohort") {
  // Given: the explicit source-state and input fixtures declared for this case.

  const auto admitted_configuration =
      native::admit_payload(training::configuration_json(base_row, true));
  std::string freeze = "{\"frozen_cohort_ordinals\":[";
  for (std::size_t index = 0U;
       index < kamerton::hip::optimizer::update_cohort_count(
                   admitted_configuration.model_configuration());
       ++index) {
    freeze += (index == 0U ? "" : ",") + std::string("\"") +
              std::to_string(index) + "\"";
  }
  freeze += "]}";
  auto fixture = training::training_fixture(base_row, 7U, freeze);
  const auto initial_result =
      // When: run exercises the stated case inputs.
      run(training::train_step_request(fixture, true), fixture.inputs);
  // Then: the checks verify require producer generation.
  CHECK(std::ranges::equal(
      training::named(initial_result.outputs(), "next_parameters").bytes(),
      training::named(fixture.inputs, "parameters").bytes()));
  fixture = continued(std::move(fixture), initial_result);
  const auto second =
      run(training::train_step_request(fixture, true), fixture.inputs);
  CHECK(count(second) == "2");
  std::erase_if(fixture.inputs, [](const auto &input) {
    return input.reference().name() == "parameter_state_report";
  });
  expect_refusal(fixture, 2);
}

void check_moment_storage(const training::TrainingFixture &fixture,
                          bool hybrid) {
  const auto configuration = native::admit_payload(fixture.configuration);
  const auto &parameters = training::named(fixture.inputs, "parameters");
  auto owner = kamerton::hip::engine::load_parameters(
      configuration, parameters.bytes(), parameters.reference().sha256());
  const auto state = detail::admit_producer_training_state(configuration, owner,
                                                           fixture.inputs);
  std::size_t codes = 0U;
  for (const auto &entry : state.optimizer_state().parameter_states()) {
    for (const auto *moment : {&entry.first_moment(), &entry.second_moment()}) {
      if (const auto *q8 =
              std::get_if<kamerton::hip::optimizer::Q8MomentStorage>(moment)) {
        CHECK(q8->moment_code().size() >= 4096U);
        ++codes;
      }
    }
  }
  CHECK((codes != 0U) == hybrid);
}

TEST_CASE("Should inspect wide state when model bounds apply") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    auto row = base_row; // Given: wide optimizer state, not a graph input.
    row.optimizer = optimizer;
    row.width = 64U;
    const auto fixture = training::training_fixture(row);
    if (optimizer == "adamw32") {
      const auto &payload =
          training::named(fixture.inputs, "optimizer_state_tensorpack");
      // Then: the checks verify inspect wide state.
      CHECK(payload.bytes().size() > process::budget.maximum_file_bytes);
    }
    // When: admit with model bounds. Then: inspect actual uint8 q8 moments.
    check_moment_storage(fixture, optimizer != "adamw32");
  }
}

namespace graph = runner::graph_process_test_support;

[[nodiscard]] std::string generation(const runner::ExecutionResult &result,
                                     std::string_view side) {
  const auto report = detail::parse_protocol_json(result.report_bytes());
  const auto &evidence =
      surgery::member(surgery::member(report, "provenance"), "update_evidence");
  return std::get<std::string>(surgery::member(surgery::member(evidence, side),
                                               "parameter_generation_id")
                                   .storage);
}

[[nodiscard]] runner::ExecutionResult
in_process_device_step(const training::TrainingFixture &fixture) {
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(
          graph::on_device(training::train_step_request(fixture, true))));
  using Port = kamerton::hip::backend::HipOptimizerDevicePort;
  const auto entries = detail::device_train_step_entries();
  const auto programs = Port::process_program_executions();
  const auto result = runner::execute_request(request, fixture.inputs);
  REQUIRE(result.exit_code() == 0U);
  detail::authenticate_report(request, result);
  CHECK(detail::device_train_step_entries() == entries + 1U);
  CHECK(Port::process_program_executions() ==
        programs + 1U +
            kamerton::configuration::plan_parameter_shapes(
                detail::admit_configuration(request).model_configuration())
                .size());
  return result;
}

void compare_state_outputs(
    std::span<const ::kamerton::artifacts::ArtifactPayload> expected,
    std::span<const ::kamerton::artifacts::ArtifactPayload> resumed) {
  for (const std::string_view role :
       {"next_parameters", "next_optimizer_state",
        "next_optimizer_state_tensorpack", "next_neuron_reset_ledger"}) {
    CAPTURE(role);
    CHECK(std::ranges::equal(training::named(expected, role).bytes(),
                             training::named(resumed, role).bytes()));
  }
}

void compare_device_state(const runner::ExecutionResult &expected,
                          const runner::ExecutionResult &resumed,
                          const training::TrainingFixture &initial,
                          bool hybrid) {
  compare_state_outputs(expected.outputs(), resumed.outputs());
  check_moment_storage(continued(initial, resumed), hybrid);
  CHECK(generation(expected, "after") == generation(resumed, "after"));
}

[[nodiscard]] training::TrainingFixture
device_start(const training::TrainingCase &row, bool reset_history) {
  auto fixture = training::training_fixture(
      row, 7U, R"({"frozen_cohort_ordinals":["1","64"]})");
  if (reset_history) {
    const std::array selected{
        reset::Coordinate{.block_number = 0U, .intermediate_index = 1U}};
    const auto source =
        reset::reset_fixture(row, reset::selection_json(selected));
    const auto result = run(reset::reset_request(source, true), source.inputs);
    fixture = continued(std::move(fixture), result);
    replace(fixture,
            relocate(training::named(result.outputs(), "neuron_reset_event"),
                     "last_reset_event"));
  }
  return fixture;
}

TEST_CASE("Should preserve FP32 HIP train-step state across process restart "
          "with AdamW32 q8 and reset history when a restarted HIP process "
          "consumes AdamW32 or q8 state with reset history") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // Process/persistence and resident-sequence parity. Numerical device controls
  // remain in the existing graph and optimizer suites, independently of this
  // test.
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    for (const bool reset_history : {false, true}) {
      CAPTURE(optimizer);
      CAPTURE(reset_history);
      const training::TrainingCase row{.bf16 = true,
                                       .loss = "mean_squared_error",
                                       .optimizer = optimizer,
                                       .width = 64U};
      const auto initial = device_start(row, reset_history);
      const auto first_process =
          run(graph::on_device(training::train_step_request(initial, true)),
              initial.inputs);
      const auto reloaded = continued(initial, first_process);
      const auto second_process =
          run(graph::on_device(training::train_step_request(reloaded, true)),
              reloaded.inputs);
      const auto first_live = in_process_device_step(initial);
      const auto second_live =
          in_process_device_step(continued(initial, first_live));
      compare_device_state(first_live, first_process, initial,
                           optimizer != "adamw32");
      compare_device_state(second_live, second_process, initial,
                           optimizer != "adamw32");
      // When: the same two batches run without intermediate state publication.
      auto sequence = train::one_step_fixture(initial);
      sequence.steps.push_back(
          relocate(sequence.steps[0], train::step_role(1U, "input")));
      sequence.steps.push_back(
          relocate(sequence.steps[1], train::step_role(1U, "target")));
      const auto inputs = train::request_inputs(sequence);
      const auto request = ::kamerton::contracts::protocol::parse_request(
          runner::test_support::bytes(
              graph::on_device(train::train_request(sequence, true, inputs))));
      using Port = kamerton::hip::backend::HipOptimizerDevicePort;
      const auto programs = Port::process_program_executions();
      const auto published_train =
          run(graph::on_device(train::train_request(sequence, true, inputs)),
              inputs);
      detail::authenticate_report(request, published_train);
      const auto resident = runner::completed_train_result(
          request, detail::execute_train_request(
                       request, detail::admit_configuration(request), inputs));
      detail::authenticate_report(request, resident);
      const std::array public_steps{&first_live, &second_live};
      runner::training_continuation_test_support::expect_step_records(
          resident, public_steps);
      // Then: the complete state and generations match the restarted route.
      // The same public executable now publishes the completed device sequence.
      compare_state_outputs(resident.outputs(), published_train.outputs());
      CHECK(std::ranges::equal(resident.report_bytes(),
                               published_train.report_bytes()));
      compare_state_outputs(second_live.outputs(), resident.outputs());
      CHECK(generation(resident, "after") == generation(second_live, "after"));
      CHECK(Port::process_program_executions() ==
            programs +
                2U * (1U + kamerton::configuration::plan_parameter_shapes(
                               detail::admit_configuration(request)
                                   .model_configuration())
                               .size()));
      CHECK(count(first_process) == "1");
      CHECK(count(second_process) == "2");
      CHECK(generation(first_process, "after") ==
            generation(second_process, "before"));
      CHECK(generation(first_process, "before") !=
            generation(first_process, "after"));
      CHECK(generation(first_process, "after") !=
            generation(second_process, "after"));
      CHECK(std::ranges::equal(
          training::named(initial.inputs, "neuron_reset_ledger").bytes(),
          training::named(second_process.outputs(), "next_neuron_reset_ledger")
              .bytes()));
      if (reset_history) {
        const auto event = detail::parse_protocol_json(
            training::named(reloaded.inputs, "last_reset_event").bytes());
        CHECK(generation(first_process, "before") ==
              std::get<std::string>(
                  surgery::member(event, "post_parameter_generation_id")
                      .storage));
        CHECK(generation(second_process, "before") !=
              std::get<std::string>(
                  surgery::member(event, "post_parameter_generation_id")
                      .storage));
      }
    }
  }
}

} // namespace

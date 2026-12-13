#include "doctest/doctest.h"

#include <cmath>

#include "graph_process_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "report_surgery.hpp"
#include "reset/reset_test_support.hpp"
#include "training/train_test_support.hpp"
#include "training/training_continuation_test_support.hpp"

namespace {
namespace runner = kamerton::hip::runner;
namespace training = runner::train_step_test_support;
namespace train = runner::train_test_support;
namespace reset = runner::reset_test_support;
namespace graph = runner::graph_process_test_support;
namespace surgery = runner::report_surgery;
using namespace runner::training_continuation_test_support;

constexpr training::TrainingCase base_row{.bf16 = true,
                                          .loss = "mean_squared_error",
                                          .optimizer = "adamw32",
                                          .width = 16U};

[[nodiscard]] std::string
after_generation(const runner::ExecutionResult &result) {
  return surgery::after_evidence_field(result, "parameter_generation_id");
}

[[nodiscard]] runner::ExecutionResult
train_run(const train::TrainFixture &fixture, bool bf16) {
  const auto inputs = train::request_inputs(fixture);
  return run(train::train_request(fixture, bf16, inputs), inputs);
}

void same_state(const runner::ExecutionResult &actual,
                const runner::ExecutionResult &expected) {
  for (const std::string_view role :
       {"next_parameters", "next_optimizer_state",
        "next_optimizer_state_tensorpack", "next_neuron_reset_ledger"}) {
    CAPTURE(role);
    CHECK(
        std::ranges::equal(training::named(actual.outputs(), role).bytes(),
                           training::named(expected.outputs(), role).bytes()));
  }
}

[[nodiscard]] reset::ResetFixture
reset_request_fixture(const training::TrainingFixture &state) {
  reset::ResetFixture fixture{.configuration = state.initial_configuration,
                              .inputs = {}};
  for (const auto &input : state.inputs) {
    if (input.reference().name() != "input" &&
        input.reference().name() != "target" &&
        input.reference().name() != "freeze_selection") {
      fixture.inputs.push_back(input);
    }
  }
  fixture.inputs.push_back(training::json_input(
      "reset_selection",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      runner::test_support::bytes(
          R"({"selected_coordinates":[{"block_number":"0","intermediate_index":"1"}]})")));
  return fixture;
}

[[nodiscard]] training::TrainingFixture
continue_with_reset_event(training::TrainingFixture state,
                          const runner::ExecutionResult &reset_result) {
  state = continued(std::move(state), reset_result);
  replace(state, relocate(training::named(reset_result.outputs(),
                                          "neuron_reset_event"),
                          "last_reset_event"));
  return state;
}

TEST_CASE("Should preserve final state when ordinary train resumes a prior "
          "sequence") {
  for (const auto &row :
       {base_row,
        training::TrainingCase{.bf16 = true,
                               .loss = "mean_squared_error",
                               .optimizer = "hybrid_blockwise_adamw8bit",
                               .width = 64U}}) {
    // Given: four ordered batches and the same initial two in a shorter
    // invocation.
    const auto full = train::train_fixture(row, 4U);
    auto prefix = full;
    prefix.steps.erase(prefix.steps.begin() + 4, prefix.steps.end());
    const auto expected = train_run(full, row.bf16);
    const auto original_state = train_run(prefix, row.bf16);
    auto suffix = train::shared_fixture(
        continued(training::training_fixture(row), original_state));
    for (std::size_t index = 4U; index < full.steps.size(); ++index) {
      suffix.steps.push_back(
          relocate(full.steps[index],
                   train::step_role((index - 4U) / 2U,
                                    index % 2U == 0U ? "input" : "target")));
    }
    // When: the second process authenticates the complete predecessor state.
    const auto second = train_run(suffix, row.bf16);
    // Then: role renumbering and publication boundaries change no state
    // identity.
    same_state(second, expected);
  }
}

TEST_CASE("Should retain reset history when later state is trained reset and "
          "trained again") {
  for (const std::string_view optimizer :
       {"adamw32", "hybrid_blockwise_adamw8bit"}) {
    auto row = base_row;
    row.width = 64U;
    row.optimizer = optimizer;
    // Given: an actual optimizer update, not an initial-only reset fixture.
    auto state = training::training_fixture(row);
    const auto original_state =
        run(training::train_step_request(state, true), state.inputs);
    state = continued(std::move(state), original_state);
    const auto reset_source = reset_request_fixture(state);
    const auto reset_first =
        run(reset::reset_request(reset_source, true), reset_source.inputs);
    state = continue_with_reset_event(std::move(state), reset_first);
    // When: a compatible workload changes, then another reset consumes
    // historical authority.
    row.loss = "softmax_cross_entropy";
    state.configuration = training::configuration_json(row, true);
    replace(state, training::named(training::graph_sources(row), "target"));
    const auto middle = train_run(train::one_step_fixture(state), true);
    state = continued(std::move(state), middle);
    const auto again = reset_request_fixture(state);
    const auto reset_second =
        run(reset::reset_request(again, true), again.inputs);
    state = continue_with_reset_event(std::move(state), reset_second);
    const auto last = train_run(train::one_step_fixture(state), true);
    // Then: reset history advances but later training retains that exact
    // ledger.
    CHECK(after_generation(original_state) != after_generation(middle));
    CHECK(after_generation(middle) != after_generation(last));
    CHECK_FALSE(std::ranges::equal(
        training::named(reset_first.outputs(), "next_neuron_reset_ledger")
            .bytes(),
        training::named(reset_second.outputs(), "next_neuron_reset_ledger")
            .bytes()));
    CHECK(std::ranges::equal(
        training::named(reset_second.outputs(), "next_neuron_reset_ledger")
            .bytes(),
        training::named(last.outputs(), "next_neuron_reset_ledger").bytes()));
  }
}

TEST_CASE("Should authenticate graph authority when forward consumes updated "
          "or reset parameters") {
  auto state = training::training_fixture(base_row);
  const auto updated =
      run(training::train_step_request(state, true), state.inputs);
  state = continued(std::move(state), updated);
  const auto reset_source = reset_request_fixture(state);
  const auto reset_result =
      run(reset::reset_request(reset_source, true), reset_source.inputs);
  for (const bool reset_history : {false, true}) {
    // Given: a genuine allowed producer with the current graph parameter bytes.
    auto current = reset_history ? continued(state, reset_result) : state;
    if (reset_history) {
      replace(current, relocate(training::named(reset_result.outputs(),
                                                "neuron_reset_event"),
                                "last_reset_event"));
    }
    std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
    for (const auto role :
         {"parameters", "input", "target", "parameter_state_report"}) {
      inputs.push_back(training::named(current.inputs, role));
    }
    if (reset_history)
      inputs.push_back(training::named(current.inputs, "last_reset_event"));
    auto text =
        graph::graph_request(base_row.loss, inputs, current.configuration);
    // When: ordinary forward adopts authority without changing numerical
    // inputs.
    const auto actual = run(text, inputs);
    inputs.erase(inputs.begin() + 3, inputs.end());
    const auto bare =
        run(graph::graph_request(base_row.loss, inputs, current.configuration),
            inputs);
    // Then: graph values are identical; invalid supplied authority never falls
    // back.
    for (const auto &output : actual.outputs()) {
      CHECK(std::ranges::equal(
          output.bytes(),
          training::named(bare.outputs(), output.reference().name()).bytes()));
    }
    inputs.push_back(training::json_input(
        "parameter_state_report",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        runner::test_support::bytes("{}")));
    const auto request = ::kamerton::contracts::protocol::parse_request(
        runner::test_support::bytes(graph::graph_request(
            base_row.loss, inputs, current.configuration)));
    const auto failed = runner::execute_request(request, inputs);
    CHECK(failed.exit_code() == 4U);
    CHECK(failed.outputs().empty());
  }
}

TEST_CASE("Should refuse without publication when lifecycle authority is stale "
          "or malformed") {
  // Given: two genuine updates with distinct producer-bound state identities.
  auto state = training::training_fixture(base_row);
  const auto original_state =
      run(training::train_step_request(state, true), state.inputs);
  state = continued(std::move(state), original_state);
  const auto second =
      run(training::train_step_request(state, true), state.inputs);
  state = continued(std::move(state), second);
  for (const bool malformed : {false, true}) {
    auto invalid = state;
    replace(invalid,
            training::json_input(
                "parameter_state_report",
                ::kamerton::contracts::protocol::engine_protocol_contract_id,
                malformed
                    ? runner::test_support::bytes("{}")
                    : training::copy_bytes(original_state.report_bytes())));
    // When: train and reset receive either stale valid authority or bad format.
    const auto sequence = train::one_step_fixture(invalid);
    const auto train_inputs = train::request_inputs(sequence);
    const auto reset_fixture = reset_request_fixture(invalid);
    const auto check =
        [&](const std::string &text,
            const std::vector<::kamerton::artifacts::ArtifactPayload> &inputs) {
          const auto request = ::kamerton::contracts::protocol::parse_request(
              runner::test_support::bytes(text));
          const auto result = runner::execute_request(request, inputs);
          // Then: identity and format retain distinct exits and publish no
          // state.
          CHECK(result.exit_code() == (malformed ? 4U : 2U));
          CHECK(result.outputs().empty());
        };
    check(train::train_request(sequence, true, train_inputs), train_inputs);
    check(reset::reset_request(reset_fixture, true), reset_fixture.inputs);
  }
}

TEST_CASE("Should refuse an unknown BF16 provider when ordinary training state "
          "is supplied") {
  // Given: complete BF16 source fixtures targeting an unknown provider instead
  // of hipblaslt.
  auto row = base_row;
  row.bf16 = true;
  auto fixture = training::training_fixture(row);
  auto request_text = training::train_step_request(fixture, true);
  constexpr std::string_view vendor = "\"provider_id\":\"hipblaslt\"";
  constexpr std::string_view unknown_provider =
      "\"provider_id\":\"unknown_provider_a\"";
  kamerton::hip::engine::test_support::replace_once(request_text, vendor,
                                                    unknown_provider);
  kamerton::hip::engine::test_support::replace_once(request_text, vendor,
                                                    unknown_provider);
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(request_text));
  // When: ordinary execution attempts semantic admission.
  const auto result = runner::execute_request(request, fixture.inputs);
  // Then: no numeric fallback, producer authority or output is published.
  CHECK(result.exit_code() == 2U);
  CHECK(result.outputs().empty());
}

} // namespace

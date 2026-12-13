#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "train_step_test_support.hpp"

/** Ordinary multi-step train fixtures: the six shared initial-state inputs of
 * the train-step fixture plus step_NNNNNNNN_input/step_NNNNNNNN_target pairs
 * whose single tensor records are named input and target (PROTOCOL-001
 * tensor_content), and the current train request with its four final-state
 * outputs. */
namespace kamerton::hip::runner::train_test_support {

namespace training = train_step_test_support;
namespace process = process_test_support;

/** The eight ASCII digits of one zero-based step ordinal. */
[[nodiscard]] inline std::string ordinal(std::size_t step) {
  const std::string decimal = std::to_string(step);
  return std::string(8U - decimal.size(), '0') + decimal;
}

[[nodiscard]] inline std::string step_role(std::size_t step,
                                           std::string_view suffix) {
  return "step_" + ordinal(step) + "_" + std::string(suffix);
}

/** Dyadic inputs in {-0.5,-0.25,0,0.25,0.5} shifted by two positions per
 * step, exact in fp32 and bf16, so consecutive steps see different batches. */
[[nodiscard]] inline std::vector<float>
step_input_values(const training::TrainingCase &row, std::size_t step) {
  std::vector<float> values(row.width);
  for (std::size_t index = 0U; index < values.size(); ++index) {
    values[index] =
        static_cast<float>(static_cast<int>((index + (2U * step)) % 5U) - 2) *
        0.25F;
  }
  return values;
}

[[nodiscard]] inline std::vector<std::byte>
step_input_pack(const training::TrainingCase &row, std::size_t step) {
  const auto values = step_input_values(row, step);
  const std::array records{process::record<float>(
      "input", values, {1U, static_cast<std::uint64_t>(row.width)})};
  return tensorpack::write_tensor_pack(records, process::budget);
}

/** MSE targets rotated by one position per step; the softmax class index
 * advances by one per step within the three-wide head. */
[[nodiscard]] inline std::vector<std::byte>
step_target_pack(const training::TrainingCase &row, std::size_t step) {
  if (row.loss == "mean_squared_error") {
    std::array<float, 3U> values{};
    for (std::size_t index = 0U; index < values.size(); ++index) {
      values[index] = training::regression_targets.at(
          (index + step) % training::regression_targets.size());
    }
    const std::array records{
        process::record<float>("target", values, {1U, 3U})};
    return tensorpack::write_tensor_pack(records, process::budget);
  }
  const std::array<std::uint32_t, 1U> classes{
      static_cast<std::uint32_t>((2U + step) % 3U)};
  const std::array records{
      process::record<std::uint32_t>("target", classes, {1U})};
  return tensorpack::write_tensor_pack(records, process::budget);
}

struct TrainFixture final {
  std::string initial_configuration;
  std::string configuration;
  /** parameters, optimizer state, ledger, record and freeze selection. */
  std::vector<::kamerton::artifacts::ArtifactPayload> shared;
  /** step_00000000_input, step_00000000_target, step_00000001_input, ... */
  std::vector<::kamerton::artifacts::ArtifactPayload> steps;
};

/** The shared initial-state inputs of one train-step fixture, without its
 * graph sources. */
[[nodiscard]] inline TrainFixture
shared_fixture(training::TrainingFixture base) {
  TrainFixture fixture{.initial_configuration =
                           std::move(base.initial_configuration),
                       .configuration = std::move(base.configuration),
                       .shared = {},
                       .steps = {}};
  for (auto &input : base.inputs) {
    const auto &name = input.reference().name();
    if (name != "input" && name != "target") {
      fixture.shared.push_back(std::move(input));
    }
  }
  return fixture;
}

/** A train of `step_count` distinct deterministic step pairs. */
[[nodiscard]] inline TrainFixture
train_fixture(const training::TrainingCase &row, std::size_t step_count,
              std::string_view freeze = training::empty_freeze) {
  auto fixture = shared_fixture(training::training_fixture(row, 7U, freeze));
  for (std::size_t step = 0U; step < step_count; ++step) {
    fixture.steps.push_back(process::tensor_input(step_role(step, "input"),
                                                  step_input_pack(row, step)));
    fixture.steps.push_back(process::tensor_input(step_role(step, "target"),
                                                  step_target_pack(row, step)));
  }
  return fixture;
}

/** One step whose input and target are the exact content of a train-step
 * fixture's own input and target artifacts. */
[[nodiscard]] inline TrainFixture
one_step_fixture(const training::TrainingFixture &base) {
  training::TrainingFixture copy{
      .initial_configuration = base.initial_configuration,
      .configuration = base.configuration,
      .inputs = std::vector<::kamerton::artifacts::ArtifactPayload>(
          base.inputs.begin(), base.inputs.end())};
  auto fixture = shared_fixture(std::move(copy));
  fixture.steps.push_back(process::tensor_input(
      step_role(0U, "input"),
      training::copy_bytes(training::named(base.inputs, "input").bytes())));
  fixture.steps.push_back(process::tensor_input(
      step_role(0U, "target"),
      training::copy_bytes(training::named(base.inputs, "target").bytes())));
  return fixture;
}

/** Shared inputs first, then the step inputs in the given physical order. */
[[nodiscard]] inline std::vector<::kamerton::artifacts::ArtifactPayload>
request_inputs(const TrainFixture &fixture,
               std::span<const std::size_t> step_order = {}) {
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs(
      fixture.shared.begin(), fixture.shared.end());
  if (step_order.empty()) {
    inputs.insert(inputs.end(), fixture.steps.begin(), fixture.steps.end());
  } else {
    for (const std::size_t index : step_order) {
      inputs.push_back(fixture.steps.at(index));
    }
  }
  return inputs;
}

/** The current train request over the given physical input order. */
[[nodiscard]] inline std::string
train_request(const TrainFixture &fixture, bool bf16,
              std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const std::string outputs =
      training::output_declaration("next_parameters", training::tensor_contract,
                                   training::tensor_media) +
      "," +
      training::output_declaration("next_optimizer_state_tensorpack",
                                   training::tensor_contract,
                                   training::tensor_media) +
      "," +
      training::output_declaration("next_optimizer_state",
                                   training::state_contract,
                                   "application/json") +
      "," +
      training::output_declaration("next_neuron_reset_ledger",
                                   training::state_contract,
                                   "application/json");
  return test_support::populated_request_json("train", fixture.configuration,
                                              training::execution(bf16), inputs,
                                              outputs);
}

} // namespace kamerton::hip::runner::train_test_support

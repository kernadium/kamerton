#pragma once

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
#include "../training/train_step_test_support.hpp"
#include "kamerton/hip/runner/publication.hpp"

/** Ordinary reset-neurons fixtures: the authenticated initial training state
 * of the train-step fixture (whose init configuration has the null workload
 * of a batchless reset), a request-local reset selection, and the current
 * six-input/five-output reset-neurons request. */
namespace kamerton::hip::runner::reset_test_support {

namespace training = train_step_test_support;

/** One block-intermediate coordinate. */
struct Coordinate final {
  std::uint64_t block_number;
  std::uint64_t intermediate_index;
};

/** PROTOCOL-001 reset_selection_leaf bytes for the given coordinates. */
[[nodiscard]] inline std::string
selection_json(std::span<const Coordinate> coordinates) {
  std::string entries;
  for (const auto &coordinate : coordinates) {
    entries += (entries.empty() ? "" : ",") +
               std::string(R"({"block_number":")") +
               std::to_string(coordinate.block_number) +
               R"(","intermediate_index":")" +
               std::to_string(coordinate.intermediate_index) + R"("})";
  }
  return R"({"selected_coordinates":[)" + entries + "]}";
}

struct ResetFixture final {
  std::string configuration;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
};

/** The six authenticated reset inputs over one initial training state. */
[[nodiscard]] inline ResetFixture
reset_fixture(const training::TrainingCase &row, std::string_view selection,
              std::uint64_t seed = 7U) {
  auto base = training::training_fixture(row, seed);
  ResetFixture fixture{.configuration = std::move(base.initial_configuration),
                       .inputs = {}};
  for (auto &input : base.inputs) {
    const auto &name = input.reference().name();
    if (name != "input" && name != "target" && name != "freeze_selection") {
      fixture.inputs.push_back(std::move(input));
    }
  }
  fixture.inputs.push_back(training::json_input(
      "reset_selection",
      ::kamerton::contracts::protocol::engine_protocol_contract_id,
      test_support::bytes(selection)));
  return fixture;
}

/** The current reset-neurons request over the fixture's inputs. */
[[nodiscard]] inline std::string reset_request(const ResetFixture &fixture,
                                               bool bf16) {
  std::string outputs;
  for (const std::string_view name :
       {"next_parameters", "next_optimizer_state_tensorpack"}) {
    outputs += (outputs.empty() ? "" : ",") +
               training::output_declaration(name, training::tensor_contract,
                                            training::tensor_media);
  }
  for (const std::string_view name :
       {"next_optimizer_state", "next_neuron_reset_ledger"}) {
    outputs += "," + training::output_declaration(
                         name, training::state_contract, "application/json");
  }
  outputs +=
      "," + training::output_declaration(
                "neuron_reset_event",
                ::kamerton::contracts::protocol::engine_protocol_contract_id,
                "application/json");
  return test_support::populated_request_json(
      "reset-neurons", fixture.configuration, training::execution(bf16),
      fixture.inputs, outputs);
}

} // namespace kamerton::hip::runner::reset_test_support

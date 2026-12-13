#pragma once

#include "../graph_process_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/hip/optimizer/step.hpp"
#include "kamerton/hip/runner/application.hpp"

namespace kamerton::hip::runner::apply_optimizer_test_support {
namespace training = train_step_test_support;
namespace graph = graph_process_test_support;

struct ApplyFixture final {
  training::TrainingCase row;
  std::string configuration;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
};

[[nodiscard]] inline ApplyFixture
initial_fixture(const training::TrainingCase &row,
                std::string_view freeze = training::empty_freeze) {
  auto initial = training::training_fixture(row, 7U, freeze);
  std::vector<::kamerton::artifacts::ArtifactPayload> graph_inputs;
  for (const auto role : {"parameters", "input", "target"}) {
    graph_inputs.push_back(training::named(initial.inputs, role));
  }
  auto request_text = graph::backward_request(row.bf16, row.loss, graph_inputs);
  engine::test_support::replace_once(request_text,
                                     graph::configuration(row.bf16, row.loss),
                                     initial.configuration);
  const auto producer_request = ::kamerton::contracts::protocol::parse_request(
      test_support::bytes(request_text));
  const auto directory =
      process_test_support::case_directory("apply-backward-source");
  training::retain(directory, request_text, graph_inputs);
  engine::test_support::expect(
      process_test_support::run_executable(directory, "backward") == 0,
      "ordinary gradient fixture failed");
  const auto report = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", 16U * 1024U * 1024U);
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  for (const auto &input : initial.inputs) {
    if (input.reference().name() != "input" &&
        input.reference().name() != "target") {
      inputs.push_back(input);
    }
  }
  for (const auto &output : producer_request.expected_outputs()) {
    if (output.name() == "gradient_snapshot") {
      inputs.emplace_back(
          ::kamerton::contracts::protocol::OutputDeclaration(
              output.name(), output.contract_id(), output.media_type(),
              "gradient_snapshot.bin"),
          ::kamerton::artifacts::read_bounded_file(
              directory / output.path(),
              engine::maximum_parameter_state_bytes(
                  engine::test_support::admit_payload(initial.configuration)
                      .model_configuration())));
    }
  }
  inputs.push_back(training::json_input(
      "gradient_snapshot_report",
      ::kamerton::contracts::protocol::engine_protocol_contract_id, report));
  return {.row = row,
          .configuration = std::move(initial.configuration),
          .inputs = std::move(inputs)};
}

[[nodiscard]] inline std::string frozen_all_cohorts_json(
    const ::kamerton::configuration::ModelConfiguration &model) {
  std::string freeze = "{\"frozen_cohort_ordinals\":[";
  for (std::size_t index = 0U; index < optimizer::update_cohort_count(model);
       ++index) {
    freeze += (index == 0U ? "" : ",") + std::string("\"") +
              std::to_string(index) + "\"";
  }
  freeze += "]}";
  return freeze;
}

[[nodiscard]] inline ::kamerton::contracts::protocol::RunnerRequest
request_for(const ApplyFixture &fixture) {
  std::string outputs;
  for (const std::string_view role :
       {"next_parameters", "next_optimizer_state_tensorpack",
        "next_optimizer_state", "next_neuron_reset_ledger"}) {
    const bool tensor =
        role == "next_parameters" || role == "next_optimizer_state_tensorpack";
    outputs +=
        (outputs.empty() ? "" : ",") +
        training::output_declaration(
            role, tensor ? training::tensor_contract : training::state_contract,
            tensor ? training::tensor_media : "application/json");
  }
  return ::kamerton::contracts::protocol::parse_request(
      test_support::bytes(test_support::populated_request_json(
          "apply-optimizer", fixture.configuration,
          training::execution(fixture.row.bf16), fixture.inputs, outputs)));
}

} // namespace kamerton::hip::runner::apply_optimizer_test_support

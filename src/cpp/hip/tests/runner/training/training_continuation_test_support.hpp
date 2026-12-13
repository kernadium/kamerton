#pragma once

#include <bit>

#include "../report_surgery.hpp"
#include "train_step_test_support.hpp"

/** Ordinary persisted training-state continuation fixtures shared by lifecycle
 * tests. */
namespace kamerton::hip::runner::training_continuation_test_support {
namespace runner = kamerton::hip::runner;
namespace training = runner::train_step_test_support;
namespace process = runner::process_test_support;
namespace native = kamerton::hip::engine::test_support;

inline void
expect_step_records(const runner::ExecutionResult &trained,
                    std::span<const runner::ExecutionResult *const> results) {
  namespace surgery = runner::report_surgery;
  namespace tensorpack = kamerton::tensorpack;
  const auto report = detail::parse_protocol_json(trained.report_bytes());
  const auto &records = std::get<detail::JsonValue::Array>(
      surgery::member(surgery::member(report, "provenance"), "train_steps")
          .storage);
  REQUIRE(records.size() == results.size());
  for (std::size_t index = 0U; index < results.size(); ++index) {
    const auto step_report =
        detail::parse_protocol_json(results[index]->report_bytes());
    const auto &evidence = surgery::member(
        surgery::member(step_report, "provenance"), "update_evidence");
    const auto &incoming = surgery::member(surgery::member(evidence, "before"),
                                           "parameter_generation_id");
    const auto &outgoing = surgery::member(surgery::member(evidence, "after"),
                                           "parameter_generation_id");
    CHECK(std::get<std::string>(incoming.storage) !=
          std::get<std::string>(outgoing.storage));
    CHECK(
        std::get<std::string>(
            surgery::member(records[index], "incoming_parameter_generation_id")
                .storage) == std::get<std::string>(incoming.storage));
    CHECK(
        std::get<std::string>(
            surgery::member(records[index], "outgoing_parameter_generation_id")
                .storage) == std::get<std::string>(outgoing.storage));
    const auto &backward =
        training::named(results[index]->outputs(), "backward_output");
    const auto pack = tensorpack::read_tensor_pack(
        backward.bytes(), backward.reference().sha256(), process::budget);
    const auto loss = std::ranges::find(pack.records(), "loss",
                                        &tensorpack::TensorRecord::name);
    REQUIRE(loss != pack.records().end());
    std::uint32_t loss_bits = 0U;
    for (std::size_t byte = 0U; byte < sizeof(float); ++byte) {
      loss_bits |= std::to_integer<std::uint32_t>(loss->payload()[byte])
                   << (8U * byte);
    }
    CHECK(std::get<detail::JsonNumber>(
              surgery::member(records[index], "loss").storage)
              .value == static_cast<double>(std::bit_cast<float>(loss_bits)));
  }
}

[[nodiscard]] inline runner::ExecutionResult
run(std::string_view request_text,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto request = ::kamerton::contracts::protocol::parse_request(
      runner::test_support::bytes(request_text));
  return process::run_execution_process(
      "train-step-continuation", request_text, request, inputs,
      "ordinary train-step continuation failed");
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
relocate(const ::kamerton::artifacts::ArtifactPayload &source,
         std::string_view role) {
  return process::relocate_input(source, role);
}

inline void replace(training::TrainingFixture &fixture,
                    ::kamerton::artifacts::ArtifactPayload value) {
  process::replace_or_append_input(fixture.inputs, std::move(value));
}

[[nodiscard]] inline training::TrainingFixture
continued(training::TrainingFixture fixture,
          const runner::ExecutionResult &producer) {
  for (const std::string_view role :
       {"parameters", "optimizer_state", "optimizer_state_tensorpack",
        "neuron_reset_ledger"}) {
    replace(fixture, relocate(training::named(producer.outputs(),
                                              "next_" + std::string(role)),
                              role));
  }
  replace(fixture,
          training::json_input(
              "parameter_state_report",
              ::kamerton::contracts::protocol::engine_protocol_contract_id,
              training::copy_bytes(producer.report_bytes())));
  return fixture;
}

} // namespace kamerton::hip::runner::training_continuation_test_support

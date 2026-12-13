#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../engine/engine_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"
#include "kamerton/hip/runner/initialization.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

/** Ordinary initial train-step fixtures: native ordinary initialization under
 * the init verb's graph-plus-optimizer configuration (null workload), then the
 * current eight-input/seven-output train-step request under a compatible
 * configuration that adds the workload. */
namespace kamerton::hip::runner::train_step_test_support {

inline constexpr std::string_view state_contract =
    "kamerton:optimizer_state:1.0";
inline constexpr std::string_view tensor_contract = "kamerton:tensorpack:1.0";
inline constexpr std::string_view tensor_media =
    "application/vnd.kamerton.tensorpack.v1";
inline constexpr std::string_view empty_freeze =
    R"({"frozen_cohort_ordinals":[]})";

/** One train-step row. width=64 makes the 64x64 projections reach the q8
 * block-eligibility extent of 4096 elements for the hybrid variant. */
struct TrainingCase final {
  bool bf16;
  std::string_view loss;
  std::string_view optimizer;
  std::uint32_t width;
};

[[nodiscard]] inline std::string execution(bool bf16) {
  return test_support::hip_execution_json(bf16);
}

[[nodiscard]] inline std::string configuration_json(const TrainingCase &row,
                                                    bool workload) {
  const std::string width = std::to_string(row.width);
  const std::string model =
      R"({"block_count":2,"input_width":)" + width +
      R"(,"intermediate_width":)" + std::to_string(row.width + 1U) +
      R"(,"model_width":)" + width +
      R"(,"output_bias":true,"output_width":3,"rms_epsilon":9.5367431640625e-7})";
  const std::string optimizer =
      R"({"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":")" +
      std::string(row.optimizer) +
      R"(","variant_payload":{},"weight_decay":0.10000000149011612})";
  const std::string loss = workload ? R"({"batch_size":1,"loss_identity":")" +
                                          std::string(row.loss) + R"("})"
                                    : std::string("null");
  return R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":)" +
         execution(row.bf16) + R"(,"model_configuration":)" + model +
         R"(,"optimizer_configuration":)" + optimizer +
         R"(,"workload_configuration":)" + loss + "}";
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
json_input(const std::string &name, std::string_view contract,
           std::vector<std::byte> bytes) {
  return process_test_support::json_input(name, contract, std::move(bytes));
}

using ::kamerton::runner::copy_bytes;

/** MSE targets and the softmax class index for the three-wide output head. */
inline constexpr std::array<float, 3U> regression_targets{0.5F, -0.25F, 1.0F};
inline constexpr std::array<std::uint32_t, 1U> class_targets{2U};

/** Deterministic dyadic inputs in {-0.5,-0.25,0,0.25,0.5}: exact in fp32 and
 * bf16, so both execution dtypes consume identical source values. */
[[nodiscard]] inline std::vector<float> input_values(const TrainingCase &row) {
  std::vector<float> values(row.width);
  for (std::size_t index = 0U; index < values.size(); ++index) {
    values[index] =
        static_cast<float>(static_cast<int>(index % 5U) - 2) * 0.25F;
  }
  return values;
}

[[nodiscard]] inline std::vector<::kamerton::artifacts::ArtifactPayload>
graph_sources(const TrainingCase &row) {
  namespace process = process_test_support;
  const auto values = input_values(row);
  const std::array input{process::record<float>(
      "input", values, {1U, static_cast<std::uint64_t>(row.width)})};
  std::vector<::kamerton::artifacts::ArtifactPayload> sources;
  sources.push_back(process::tensor_input(
      "input", tensorpack::write_tensor_pack(input, process::budget)));
  if (row.loss == "mean_squared_error") {
    const std::array target{
        process::record<float>("target", regression_targets, {1U, 3U})};
    sources.push_back(process::tensor_input(
        "target", tensorpack::write_tensor_pack(target, process::budget)));
  } else {
    const std::array target{
        process::record<std::uint32_t>("target", class_targets, {1U})};
    sources.push_back(process::tensor_input(
        "target", tensorpack::write_tensor_pack(target, process::budget)));
  }
  return sources;
}

struct TrainingFixture final {
  std::string initial_configuration;
  std::string configuration;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
};

/** The eight authenticated initial-state inputs in request order. */
[[nodiscard]] inline TrainingFixture
training_fixture(const TrainingCase &row, std::uint64_t seed = 7U,
                 std::string_view freeze = empty_freeze) {
  namespace native = engine::test_support;
  TrainingFixture fixture{.initial_configuration =
                              configuration_json(row, false),
                          .configuration = configuration_json(row, true),
                          .inputs = {}};
  const auto initial = create_initialization_artifacts(
      native::admit_payload(fixture.initial_configuration),
      native::initialization(seed), "parameters.tpk",
      std::string("optimizer_state_tensorpack.tpk"));
  if (!initial.optimizer_state.has_value()) {
    throw std::runtime_error(
        "ordinary training initialization produced no optimizer state");
  }
  const auto &state = initial.optimizer_state->payloads();
  auto sources = graph_sources(row);
  fixture.inputs.push_back(process_test_support::tensor_input(
      "parameters", copy_bytes(initial.parameters.bytes())));
  fixture.inputs.push_back(std::move(sources[0U]));
  fixture.inputs.push_back(std::move(sources[1U]));
  fixture.inputs.push_back(process_test_support::tensor_input(
      "optimizer_state_tensorpack",
      copy_bytes(state.state_tensorpack_bytes())));
  fixture.inputs.push_back(json_input("optimizer_state", state_contract,
                                      copy_bytes(state.descriptor_bytes())));
  fixture.inputs.push_back(
      json_input("neuron_reset_ledger", state_contract,
                 copy_bytes(state.neuron_reset_generation_ledger_bytes())));
  fixture.inputs.push_back(
      json_input("initialization_record",
                 configuration::AuthenticatedInitializationRecord::contract_id,
                 initial.initialization_record.canonical_bytes()));
  fixture.inputs.push_back(
      json_input("freeze_selection",
                 ::kamerton::contracts::protocol::engine_protocol_contract_id,
                 test_support::bytes(freeze)));
  return fixture;
}

[[nodiscard]] inline std::string output_declaration(std::string_view name,
                                                    std::string_view contract,
                                                    std::string_view media) {
  return test_support::output_declaration(name, contract, media);
}

[[nodiscard]] inline std::string
train_step_request(const TrainingFixture &fixture, bool bf16) {
  std::string outputs;
  for (const std::string_view name :
       {"output", "backward_output", "gradient_snapshot", "next_parameters",
        "next_optimizer_state_tensorpack"}) {
    outputs += (outputs.empty() ? "" : ",") +
               output_declaration(name, tensor_contract, tensor_media);
  }
  for (const std::string_view name :
       {"next_optimizer_state", "next_neuron_reset_ledger"}) {
    outputs +=
        "," + output_declaration(name, state_contract, "application/json");
  }
  return test_support::populated_request_json(
      "train-step", fixture.configuration, execution(bf16), fixture.inputs,
      outputs);
}

/** Writes the request and every input at its declared path. */
inline void
retain(const std::filesystem::path &directory, std::string_view request_bytes,
       std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  process_test_support::retain_request(directory, request_bytes, inputs);
}

[[nodiscard]] inline const ::kamerton::artifacts::ArtifactPayload &
named(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
      std::string_view name) {
  return process_test_support::named_input(inputs, name);
}

struct LoadedOwnerAndState final {
  ::kamerton::configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine owner;
  optimizer::OptimizerStateAndLedger state;
};

[[nodiscard]] inline LoadedOwnerAndState load_owner_and_state(
    const std::string &configuration_text,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto admitted = engine::test_support::admit_payload(configuration_text);
  const auto &parameters =
      process_test_support::named_input(inputs, "parameters");
  auto owner = engine::load_parameters(admitted, parameters.bytes(),
                                       parameters.reference().sha256());
  const auto &descriptor =
      process_test_support::named_input(inputs, "optimizer_state");
  const optimizer::OptimizerStateArtifactPayloads payloads(
      process_test_support::copy_bytes(descriptor.bytes()),
      process_test_support::copy_bytes(process_test_support::named_input(
                                           inputs, "optimizer_state_tensorpack")
                                           .bytes()),
      process_test_support::copy_bytes(
          process_test_support::named_input(inputs, "neuron_reset_ledger")
              .bytes()));
  auto state = optimizer::load_state(
      admitted, owner.parameter_registry(), payloads,
      optimizer::PayloadIdentity(descriptor.bytes().size(),
                                 descriptor.reference().sha256()));
  return {.configuration = std::move(admitted),
          .owner = std::move(owner),
          .state = std::move(state)};
}

// TensorView borrows the caller's vector, so temporaries stay rejected.
::kamerton::dtypes::TensorView<float>
input_tensor_view(std::vector<float> &&values, std::uint32_t width) = delete;

[[nodiscard]] inline ::kamerton::dtypes::TensorView<float>
input_tensor_view(const std::vector<float> &values, std::uint32_t width) {
  return ::kamerton::dtypes::TensorView<float>::contiguous(
      values, ::kamerton::configuration::TensorShape(
                  std::array<std::uint64_t, 2U>{1U, width}));
}

::kamerton::dtypes::TensorView<float>
regression_target_view(std::vector<float> &&regression) = delete;

[[nodiscard]] inline ::kamerton::dtypes::TensorView<float>
regression_target_view(const std::vector<float> &regression) {
  return ::kamerton::dtypes::TensorView<float>::contiguous(
      regression,
      ::kamerton::configuration::TensorShape(
          std::array<std::uint64_t, 2U>{1U, regression_targets.size()}));
}

[[nodiscard]] inline const std::array<TrainingCase, 3U> &
standard_training_cases() {
  static constexpr std::array<TrainingCase, 3U> cases{
      TrainingCase{.bf16 = true,
                   .loss = "mean_squared_error",
                   .optimizer = "adamw32",
                   .width = 16U},
      TrainingCase{.bf16 = true,
                   .loss = "softmax_cross_entropy",
                   .optimizer = "adamw32",
                   .width = 16U},
      TrainingCase{.bf16 = true,
                   .loss = "mean_squared_error",
                   .optimizer = "hybrid_blockwise_adamw8bit",
                   .width = 64U}};
  return cases;
}

} // namespace kamerton::hip::runner::train_step_test_support

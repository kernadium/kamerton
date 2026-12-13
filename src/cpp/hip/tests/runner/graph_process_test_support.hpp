#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../engine/engine_test_support.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "process_test_support.hpp"
#include "runner_test_support.hpp"

/** Ordinary gfx1151 request fixtures and their direct host reference inputs. */
namespace kamerton::hip::runner::graph_process_test_support {

inline constexpr std::uint32_t default_input_width = 8U;
inline constexpr std::uint32_t default_model_width = 8U;
inline constexpr std::uint32_t default_intermediate_width = 16U;
inline constexpr std::uint32_t default_output_width = 2U;
inline constexpr std::uint32_t exact_graph_width = 16U;

[[nodiscard]] inline std::string execution(bool bf16) {
  return test_support::hip_execution_json(bf16);
}

/** The admitted gfx1151 bf16 execution identity for the same request shape. */
[[nodiscard]] inline std::string device_execution() { return execution(true); }

[[nodiscard]] inline std::string configuration(bool bf16,
                                               std::string_view loss) {
  return "{\"contract_id\":\"kamerton:configuration:1.0\",\"execution_"
         "configuration\":" +
         execution(bf16) +
         R"(,"model_configuration":{"block_count":2,"input_width":8,"intermediate_width":16,"model_width":8,"output_bias":true,"output_width":2,"rms_epsilon":9.5367431640625e-7},"optimizer_configuration":null,"workload_configuration":{"batch_size":1,"loss_identity":)" +
         (loss.empty() ? "null" : "\"" + std::string(loss) + "\"") + "}}";
}

[[nodiscard]] inline std::string output_declaration(std::string_view name) {
  return test_support::output_declaration(
      name, "kamerton:tensorpack:1.0",
      "application/vnd.kamerton.tensorpack.v1");
}

[[nodiscard]] inline std::string
request_json(bool bf16, std::string_view loss,
             std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto outputs = output_declaration("output") +
                       (loss.empty() ? "" : "," + output_declaration("loss"));
  return test_support::populated_request_json(
      "forward", configuration(bf16, loss), execution(bf16), inputs, outputs);
}

[[nodiscard]] inline std::vector<::kamerton::artifacts::ArtifactPayload>
inputs_for(bool bf16, std::string_view loss) {
  namespace native = engine::test_support;
  namespace process = process_test_support;
  const auto owner =
      engine::initialize(native::admit_payload(configuration(bf16, loss)),
                         native::initialization(7U));
  const auto parameters = engine::dump_state(owner);
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  inputs.push_back(process::tensor_input(
      "parameters", {parameters.bytes().begin(), parameters.bytes().end()}));
  const std::array<float, default_input_width> values{
      1.001F, -0.501F, 0.25F, -0.125F, 0.75F, -0.375F, 0.5F, -0.25F};
  const std::array input_record{
      process::record<float>("input", values, {1U, default_input_width})};
  inputs.push_back(process::tensor_input(
      "input", tensorpack::write_tensor_pack(input_record, process::budget)));
  if (!loss.empty()) {
    if (loss == "mean_squared_error") {
      const std::array<float, 2U> targets{0.123F, -0.456F};
      const std::array target_record{
          process::record<float>("target", targets, {1U, 2U})};
      inputs.push_back(process::tensor_input(
          "target",
          tensorpack::write_tensor_pack(target_record, process::budget)));
    } else {
      const std::array<std::uint32_t, 1U> targets{1U};
      const std::array target_record{
          process::record<std::uint32_t>("target", targets, {1U})};
      inputs.push_back(process::tensor_input(
          "target",
          tensorpack::write_tensor_pack(target_record, process::budget)));
    }
  }
  return inputs;
}

inline void
retain_request(const std::filesystem::path &directory, std::string_view request,
               std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  process_test_support::retain_request(directory, request, inputs);
}

/** The same request with forward outputs replaced by the backward pair. */
[[nodiscard]] inline std::string as_backward(std::string request,
                                             std::string_view loss) {
  namespace native = engine::test_support;
  if (loss.empty()) {
    throw std::runtime_error("backward fixtures require a loss");
  }
  native::replace_once(request, "\"verb\":\"forward\"",
                       "\"verb\":\"backward\"");
  native::replace_once(
      request, output_declaration("output") + "," + output_declaration("loss"),
      output_declaration("backward_output") + "," +
          output_declaration("gradient_snapshot"));
  return request;
}

[[nodiscard]] inline std::string backward_request(
    bool bf16, std::string_view loss,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  return as_backward(request_json(bf16, loss, inputs), loss);
}

/** Existing device-fixture call sites already bind the gfx1151 identity. */
[[nodiscard]] inline std::string on_device(std::string request) {
  return request;
}

/** Forward request for a replaced graph configuration (bf16 identity). */
[[nodiscard]] inline std::string
graph_request(std::string_view loss,
              std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
              std::string_view graph_configuration) {
  namespace native = engine::test_support;
  auto request = request_json(true, loss, inputs);
  native::replace_once(request, configuration(true, loss), graph_configuration);
  return request;
}

struct ExactGraphFixture final {
  std::string graph_configuration;
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  std::array<float, 2U> expected_output;
  float expected_loss;
};

[[nodiscard]] inline ExactGraphFixture
exact_graph_fixture(std::string_view loss) {
  namespace native = engine::test_support;
  namespace process = process_test_support;
  // Given: an independent exact symmetric width-16 graph KAT. Every internal
  // projection is a scaled 16x16 identity so every channel is identical and
  // every intermediate value is exact in BF16 (width >= 8 keeps every FP32
  // weight-gradient product inside hipBLASLt on gfx1151). epsilon=3 and
  // scales=2 make RMSNorm(1)=1 and RMSNorm(-1)=-1. Block 0 has up=2*I,
  // gate=128*I, SwiGLU=256, down=-2^-7*I, so residual=-1. Block 1 has
  // gate=-128, sigmoid=0 and delta=0, leaving -1 across all 16 lanes. With
  // head weights [0.125, -0.25] per lane and bias [-1, 0.5], the head yields
  // [-3, 4.5] (and [2^26, 2^26] for softmax).
  auto inputs = inputs_for(true, loss);
  auto graph_configuration = configuration(true, loss);
  native::replace_once(graph_configuration, "\"input_width\":8",
                       "\"input_width\":16");
  native::replace_once(graph_configuration, "\"model_width\":8",
                       "\"model_width\":16");
  native::replace_once(graph_configuration, "9.5367431640625e-7", "3");
  const auto initialized = engine::initialize(
      native::admit_payload(graph_configuration), native::initialization(7U));
  const auto dump = engine::dump_state(initialized);
  const auto original = tensorpack::read_tensor_pack(
      dump.bytes(), dump.artifact().sha256(), process::budget);
  std::vector<tensorpack::TensorRecord> parameters(original.records().begin(),
                                                   original.records().end());
  const bool cross_entropy = loss == "softmax_cross_entropy";
  const std::array<float, 2U> expected_output =
      cross_entropy ? std::array<float, 2U>{67108864.0F, 67108864.0F}
                    : std::array<float, 2U>{-3.0F, 4.5F};
  const auto scaled_identity = [](float diagonal) {
    std::vector<float> values(
        static_cast<std::size_t>(exact_graph_width) * exact_graph_width, 0.0F);
    for (std::size_t index = 0U; index < exact_graph_width; ++index) {
      values[(index * exact_graph_width) + index] = diagonal;
    }
    return values;
  };
  for (auto &tensor : parameters) {
    if (tensor.name() == "output_projection.weight") {
      std::vector<float> weights(2U *
                                 static_cast<std::size_t>(exact_graph_width));
      for (std::size_t col = 0U; col < exact_graph_width; ++col) {
        weights[col] = 0.125F;
        weights[exact_graph_width + col] = cross_entropy ? -0.125F : -0.25F;
      }
      tensor = process::record<float>(tensor.name(), weights,
                                      {2U, exact_graph_width});
    } else if (tensor.name() == "output_projection.bias") {
      const auto bias =
          cross_entropy ? expected_output : std::array<float, 2U>{-1.0F, 0.5F};
      tensor = process::record<float>(tensor.name(), bias, {2U});
    } else if (tensor.name().ends_with("normalization_scale")) {
      const std::vector<float> values(exact_graph_width, 2.0F);
      tensor =
          process::record<float>(tensor.name(), values, {exact_graph_width});
    } else {
      float diagonal = 2.0F;
      if (tensor.name() == "input_projection.weight") {
        diagonal = 1.0F;
      } else if (tensor.name().ends_with("gate_projection.weight")) {
        diagonal = 128.0F;
      } else if (tensor.name().ends_with("down_projection.weight")) {
        diagonal = -0.0078125F;
      }
      const auto values = scaled_identity(diagonal);
      tensor = process::record<float>(
          tensor.name(), values,
          std::vector<std::uint64_t>(tensor.shape().begin(),
                                     tensor.shape().end()));
    }
  }
  inputs.front() = process::tensor_input(
      "parameters", tensorpack::write_tensor_pack(parameters, process::budget));
  const std::vector<float> source(exact_graph_width, 1.0F);
  const std::array source_records{
      process::record<float>("input", source, {1U, exact_graph_width})};
  inputs[1U] = process::tensor_input(
      "input", tensorpack::write_tensor_pack(source_records, process::budget));
  if (loss == "mean_squared_error") {
    const std::array<float, 2U> zeros{};
    const std::array records{process::record<float>("target", zeros, {1U, 2U})};
    inputs.back() = process::tensor_input(
        "target", tensorpack::write_tensor_pack(records, process::budget));
  }
  return {.graph_configuration = std::move(graph_configuration),
          .inputs = std::move(inputs),
          .expected_output = expected_output,
          .expected_loss =
              cross_entropy ? std::bit_cast<float>(0x3f317218U) : 14.625F};
}

} // namespace kamerton::hip::runner::graph_process_test_support

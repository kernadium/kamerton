// source-exception: rules=SOURCE_MODULE_SIZE; reason=One fixture; owner=HIP
// One ordinary GPU backward fixture joins exact words, threshold repeatability,
// phase-isolated native composition and report-last refusal cases. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "../training/train_step_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

// Physical gfx1151 backward process tests. Every device child process runs to
// completion before the next starts. Native parity is synchronous too; no
// parent numerical work executes while a child is running. Later GPU-only
// ordinary fixtures follow the same synchronous process helper.

namespace {
namespace runner = kamerton::hip::runner;
namespace json = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace graph = runner::graph_process_test_support;
using native::expect;
using process::maximum_artifact_bytes;
using process::published;

struct ProcessRun final {
  std::filesystem::path directory;
  int exit_code;
};

[[nodiscard]] ProcessRun
run_backward(std::string_view request,
             std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  const auto directory = process::case_directory("gpu-backward");
  graph::retain_request(directory, request, inputs);
  return {.directory = directory,
          .exit_code = process::run_executable(directory, "backward")};
}

[[nodiscard]] json::JsonValue report(const std::filesystem::path &directory) {
  return json::parse_protocol_json(::kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", maximum_artifact_bytes));
}

namespace pack = kamerton::tensorpack;
namespace support = runner::test_support;
namespace training = runner::train_step_test_support;

/** Exact published bytes of both backward outputs, repeated or compared. */
void expect_same_outputs(const std::filesystem::path &first,
                         const std::filesystem::path &second,
                         std::string_view message) {
  for (const std::string_view name : {"backward_output", "gradient_snapshot"}) {
    CAPTURE(name);
    expect(published(first, name) == published(second, name), message);
  }
}

[[nodiscard]] float word_at(std::span<const std::byte> payload,
                            std::size_t index) {
  expect((index + 1U) * 4U <= payload.size(),
         "expected backward element is outside its record");
  std::uint32_t word = 0U;
  for (std::size_t byte = 0U; byte < 4U; ++byte) {
    word |= std::to_integer<std::uint32_t>(payload[(index * 4U) + byte])
            << (byte * 8U);
  }
  return std::bit_cast<float>(word);
}

[[nodiscard]] float bf16_word_at(std::span<const std::byte> payload,
                                 std::size_t index) {
  expect((index + 1U) * 2U <= payload.size(),
         "expected bf16 backward element is outside its record");
  const auto bits = static_cast<std::uint16_t>(
      std::to_integer<std::uint16_t>(payload[index * 2U]) |
      (std::to_integer<std::uint16_t>(payload[(index * 2U) + 1U]) << 8U));
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

[[nodiscard]] float value(const pack::TensorPack &tensor_pack,
                          std::string_view name, std::size_t index) {
  const auto *record = tensor_pack.find(name);
  expect(record != nullptr && record->element_data_type() ==
                                  kamerton::dtypes::ElementDataType::binary32,
         "expected fp32 backward record is absent");
  return word_at(record->payload(), index);
}

struct ScalarExpectation final {
  std::string_view record;
  float expected;
};

struct PairExpectation final {
  std::string_view record;
  std::array<float, 2U> expected;
};

struct ExactBackwardWords final {
  float loss;
  float input_gradient;
  std::span<const ScalarExpectation> scalar_gradients;
  std::span<const std::string_view> zero_gradients;
  std::span<const PairExpectation> pair_gradients;
};

void expect_words(const std::filesystem::path &directory,
                  const ExactBackwardWords &words) {
  const auto backward = process::output_pack(directory, "backward_output");
  const auto gradients = process::output_pack(directory, "gradient_snapshot");
  const auto verify_all = [](const pack::TensorPack &tensor_pack,
                             std::string_view record, float expected) {
    CAPTURE(record);
    const auto *entry = tensor_pack.find(record);
    expect(entry != nullptr &&
               entry->element_data_type() ==
                   kamerton::dtypes::ElementDataType::binary32 &&
               entry->payload().size() >= 4U &&
               (entry->payload().size() % 4U) == 0U,
           "expected fp32 backward record is absent");
    const std::size_t count = entry->payload().size() / 4U;
    for (std::size_t index = 0U; index < count; ++index) {
      CAPTURE(index);
      // Value equality: a derivation fixes magnitudes; exact self-repetition is
      // checked on the published bytes beside it.
      expect(word_at(entry->payload(), index) == expected,
             "device backward word differs from its independent derivation");
    }
  };
  verify_all(backward, "loss", words.loss);
  const auto *input_grad = backward.find("input_gradient");
  expect(input_grad != nullptr &&
             input_grad->element_data_type() ==
                 kamerton::dtypes::ElementDataType::bfloat16 &&
             input_grad->payload().size() == graph::exact_graph_width * 2U,
         "expected bf16 input_gradient record is absent");
  for (std::size_t index = 0U; index < graph::exact_graph_width; ++index) {
    CAPTURE(index);
    expect(bf16_word_at(input_grad->payload(), index) == words.input_gradient,
           "device backward bf16 input_gradient differs from derivation");
  }
  for (const auto &entry : words.scalar_gradients) {
    verify_all(gradients, entry.record, entry.expected);
  }
  for (const auto record : words.zero_gradients) {
    verify_all(gradients, record, 0.0F);
  }
  for (const auto &entry : words.pair_gradients) {
    CAPTURE(entry.record);
    const auto *record = gradients.find(entry.record);
    expect(record != nullptr &&
               record->element_data_type() ==
                   kamerton::dtypes::ElementDataType::binary32 &&
               (record->payload().size() % 8U) == 0U &&
               !record->payload().empty(),
           "expected fp32 pair backward record is absent");
    const std::size_t row_width = record->payload().size() / 8U;
    for (std::size_t row = 0U; row < 2U; ++row) {
      for (std::size_t col = 0U; col < row_width; ++col) {
        CAPTURE(row);
        CAPTURE(col);
        expect(word_at(record->payload(), (row * row_width) + col) ==
                   entry.expected[row],
               "device backward pair word differs from independent derivation");
      }
    }
  }
}

// Independent derivation for exact_graph_fixture (symmetric width 16, scaled
// identity projections, epsilon=3, scales=2, r=1/sqrt(1+3)=1/2 at every
// |residual|=1, gates +-128 saturate sigmoid to 1 and 0) with a zero MSE
// target. dL/dy=(y-t)*2/2=[-3,4.5]; the head has W_out rows [0.125, -0.25],
// giving dW_out=dy*(-1)=[3,-4.5] per column, dbias=dy, and
// dn_final=0.125*-3+(-0.25)*4.5=-1.5 per lane. Final RMSNorm:
// dscale=-1.5*-1*r=0.75, dh2=s*dn*r*(1-r^2*h^2)=-1.5*0.75=-1.125. Block 1
// (sigmoid 0) contributes zero, so dh1=-1.125. Block 0:
// dgated=-1.125/-128=0.0087890625, dW_down=-1.125*256=-288,
// dup=dgated*silu(128)=1.125, dgate=dgated*up*silu'(128)=0.017578125,
// dW_up=1.125, dW_gate=0.017578125, dn0=2*1.125+128*0.017578125=4.5,
// dscale0=4.5*r=2.25, branch=2*4.5*r*0.75=3.375,
// dh0=-1.125+3.375=2.25=dW_in=dX.
constexpr std::array<ScalarExpectation, 6U> mse_nonzero_scalars{{
    {"input_projection.weight", 2.25F},
    {"blocks.00000000.normalization_scale", 2.25F},
    {"blocks.00000000.up_projection.weight", 1.125F},
    {"blocks.00000000.gate_projection.weight", 0.017578125F},
    {"blocks.00000000.down_projection.weight", -288.0F},
    {"final_normalization.normalization_scale", 0.75F},
}};
constexpr std::array<std::string_view, 4U> mse_zero_gradients{
    "blocks.00000001.normalization_scale",
    "blocks.00000001.up_projection.weight",
    "blocks.00000001.gate_projection.weight",
    "blocks.00000001.down_projection.weight",
};
constexpr std::array<PairExpectation, 2U> mse_pairs{{
    {"output_projection.weight", {3.0F, -4.5F}},
    {"output_projection.bias", {-3.0F, 4.5F}},
}};
constexpr ExactBackwardWords exact_mse_words{
    .loss = 14.625F,
    .input_gradient = 2.25F,
    .scalar_gradients = mse_nonzero_scalars,
    .zero_gradients = mse_zero_gradients,
    .pair_gradients = mse_pairs,
};

// Softmax at equal logits 2^26 (head weights [0.125,-0.125] per lane, bias
// [2^26,2^26]): p=[1/2,1/2], class 1, so dlogits=[1/2,-1/2],
// dW_out=dlogits*(-1)=[-1/2,1/2] per column, dbias=dlogits, and
// dn_final=0.125*(1/2)+(-0.125)*(-1/2)=0.125 per lane (scaling every earlier
// gradient by -1/12 relative to the MSE derivation). The loss is the retained
// log(2) word.
constexpr std::array<ScalarExpectation, 6U> softmax_nonzero_scalars{{
    {"input_projection.weight", -0.1875F},
    {"blocks.00000000.normalization_scale", -0.1875F},
    {"blocks.00000000.up_projection.weight", -0.09375F},
    {"blocks.00000000.gate_projection.weight", -0.00146484375F},
    {"blocks.00000000.down_projection.weight", 24.0F},
    {"final_normalization.normalization_scale", -0.0625F},
}};
constexpr std::array<PairExpectation, 2U> softmax_pairs{{
    {"output_projection.weight", {-0.5F, 0.5F}},
    {"output_projection.bias", {0.5F, -0.5F}},
}};
constexpr ExactBackwardWords exact_softmax_words{
    .loss = std::bit_cast<float>(0x3f317218U),
    .input_gradient = -0.1875F,
    .scalar_gradients = softmax_nonzero_scalars,
    .zero_gradients = mse_zero_gradients,
    .pair_gradients = softmax_pairs,
};

TEST_CASE("Should publish exact device backward words when an exact graph "
          "reverses on gfx1151") {
  for (const std::string_view loss :
       {"mean_squared_error", "softmax_cross_entropy"}) {
    CAPTURE(loss);
    // Given: the exact dyadic graph, where every operation is exact in BF16,
    // so the device route and the independent derivation must agree.
    const auto fixture = graph::exact_graph_fixture(loss);
    const auto request = graph::as_backward(
        graph::graph_request(loss, fixture.inputs, fixture.graph_configuration),
        loss);
    // When: the device route runs twice in separate processes.
    const auto first = run_backward(request, fixture.inputs);
    const auto second = run_backward(request, fixture.inputs);
    expect(first.exit_code == 0 && second.exit_code == 0,
           "exact backward process failed");
    // Then: independent words and execution self-repetition match.
    expect_words(first.directory, loss == "mean_squared_error"
                                      ? exact_mse_words
                                      : exact_softmax_words);
    expect_same_outputs(first.directory, second.directory,
                        "device backward is not bitwise self-repeatable");
    const auto text = native::text(::kamerton::artifacts::read_bounded_file(
        first.directory / "outputs/report.json", maximum_artifact_bytes));
    expect(text.contains("\"backend_id\":\"rocm_hip\"") &&
               text.contains("\"producer_verb\":\"backward\""),
           "device backward report identity changed");
  }
}

TEST_CASE("Should repeat device backward bytes when realistic width-eight "
          "graphs reverse on gfx1151") {
  // Given: seed-7 parameters and non-dyadic inputs on the admitted BF16 route.
  for (const std::string_view loss :
       {"mean_squared_error", "softmax_cross_entropy"}) {
    CAPTURE(loss);
    const auto inputs = graph::inputs_for(true, loss);
    const auto request = graph::backward_request(true, loss, inputs);
    // When: two independent processes execute the same authenticated request.
    const auto first = run_backward(request, inputs);
    const auto second = run_backward(request, inputs);
    // Then: both publish identical backward records.
    expect(first.exit_code == 0 && second.exit_code == 0,
           "realistic backward process failed");
    expect_same_outputs(first.directory, second.directory,
                        "realistic device backward is not self-repeatable");
  }
}

/** 257 inputs, 300 model and 301 intermediate lanes: the 256-lane device
 * RMSNorm workgroup folds two columns into lanes 0..43 and the batch of three
 * makes every parameter-gradient reduction nontrivial. */
[[nodiscard]] std::string threshold_configuration() {
  auto text = graph::configuration(true, "mean_squared_error");
  native::replace_once(text, "\"input_width\":8", "\"input_width\":257");
  native::replace_once(text, "\"model_width\":8", "\"model_width\":300");
  native::replace_once(text, "\"intermediate_width\":16",
                       "\"intermediate_width\":301");
  native::replace_once(text, "\"output_width\":2", "\"output_width\":3");
  native::replace_once(text, "\"batch_size\":1", "\"batch_size\":3");
  return text;
}

[[nodiscard]] std::vector<::kamerton::artifacts::ArtifactPayload>
threshold_inputs() {
  const auto owner = kamerton::hip::engine::initialize(
      native::admit_payload(threshold_configuration()),
      native::initialization(11U));
  const auto parameters = kamerton::hip::engine::dump_state(owner);
  // 3 batch rows x 257 input features.
  std::vector<float> values(std::size_t{3U} * std::size_t{257U});
  for (std::size_t index = 0U; index < values.size(); ++index) {
    values[index] =
        static_cast<float>(static_cast<int>(index % 9U) - 4) * 0.125F;
  }
  const std::array<float, 9U> targets{0.5F,  -0.25F, 1.0F,  0.75F, 0.0F,
                                      -1.0F, 0.25F,  -0.5F, 2.0F};
  const std::array input{process::record<float>("input", values, {3U, 257U})};
  const std::array target{process::record<float>("target", targets, {3U, 3U})};
  const pack::ResourceBudget large{.maximum_file_bytes = maximum_artifact_bytes,
                                   .maximum_tensor_count = 32U,
                                   .maximum_total_payload_bytes =
                                       maximum_artifact_bytes};
  return {
      process::tensor_input(
          "parameters", {parameters.bytes().begin(), parameters.bytes().end()}),
      process::tensor_input("input", pack::write_tensor_pack(input, large)),
      process::tensor_input("target", pack::write_tensor_pack(target, large))};
}

[[nodiscard]] std::string threshold_device_request(
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  auto request = graph::backward_request(true, "mean_squared_error", inputs);
  native::replace_once(request,
                       graph::configuration(true, "mean_squared_error"),
                       threshold_configuration());
  return graph::on_device(request);
}

TEST_CASE("Should repeat device backward bits when a threshold-crossing graph "
          "reverses on gfx1151") {
  // Given: widths beyond the 256-lane device reduction and a batch of three.
  const auto inputs = threshold_inputs();
  const auto request = threshold_device_request(inputs);
  // When: two distinct device processes execute the same request.
  const auto first = run_backward(request, inputs);
  const auto second = run_backward(request, inputs);
  // Then: the selected route repeats bit for bit for this request.
  expect(first.exit_code == 0 && second.exit_code == 0,
         "threshold device backward failed");
  expect_same_outputs(first.directory, second.directory,
                      "threshold device backward is not self-repeatable");
  const pack::ResourceBudget large{.maximum_file_bytes = maximum_artifact_bytes,
                                   .maximum_tensor_count = 32U,
                                   .maximum_total_payload_bytes =
                                       maximum_artifact_bytes};
  const auto bytes = published(first.directory, "gradient_snapshot");
  const auto gradients =
      pack::read_tensor_pack(bytes, pack::hash_tensor_pack(bytes), large);
  // Input projection, final normalization scale, output weight and output
  // bias, plus four parameters in each of the two blocks.
  constexpr std::size_t parameter_count = 4U + (4U * 2U);
  expect(gradients.records().size() == parameter_count,
         "threshold gradient snapshot omits a parameter role");
}

[[nodiscard]] std::string
refusal_request(std::string_view case_id,
                std::vector<::kamerton::artifacts::ArtifactPayload> &inputs) {
  const bool softmax = case_id == "class_out_of_range";
  const std::string_view loss =
      softmax ? "softmax_cross_entropy" : "mean_squared_error";
  inputs = graph::inputs_for(true, loss);
  if (softmax) {
    const std::array<std::uint32_t, 1U> classes{2U};
    const std::array target{
        process::record<std::uint32_t>("target", classes, {1U})};
    inputs.back() = process::tensor_input(
        "target", pack::write_tensor_pack(target, process::budget));
  } else if (case_id == "nonfinite_input") {
    std::array<float, graph::default_input_width> values{};
    values.fill(1.0F);
    values.front() = std::bit_cast<float>(0x7fc00000U);
    const std::array input{process::record<float>(
        "input", values, {1U, graph::default_input_width})};
    inputs[1U] = process::tensor_input(
        "input", pack::write_tensor_pack(input, process::budget));
  }
  if (case_id == "producer_report") {
    inputs.push_back(training::json_input(
        "parameter_state_report",
        ::kamerton::contracts::protocol::engine_protocol_contract_id,
        support::bytes("{}")));
  }
  auto request = graph::on_device(graph::backward_request(true, loss, inputs));
  if (case_id == "fp32_identity") {
    // A complete fp32 gfx1151 request: only the BF16 vendor route is admitted.
    const auto fp32 = graph::execution(false);
    native::replace_once(request, graph::device_execution(), fp32);
    native::replace_once(request, graph::device_execution(), fp32);
  }
  return request;
}

struct RefusalRow final {
  std::string_view case_id;
  int exit_code;
  std::string_view reason;
};

TEST_CASE("Should publish no device gradients when a gfx1151 backward request "
          "is unsupported or invalid") {
  const std::array rows{RefusalRow{.case_id = "fp32_identity",
                                   .exit_code = 2,
                                   .reason = "invalid_execution"},
                        RefusalRow{.case_id = "producer_report",
                                   .exit_code = 4,
                                   .reason = "invalid_optimizer_artifact"},
                        RefusalRow{.case_id = "class_out_of_range",
                                   .exit_code = 2,
                                   .reason = "target_mismatch"},
                        RefusalRow{.case_id = "nonfinite_input",
                                   .exit_code = 3,
                                   .reason = "non_finite"}};
  for (const auto &row : rows) {
    CAPTURE(row.case_id);
    // Given: one otherwise ordinary gfx1151 backward request with one defect.
    std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
    const auto request = refusal_request(row.case_id, inputs);
    // When: the ordinary executable admits and executes it.
    const auto run = run_backward(request, inputs);
    // Then: only the classified failure report is published; a bf16 request
    // is never computed in fp32 and no refusal becomes a success.
    expect(run.exit_code == row.exit_code, "device refusal exit differs");
    const auto document = report(run.directory);
    const auto &object = json::require_object(document, "report");
    const auto &error = json::require_object(
        json::required(object, "error", "report"), "error");
    expect(json::require_string(json::required(error, "reason_code", "error"),
                                "reason") == row.reason,
           "device refusal reason differs");
    expect(
        !std::filesystem::exists(run.directory / "outputs/backward_output") &&
            !std::filesystem::exists(run.directory /
                                     "outputs/gradient_snapshot"),
        "a refused device backward published gradients");
  }
}

// ---- Native/process parity: keep this the last test case of the file. ----

namespace backend = kamerton::hip::backend;
namespace engine = kamerton::hip::engine;
namespace configuration = kamerton::configuration;
namespace data = kamerton::dtypes;

[[nodiscard]] data::TensorView<float>
parameter_view(const engine::InitializedEngine &owner,
               configuration::GraphParameterRole role,
               std::optional<std::uint32_t> block = std::nullopt) {
  for (const auto &entry : owner.parameter_registry().entries()) {
    if (entry.descriptor().graph_role() == role &&
        entry.descriptor().block_ordinal() == block) {
      return entry.tensor().view();
    }
  }
  throw std::runtime_error("native parity parameter is absent");
}

[[nodiscard]] const data::OwnedTensor<float> &
native_gradient(const backend::DeviceGraphLossBackwardResult &result,
                const configuration::ParameterShapeDescriptor &descriptor) {
  using Role = configuration::GraphParameterRole;
  const auto block = descriptor.block_ordinal().value_or(0U);
  switch (descriptor.graph_role()) {
  case Role::input_projection_weight:
    return result.input_projection_weight_gradient;
  case Role::block_normalization_scale:
    return result.blocks.at(block).normalization_scale_gradient;
  case Role::block_up_projection_weight:
    return result.blocks.at(block).up_projection_weight_gradient;
  case Role::block_gate_projection_weight:
    return result.blocks.at(block).gate_projection_weight_gradient;
  case Role::block_down_projection_weight:
    return result.blocks.at(block).down_projection_weight_gradient;
  case Role::final_normalization_scale:
    return result.final_normalization_scale_gradient;
  case Role::output_projection_weight:
    return result.output_projection_weight_gradient;
  case Role::output_projection_bias:
    if (result.output_projection_bias_gradient.has_value()) {
      return *result.output_projection_bias_gradient;
    }
    break;
  }
  throw std::runtime_error("native parity gradient is absent");
}

void expect_record_words(const pack::TensorPack &published_pack,
                         std::string_view name,
                         const data::OwnedTensor<float> &expected) {
  CAPTURE(name);
  const auto *record = published_pack.find(name);
  expect(record != nullptr &&
             record->payload().size() == expected.values().size() * 4U,
         "native parity record is absent or has another extent");
  for (std::size_t index = 0U; index < expected.values().size(); ++index) {
    expect(
        value(published_pack, name, index) == expected.values()[index] &&
            std::bit_cast<std::uint32_t>(value(published_pack, name, index)) ==
                std::bit_cast<std::uint32_t>(expected.values()[index]),
        "process backward word differs from the native device composition");
  }
}

void expect_bf16_record_words(const pack::TensorPack &published_pack,
                              std::string_view name,
                              const data::OwnedTensor<float> &expected) {
  CAPTURE(name);
  const auto *record = published_pack.find(name);
  expect(record != nullptr &&
             record->element_data_type() ==
                 kamerton::dtypes::ElementDataType::bfloat16 &&
             record->payload().size() == expected.values().size() * 2U,
         "native parity bf16 record is absent or has another extent");
  for (std::size_t index = 0U; index < expected.values().size(); ++index) {
    const float observed = bf16_word_at(record->payload(), index);
    expect(std::bit_cast<std::uint32_t>(observed) ==
               std::bit_cast<std::uint32_t>(expected.values()[index]),
           "process backward bf16 word differs from the native composition");
  }
}

TEST_CASE("Should equal the native device composition when the ordinary "
          "process reverses a threshold-crossing graph on gfx1151") {
  // Given: the threshold graph; the process runs first, then the same inputs
  // execute through the device executor in this process.
  const auto inputs = threshold_inputs();
  const auto run = run_backward(threshold_device_request(inputs), inputs);
  expect(run.exit_code == 0, "threshold device backward failed");
  const auto device_admitted = native::admit_payload(threshold_configuration());
  const auto &admitted = device_admitted;
  const auto owner =
      engine::load_parameters(device_admitted, inputs.front().bytes(),
                              inputs.front().reference().sha256());
  const pack::ResourceBudget large{.maximum_file_bytes = maximum_artifact_bytes,
                                   .maximum_tensor_count = 32U,
                                   .maximum_total_payload_bytes =
                                       maximum_artifact_bytes};
  const auto input_pack = pack::read_tensor_pack(
      inputs[1U].bytes(), inputs[1U].reference().sha256(), large);
  const auto target_pack = pack::read_tensor_pack(
      inputs[2U].bytes(), inputs[2U].reference().sha256(), large);
  const auto decode = [](const pack::TensorRecord &record) {
    std::vector<float> values(record.payload().size() / 4U);
    for (std::size_t index = 0U; index < values.size(); ++index) {
      values[index] = word_at(record.payload(), index);
    }
    return values;
  };
  const auto input_values = decode(input_pack.records().front());
  const auto target_values = decode(target_pack.records().front());
  using Role = configuration::GraphParameterRole;
  std::vector<backend::DeviceResidualBlockParameters> blocks;
  blocks.reserve(2U);
  for (std::uint32_t ordinal = 0U; ordinal < 2U; ++ordinal) {
    blocks.push_back(
        {.normalization_scale =
             parameter_view(owner, Role::block_normalization_scale, ordinal),
         .up_projection_weight =
             parameter_view(owner, Role::block_up_projection_weight, ordinal),
         .gate_projection_weight =
             parameter_view(owner, Role::block_gate_projection_weight, ordinal),
         .down_projection_weight = parameter_view(
             owner, Role::block_down_projection_weight, ordinal)});
  }
  const backend::DeviceGraphLossForwardRequest request{
      .graph =
          {.graph = {.graph = {.input = data::TensorView<float>::contiguous(
                                   input_values,
                                   ::kamerton::configuration::TensorShape(
                                       std::array<std::uint64_t, 2U>{3U,
                                                                     257U})),
                               .input_projection_weight = parameter_view(
                                   owner, Role::input_projection_weight),
                               .blocks = blocks,
                               .rms_epsilon = admitted.model_configuration()
                                                  .rms_epsilon()},
                     .final_normalization_scale = parameter_view(
                         owner, Role::final_normalization_scale)},
           .output_projection_weight =
               parameter_view(owner, Role::output_projection_weight),
           .output_projection_bias =
               parameter_view(owner, Role::output_projection_bias)},
      .loss_identity = configuration::LossIdentity::mean_squared_error,
      .target = data::TensorView<float>::contiguous(
          target_values, ::kamerton::configuration::TensorShape(
                             std::array<std::uint64_t, 2U>{3U, 3U}))};
  // When: the native device executor reverses the same graph in-process.
  backend::HipDeviceExecutor executor;
  auto forward = executor.graph_loss_forward(
      request, device_admitted.execution_configuration());
  const auto loss = forward.loss();
  const auto result = executor.graph_loss_backward(
      forward, device_admitted.execution_configuration());
  // Then: every published word equals the native device composition, which
  // ran on gfx1151 (a silent host substitution would fail this at width 300)
  // over the contiguous registry views with no reported materialization.
  expect(forward.route().runtime_architecture.starts_with("gfx1151") &&
             result.route.runtime_architecture.starts_with("gfx1151"),
         "native parity did not execute on gfx1151");
  expect(forward.route().layout_materialization_count == 0U &&
             result.route.layout_materialization_count == 0U &&
             result.route.contraction_policy ==
                 "provider_selected_matrix_contraction_project_"
                 "elementwise_" KAMERTON_FP_CONTRACT,
         "native device backward route evidence changed");
  const auto backward_bytes = published(run.directory, "backward_output");
  const auto backward_pack = pack::read_tensor_pack(
      backward_bytes, pack::hash_tensor_pack(backward_bytes), large);
  expect_record_words(backward_pack, "loss", loss);
  expect_bf16_record_words(backward_pack, "input_gradient",
                           result.input_gradient);
  const auto gradient_bytes = published(run.directory, "gradient_snapshot");
  const auto gradient_pack = pack::read_tensor_pack(
      gradient_bytes, pack::hash_tensor_pack(gradient_bytes), large);
  expect(gradient_pack.records().size() ==
             owner.parameter_registry().entries().size(),
         "gradient snapshot parameter inventory differs");
  for (const auto &entry : owner.parameter_registry().entries()) {
    expect_record_words(gradient_pack, entry.canonical_name(),
                        native_gradient(result, entry.descriptor()));
  }
}

} // namespace

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "producer_build.hpp"

namespace kamerton::hip::runner::forward_process_test_support {

namespace runner = kamerton::hip::runner;

namespace engine = kamerton::hip::engine;

namespace data = kamerton::dtypes;

namespace pack = kamerton::tensorpack;

namespace support = runner::test_support;

namespace native = engine::test_support;

using native::expect;

namespace process = runner::process_test_support;

using process::budget;

using process::case_directory;

using process::output_pack;

using process::record;

using process::run_executable;

using process::tensor_input;

namespace graph = runner::graph_process_test_support;

using graph::backward_request;

using graph::configuration;

using graph::inputs_for;

using graph::output_declaration;

using graph::request_json;

using graph::retain_request;

[[nodiscard]] inline double decode_record_element(const pack::TensorRecord &rec,
                                                  std::size_t index) {
  const auto payload = rec.payload();
  if (rec.element_data_type() == data::ElementDataType::binary32) {
    std::uint32_t word = 0U;
    for (std::size_t byte = 0U; byte < 4U; ++byte) {
      word |= std::to_integer<std::uint32_t>(payload[(index * 4U) + byte])
              << (byte * 8U);
    }
    return static_cast<double>(std::bit_cast<float>(word));
  }
  const std::uint32_t low = std::to_integer<std::uint32_t>(payload[index * 2U]);
  const std::uint32_t high =
      std::to_integer<std::uint32_t>(payload[(index * 2U) + 1U]);
  return static_cast<double>(std::bit_cast<float>((low | (high << 8U)) << 16U));
}

inline void expect_finite_record_values(const pack::TensorRecord &rec,
                                        std::string_view message) {
  const auto dtype = rec.element_data_type();
  if (dtype != data::ElementDataType::binary32 &&
      dtype != data::ElementDataType::bfloat16) {
    return;
  }
  const std::size_t stride = dtype == data::ElementDataType::binary32 ? 4U : 2U;
  expect(rec.payload().size() % stride == 0U, message);
  const std::size_t count = rec.payload().size() / stride;
  for (std::size_t index = 0U; index < count; ++index) {
    expect(std::isfinite(decode_record_element(rec, index)), message);
  }
}

inline void expect_finite_tensor_record(
    const pack::TensorRecord &actual, std::string_view expected_name,
    data::ElementDataType expected_dtype,
    std::span<const std::uint64_t> expected_shape, std::string_view message) {
  expect(actual.name() == expected_name &&
             actual.element_data_type() == expected_dtype &&
             std::ranges::equal(actual.shape(), expected_shape),
         message);
  expect_finite_record_values(actual, message);
}

inline void
expect_complete_backward_outputs(const std::filesystem::path &directory,
                                 bool bf16, std::string_view loss_identity) {
  const auto backward = output_pack(directory, "backward_output");
  const auto gradients = output_pack(directory, "gradient_snapshot");
  expect(backward.records().size() == 2U, "backward output inventory differs");
  const auto *loss = backward.find("loss");
  const auto *input_gradient = backward.find("input_gradient");
  if (loss == nullptr || input_gradient == nullptr) {
    throw std::runtime_error("missing backward output");
  }
  expect_finite_tensor_record(*loss, "loss", data::ElementDataType::binary32,
                              {}, "backward loss record is malformed");
  const auto input_dtype =
      bf16 ? data::ElementDataType::bfloat16 : data::ElementDataType::binary32;
  const std::array<std::uint64_t, 2U> input_shape{1U,
                                                  graph::default_input_width};
  expect_finite_tensor_record(*input_gradient, "input_gradient", input_dtype,
                              input_shape,
                              "backward input_gradient record is malformed");
  const auto admitted =
      native::admit_payload(configuration(bf16, loss_identity));
  const auto plan = ::kamerton::configuration::plan_parameter_shapes(
      admitted.model_configuration());
  expect(gradients.records().size() == plan.size(),
         "gradient snapshot omits or adds parameter roles");
  for (const auto &descriptor : plan) {
    const auto &parameter_name = descriptor.name().canonical_name();
    CAPTURE(parameter_name);
    const auto *observed = gradients.find(parameter_name);
    expect(observed != nullptr, "gradient snapshot omitted a parameter role");
    if (observed == nullptr) {
      continue;
    }
    expect_finite_tensor_record(*observed, parameter_name,
                                data::ElementDataType::binary32,
                                descriptor.shape().dimensions(),
                                "parameter gradient record is malformed");
  }
}

[[nodiscard]] inline std::vector<::kamerton::artifacts::ArtifactPayload>
exact_backward_inputs(bool bf16) {
  constexpr std::size_t width = 8U;
  std::array<float, width * width> identity{};
  for (std::size_t index = 0U; index < width; ++index) {
    identity[(index * width) + index] = 1.0F;
  }
  const std::array<float, width * width> zero_matrix{};
  std::array<float, width> ones{};
  ones.fill(1.0F);
  std::array<float, width> threes{};
  threes.fill(3.0F);
  const std::array<float, width> zero_vector{};
  const std::array parameters{
      record<float>("input_projection.weight", identity, {width, width}),
      record<float>("blocks.00000000.normalization_scale", ones, {width}),
      record<float>("blocks.00000000.up_projection.weight", zero_matrix,
                    {width, width}),
      record<float>("blocks.00000000.gate_projection.weight", zero_matrix,
                    {width, width}),
      record<float>("blocks.00000000.down_projection.weight", zero_matrix,
                    {width, width}),
      record<float>("final_normalization.normalization_scale", ones, {width}),
      record<float>("output_projection.weight", identity, {width, width}),
      record<float>("output_projection.bias", threes, {width})};
  std::array<float, width> target{};
  target.fill(bf16 ? 1.00390625F : 1.0F);
  const std::array input_record{
      record<float>("input", zero_vector, {1U, width})};
  const std::array target_record{record<float>("target", target, {1U, width})};
  std::vector<::kamerton::artifacts::ArtifactPayload> inputs;
  inputs.push_back(
      tensor_input("parameters", pack::write_tensor_pack(parameters, budget)));
  inputs.push_back(
      tensor_input("input", pack::write_tensor_pack(input_record, budget)));
  inputs.push_back(
      tensor_input("target", pack::write_tensor_pack(target_record, budget)));
  return inputs;
}

inline void expect_exact_backward_words(const std::filesystem::path &directory,
                                        bool bf16) {
  constexpr std::size_t width = 8U;
  const auto backward = output_pack(directory, "backward_output");
  const auto gradients = output_pack(directory, "gradient_snapshot");
  const std::array<float, 1U> four{4.0F};
  std::array<float, width> half{};
  half.fill(0.5F);
  const std::array<float, width> zero_vector{};
  const std::array<float, width * width> zero_matrix{};
  expect(backward.records().size() == 2U && gradients.records().size() == 8U,
         "exact backward fixture inventory differs");
  const auto *loss = backward.find("loss");
  const auto *input_gradient = backward.find("input_gradient");
  expect(loss != nullptr && *loss == record<float>("loss", four, {}),
         "independent MSE loss is not four");
  std::array<data::BFloat16, width> bfloat_half{};
  bfloat_half.fill(data::BFloat16::from_bits(0x3F00U));
  const auto expected_input =
      bf16 ? record<data::BFloat16>("input_gradient", bfloat_half, {1U, width})
           : record<float>("input_gradient", half, {1U, width});
  expect(input_gradient != nullptr && *input_gradient == expected_input,
         "independent input derivative is not one half");
  for (const auto &gradient : gradients.records()) {
    const bool bias = gradient.name() == "output_projection.bias";
    const bool matrix = gradient.name().ends_with("weight");
    const std::span<const float> expected_values =
        bias ? std::span<const float>(half)
             : (matrix ? std::span<const float>(zero_matrix)
                       : std::span<const float>(zero_vector));
    expect(gradient == record<float>(
                           gradient.name(), expected_values,
                           {gradient.shape().begin(), gradient.shape().end()}),
           "independent primary derivative differs");
  }
}

inline void
expect_parameter_snapshot_bindings(const runner::detail::JsonObject &snapshot) {
  namespace json = runner::detail;
  constexpr std::string_view inventory =
      R"([{"block_ordinal":null,"graph_role":"input_projection_weight","kind":"matrix_weight","name":"input_projection.weight","shape":["8","8"]},{"block_ordinal":"0","graph_role":"block_normalization_scale","kind":"normalization_scale","name":"blocks.00000000.normalization_scale","shape":["8"]},{"block_ordinal":"0","graph_role":"block_up_projection_weight","kind":"matrix_weight","name":"blocks.00000000.up_projection.weight","shape":["8","8"]},{"block_ordinal":"0","graph_role":"block_gate_projection_weight","kind":"matrix_weight","name":"blocks.00000000.gate_projection.weight","shape":["8","8"]},{"block_ordinal":"0","graph_role":"block_down_projection_weight","kind":"matrix_weight","name":"blocks.00000000.down_projection.weight","shape":["8","8"]},{"block_ordinal":null,"graph_role":"final_normalization_scale","kind":"normalization_scale","name":"final_normalization.normalization_scale","shape":["8"]},{"block_ordinal":null,"graph_role":"output_projection_weight","kind":"matrix_weight","name":"output_projection.weight","shape":["8","8"]},{"block_ordinal":null,"graph_role":"output_projection_bias","kind":"bias","name":"output_projection.bias","shape":["8"]}])";
  expect(json::require_string(
             json::required(snapshot, "parameter_inventory_sha256", "snapshot"),
             "parameter inventory") ==
             kamerton::cryptography::sha256_hex(support::bytes(inventory)),
         "parameter descriptor digest is not the independent GRAPH order");
  std::vector<std::byte> fingerprint;
  auto append_le_f32 = [&](std::uint32_t word) {
    for (std::size_t shift = 0U; shift < 32U; shift += 8U) {
      fingerprint.push_back(static_cast<std::byte>((word >> shift) & 0xFFU));
    }
  };
  constexpr std::size_t width = 8U;
  for (const std::string_view name :
       {"input_projection.weight", "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "final_normalization.normalization_scale", "output_projection.weight",
        "output_projection.bias"}) {
    const auto prefix = support::bytes(name);
    fingerprint.insert(fingerprint.end(), prefix.begin(), prefix.end());
    fingerprint.push_back(std::byte{0});
    const auto shape = support::bytes(name.ends_with("weight") ? "8,8" : "8");
    fingerprint.insert(fingerprint.end(), shape.begin(), shape.end());
    fingerprint.push_back(std::byte{0});
    // Independently supplied LE words: 1.0 = 0x3f800000; bias 3.0 = 0x40400000;
    // input/output weights are I_8; all three residual-branch matrices are 0.
    if (name.ends_with("weight")) {
      const bool branch_zero = name.starts_with("blocks.");
      for (std::size_t row = 0U; row < width; ++row) {
        for (std::size_t col = 0U; col < width; ++col) {
          append_le_f32((!branch_zero && row == col) ? 0x3F80'0000U : 0U);
        }
      }
    } else {
      const std::uint32_t word =
          name.ends_with("bias") ? 0x4040'0000U : 0x3F80'0000U;
      for (std::size_t index = 0U; index < width; ++index) {
        append_le_f32(word);
      }
    }
  }
  const auto digest = kamerton::cryptography::sha256_hex(fingerprint);
  expect(
      json::require_string(
          json::required(snapshot, "parameter_fingerprint_sha256", "snapshot"),
          "fingerprint") == digest &&
          json::require_string(
              json::required(snapshot, "parameter_generation_id", "snapshot"),
              "generation") == digest,
      "bare graph capture did not retain independently derived fingerprint "
      "generation");
}
inline void
expect_retained_semantic_versions(const runner::detail::JsonObject &snapshot) {
  expect(::kamerton::contracts::protocol::detail::consumed_versions_match(
             snapshot),
         "snapshot consumed meanings differ from the source-owned declaration");
}

inline void
expect_producer_artifacts(const runner::detail::JsonObject &producer) {
  namespace json = runner::detail;
  const auto &artifacts = json::require_object(
      json::required(producer, "build_artifacts", "producer"), "artifacts");
  const auto &files = json::require_array(
      json::required(artifacts, "files", "artifacts"), "files");
  std::array expected_paths{
      std::filesystem::path(runner::detail::build::receipt_path),
      std::filesystem::path(KAMERTON_RUNNER_EXECUTABLE)};
  std::ranges::sort(expected_paths);
  expect(files.size() == expected_paths.size(),
         "producer must bind exactly its compiler receipt and executable");
  for (std::size_t index = 0U; index < expected_paths.size(); ++index) {
    const auto &file = json::require_object(files[index], "file");
    const auto &path = json::require_string(
        json::required(file, "path", "file"), "artifact path");
    const auto &digest = json::require_string(
        json::required(file, "sha256", "file"), "artifact hash");
    expect(file.names.size() == 2U && path == expected_paths[index].string(),
           "producer artifact paths are not the exact ordered build inputs");
    expect(digest == kamerton::cryptography::sha256_hex(
                         ::kamerton::artifacts::read_bounded_file(
                             expected_paths[index], 536870912U)),
           "producer artifact digest is not the consumed build input");
    if (path == runner::detail::build::receipt_path) {
      expect(digest == runner::detail::build::receipt_sha256,
             "producer compiler receipt differs from the compiled identity");
    }
  }
}

inline void expect_snapshot_bindings(
    const std::filesystem::path &directory,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs) {
  namespace json = runner::detail;
  const auto report_bytes = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", 65536U);
  const auto document = json::parse_protocol_json(report_bytes);
  const auto &report = json::require_object(document, "report");
  const auto &provenance = json::require_object(
      json::required(report, "provenance", "report"), "provenance");
  const auto &snapshots = json::require_array(
      json::required(provenance, "snapshots", "provenance"), "snapshots");
  expect(snapshots.size() == 1U, "mandatory snapshot is missing or duplicated");
  const auto &snapshot = json::require_object(snapshots.front(), "snapshot");
  expect(snapshot.names.size() == 15U,
         "snapshot is not the closed current envelope");
  expect_parameter_snapshot_bindings(snapshot);
  expect_retained_semantic_versions(snapshot);
  const auto value = [&](std::string_view key) -> const json::JsonValue & {
    return json::required(snapshot, key, "snapshot");
  };
  const auto string = [&](std::string_view key) {
    return json::require_string(value(key), key);
  };
  expect(string("configuration_sha256") ==
             kamerton::cryptography::sha256_hex(
                 support::bytes(request.configuration_json())),
         "snapshot does not bind the whole admitted configuration");
  expect(json::is_null(value("optimizer_state_identity")) &&
             json::is_null(value("prng_identity")),
         "graph snapshot invented optimizer or random state");
  const auto &target =
      json::require_object(value("target_artifact_identity"), "target");
  expect(json::require_string(json::required(target, "sha256", "target"),
                              "sha256") == inputs[2U].reference().sha256() &&
             target.names.size() == 5U,
         "snapshot replaced original target content or retained a path");
  constexpr std::string_view records =
      R"([{"dtype_code":1,"name":"blocks.00000000.down_projection.weight","payload_byte_count":"256","payload_offset_bytes":"128","shape_dimensions":["8","8"]},{"dtype_code":1,"name":"blocks.00000000.gate_projection.weight","payload_byte_count":"256","payload_offset_bytes":"512","shape_dimensions":["8","8"]},{"dtype_code":1,"name":"blocks.00000000.normalization_scale","payload_byte_count":"32","payload_offset_bytes":"896","shape_dimensions":["8"]},{"dtype_code":1,"name":"blocks.00000000.up_projection.weight","payload_byte_count":"256","payload_offset_bytes":"1024","shape_dimensions":["8","8"]},{"dtype_code":1,"name":"final_normalization.normalization_scale","payload_byte_count":"32","payload_offset_bytes":"1408","shape_dimensions":["8"]},{"dtype_code":1,"name":"input_projection.weight","payload_byte_count":"256","payload_offset_bytes":"1536","shape_dimensions":["8","8"]},{"dtype_code":1,"name":"output_projection.bias","payload_byte_count":"32","payload_offset_bytes":"1856","shape_dimensions":["8"]},{"dtype_code":1,"name":"output_projection.weight","payload_byte_count":"256","payload_offset_bytes":"1984","shape_dimensions":["8","8"]}])";
  const auto &inventory =
      json::require_object(value("payload_inventory_identity"), "inventory");
  expect(json::canonicalize_protocol_json(json::required(
             inventory, "records", "inventory")) == support::bytes(records),
         "snapshot physical inventory differs from independently calculated "
         "offsets");
  expect(json::require_string(
             json::required(inventory, "records_sha256", "inventory"),
             "records digest") ==
             kamerton::cryptography::sha256_hex(support::bytes(records)),
         "record inventory digest differs");
  const auto &producer =
      json::require_object(value("producer_identity"), "producer");
  expect(
      json::canonicalize_protocol_json(
          json::required(producer, "implementation", "producer")) ==
          support::bytes(
              R"({"engine_id":"cpp_hip","family_id":"cpp_hip","projection_id":"cpp","registered":true})"),
      "producer implementation does not name the registered cpp_hip "
      "projection");
  const auto &source = json::require_object(
      json::required(producer, "source", "producer"), "source");
  expect(
      json::is_null(json::required(source, "commit", "source")) &&
          json::require_string(json::required(source, "tree", "source"), "tree")
                  .size() == 40U,
      "producer has no immutable source identities");
  expect_producer_artifacts(producer);
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
u32_input(std::string name, std::span<const std::uint32_t> words,
          std::vector<std::uint64_t> shape) {
  const std::array records{
      record<std::uint32_t>(name, words, std::move(shape))};
  return tensor_input(std::move(name),
                      pack::write_tensor_pack(records, budget));
}

[[nodiscard]] inline ::kamerton::artifacts::ArtifactPayload
nonfinite_f32_input(std::string name,
                    std::size_t width = graph::default_input_width) {
  std::vector<float> words(width, 0.0F);
  words.front() = std::bit_cast<float>(0x7f800000U);
  const std::array records{
      record<float>(name, words, {1U, static_cast<std::uint64_t>(width)})};
  return tensor_input(std::move(name),
                      pack::write_tensor_pack(records, budget));
}

} // namespace kamerton::hip::runner::forward_process_test_support

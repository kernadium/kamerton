#pragma once

#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../../test/process_test_support.hpp"
#include "../../../test/protocol_json_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::runner::process_fixture {
namespace protocol = ::kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace process = ::kamerton::test::process;
namespace configuration = ::kamerton::configuration;

inline constexpr std::string_view tensor_contract = "kamerton:tensorpack:1.0";
inline constexpr std::string_view tensor_media =
    "application/vnd.kamerton.tensorpack.v1";
inline constexpr std::string_view state_contract =
    "kamerton:optimizer_state:1.0";
inline constexpr std::uint64_t maximum_fixture_bytes = 16U * 1024U * 1024U;

inline wire::JsonValue json(std::string_view text) {
  return ::kamerton::test::parse_protocol_json_text(text);
}

inline void replace(wire::JsonValue &document, std::string_view field,
                    wire::JsonValue value) {
  ::kamerton::test::mutable_field(document, field) = std::move(value);
}

inline wire::JsonValue execution(configuration::NumericDataType mode) {
  const auto bytes = artifacts::read_bounded_file(
      KAMERTON_KOKKOS_PROPOSAL_RESOURCE_PATH, 65536U);
  const auto document = wire::parse_protocol_json(bytes);
  const auto &packet = wire::require_object(document, "proposal");
  if (mode == configuration::NumericDataType::fp32) {
    return wire::required(packet, "requested_execution", "proposal");
  }
  const auto &additional = wire::require_array(
      wire::required(packet, "additional_requested_execution_proposals",
                     "proposal"),
      "additional proposals");
  return wire::required(
      wire::require_object(additional.at(0U), "BF16 proposal"),
      "requested_execution", "BF16 proposal");
}

inline wire::JsonValue
current_configuration(configuration::NumericDataType mode,
                      configuration::OptimizerVariant variant, bool workload) {
  const auto graph = configuration::test_support::graph_configuration(
      configuration::ModelConfiguration(1, 1, 1, 1, 1, true, 1.0e-6), 1,
      configuration::LossIdentity::mean_squared_error, mode);
  auto document =
      wire::parse_protocol_json(configuration::serialize_configuration(graph));
  replace(document, "execution_configuration", execution(mode));
  auto optimizer = json(
      R"({"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612})");
  replace(optimizer, "optimizer_variant",
          {.storage = std::string(configuration::identifier(variant))});
  replace(document, "optimizer_configuration", std::move(optimizer));
  if (!workload) {
    replace(document, "workload_configuration", {.storage = nullptr});
  }
  return document;
}

inline protocol::OutputDeclaration declaration(std::string name) {
  const bool tensor =
      name == "initial_parameters" ||
      name == "initial_optimizer_state_tensorpack" || name == "parameters" ||
      name == "optimizer_state_tensorpack" || name == "input" ||
      name == "target" || name == "output" || name == "loss" ||
      name == "activation_cache" || name == "backward_output" ||
      name == "gradient_snapshot" || name == "next_parameters" ||
      name == "next_optimizer_state_tensorpack" || name.starts_with("step_");
  const auto contract =
      tensor                            ? tensor_contract
      : name == "initialization_record" ? "kamerton:initialization:1.0"
      : name == "initial_optimizer_state" ||
              name == "initial_neuron_reset_ledger" ||
              name == "optimizer_state" || name == "neuron_reset_ledger" ||
              name == "next_optimizer_state" ||
              name == "next_neuron_reset_ledger"
          ? state_contract
          : protocol::engine_protocol_contract_id;
  const auto path = "outputs/" + name + (tensor ? ".tpk" : ".json");
  return {std::move(name), std::string(contract),
          std::string(tensor ? tensor_media : "application/json"), path};
}

inline artifacts::ArtifactPayload payload(std::string name,
                                          std::vector<std::byte> bytes) {
  const auto output = declaration(std::move(name));
  return {output, std::move(bytes)};
}

inline artifacts::ArtifactPayload control(std::string name,
                                          std::string_view text) {
  return payload(std::move(name), wire::canonicalize_protocol_json(json(text)));
}

inline artifacts::ArtifactPayload scalar(std::string name, float value) {
  std::vector<std::byte> bytes(sizeof(float));
  std::size_t offset = 0U;
  ::kamerton::tensorpack::serialization::write_unsigned(
      bytes, offset, std::bit_cast<std::uint32_t>(value), sizeof(float));
  const std::string role = name.ends_with("target") ? "target" : "input";
  const std::array records{::kamerton::tensorpack::TensorRecord(
      role, contracts::ElementDataType::binary32, {1U, 1U}, std::move(bytes))};
  return payload(std::move(name),
                 ::kamerton::tensorpack::write_tensor_pack(
                     records, {.maximum_file_bytes = 1024U,
                               .maximum_tensor_count = 1U,
                               .maximum_total_payload_bytes = 4U}));
}

struct ProcessResult final {
  std::vector<std::byte> report;
  std::vector<artifacts::ArtifactPayload> outputs;
};

inline const artifacts::ArtifactPayload &output(const ProcessResult &result,
                                                std::string_view name) {
  const auto found =
      std::ranges::find_if(result.outputs, [&](const auto &item) {
        return item.reference().name() == name;
      });
  REQUIRE(found != result.outputs.end());
  return *found;
}

inline artifacts::ArtifactPayload
renamed(const artifacts::ArtifactPayload &source, std::string name) {
  return payload(std::move(name),
                 {source.bytes().begin(), source.bytes().end()});
}

inline wire::JsonValue::Array
input_reference_rows(std::span<const artifacts::ArtifactPayload> payloads) {
  wire::JsonValue::Array rows;
  rows.reserve(payloads.size());
  for (const auto &item : payloads) {
    const auto &reference = item.reference();
    rows.push_back(protocol::artifact_reference_json(
        {reference.name(), reference.contract_id(), reference.media_type(),
         "inputs/" + reference.name(), reference.byte_count(),
         reference.sha256()}));
  }
  return rows;
}

inline wire::JsonValue::Array
expected_output_rows(std::span<const std::string_view> output_names) {
  wire::JsonValue::Array rows;
  rows.reserve(output_names.size());
  for (const auto name : output_names) {
    const auto declared = declaration(std::string(name));
    wire::JsonObject row;
    row.names = {"name", "contract_id", "media_type", "path"};
    row.values = {{.storage = declared.name()},
                  {.storage = declared.contract_id()},
                  {.storage = declared.media_type()},
                  {.storage = declared.path()}};
    rows.push_back({.storage = std::move(row)});
  }
  return rows;
}

inline void require_report_error(const wire::JsonValue &report,
                                 std::string_view expected_reason,
                                 std::string_view expected_message) {
  const auto &root = wire::require_object(report, "report");
  const auto &error_val = wire::required(root, "error", "report");
  const auto &error = wire::require_object(error_val, "error");
  CHECK(wire::require_string(wire::required(error, "reason_code", "error"),
                             "reason") == expected_reason);
  CHECK(wire::require_string(wire::required(error, "message", "error"),
                             "message") == expected_message);
}

inline ProcessResult
run(std::string_view verb, wire::JsonValue configuration,
    std::vector<artifacts::ArtifactPayload> inputs,
    std::span<const std::string_view> output_names, int expected_exit = 0,
    std::chrono::seconds exit_bound = process::process_exit_bound) {
  const auto directory = process::case_directory(verb);
  std::filesystem::create_directory(directory / "inputs");
  auto request = json(
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"cpp_kokkos_process_fixture","verb":"init","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]})");
  const auto &configuration_object =
      wire::require_object(configuration, "configuration");
  const auto execution_value =
      configuration_object.names.empty()
          ? execution(configuration::NumericDataType::fp32)
          : wire::required(configuration_object, "execution_configuration",
                           "configuration");
  replace(request, "requested_execution", execution_value);
  replace(request, "configuration", std::move(configuration));
  replace(request, "verb", {.storage = std::string(verb)});
  for (const auto &input : inputs) {
    process::write_fixture(directory / ("inputs/" + input.reference().name()),
                           input.bytes());
  }
  replace(request, "inputs", {.storage = input_reference_rows(inputs)});
  replace(request, "expected_outputs",
          {.storage = expected_output_rows(output_names)});
  const auto request_bytes = wire::canonicalize_protocol_json(request);
  const auto admitted = protocol::parse_request(request_bytes);
  process::write_fixture(directory / "request.json", request_bytes);
  REQUIRE(process::run_executable(directory, verb, {}, "outputs/report.json",
                                  exit_bound) == expected_exit);
  auto report = artifacts::read_bounded_file(directory / "outputs/report.json",
                                             maximum_fixture_bytes);
  const auto document = wire::parse_protocol_json(report);
  REQUIRE(wire::canonicalize_protocol_json(document) == report);
  const auto &envelope = wire::require_object(document, "report");
  CHECK(wire::require_string(wire::required(envelope, "request_id", "report"),
                             "request_id") == admitted.request_id());
  const auto *reported_exit = std::get_if<wire::JsonNumber>(
      &wire::required(envelope, "exit_code", "report").storage);
  REQUIRE(reported_exit != nullptr);
  CHECK(reported_exit->value == static_cast<double>(expected_exit));
  CHECK(wire::require_string(wire::required(envelope, "status", "report"),
                             "status") ==
        (expected_exit == 0 ? "success" : "usage_or_configuration_error"));
  CHECK(wire::require_string(wire::required(envelope, "verb", "report"),
                             "verb") == verb);
  CHECK(
      wire::require_string(wire::required(envelope, "request_sha256", "report"),
                           "digest") == admitted.sha256());
  const auto &rows = wire::require_array(
      wire::required(envelope, "outputs", "report"), "outputs");
  REQUIRE(rows.size() == (expected_exit == 0 ? output_names.size() : 0U));
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &row : rows) {
    const auto reference = wire::parse_artifact_reference(row, "output");
    outputs.emplace_back(
        reference, artifacts::read_bounded_file(directory / reference.path(),
                                                maximum_fixture_bytes));
  }
  return {std::move(report), std::move(outputs)};
}

inline std::vector<artifacts::ArtifactPayload>
initial_state(const ProcessResult &initial) {
  std::vector<artifacts::ArtifactPayload> inputs;
  for (const auto &[before, after] : std::array{
           std::pair{"initial_parameters", "parameters"},
           std::pair{"initial_optimizer_state", "optimizer_state"},
           std::pair{"initial_optimizer_state_tensorpack",
                     "optimizer_state_tensorpack"},
           std::pair{"initial_neuron_reset_ledger", "neuron_reset_ledger"},
           std::pair{"initialization_record", "initialization_record"}}) {
    inputs.push_back(renamed(output(initial, before), after));
  }
  return inputs;
}

inline artifacts::ArtifactPayload report_input(const ProcessResult &source,
                                               std::string name) {
  return payload(std::move(name), source.report);
}

} // namespace kamerton::kokkos::runner::process_fixture

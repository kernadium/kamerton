#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/test_assertion_support.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/hip/runner/ordered_batch.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/hip/runner/runner_error.hpp"

namespace kamerton::hip::runner::test_support {

[[nodiscard]] inline std::vector<std::byte> bytes(std::string_view value) {
  return ::kamerton::test::bytes_of(value);
}

[[nodiscard]] inline std::string
execution_json(std::string_view compute_dtype = "bf16",
               std::string_view configuration_id = "cpp_hip_rocm_gfx1151_bf16",
               std::string_view provider_id = "hipblaslt") {
  return std::string("{\"accumulation_dtype\":\"fp32\",") +
         "\"backend_id\":\"rocm_hip\",\"compute_dtype\":\"" +
         std::string(compute_dtype) + "\",\"configuration_id\":\"" +
         std::string(configuration_id) +
         "\",\"device_id\":\"gfx1151\",\"engine_id\":\"cpp_hip\"," +
         "\"master_dtype\":\"fp32\"," +
         "\"materialization_permission\":\"forbid\"," + "\"provider_id\":\"" +
         std::string(provider_id) + "\",\"storage_dtype\":\"" +
         std::string(compute_dtype) + "\",\"target_id\":\"gpu\"}";
}

[[nodiscard]] inline std::string output_declarations(std::string_view verb,
                                                     bool result_output) {
  if (verb == "capabilities") {
    return "[{\"name\":\"capability_evidence\"," +
           std::string("\"contract_id\":\"") +
           std::string(
               ::kamerton::contracts::protocol::engine_protocol_contract_id) +
           "\",\"media_type\":\"application/json\"," +
           "\"path\":\"outputs/capabilities.json\"}]";
  }
  if (result_output) {
    return "[{\"name\":\"result\"," +
           std::string("\"contract_id\":\"kamerton:test_result:1.0\",") +
           "\"media_type\":\"application/json\"," +
           "\"path\":\"outputs/result.json\"}]";
  }
  return "[]";
}

[[nodiscard]] inline std::string
request_json(std::string_view verb, bool result_output = false,
             bool allow_substitution = false,
             std::string_view configuration = "{}",
             std::string_view requested_execution = {}) {
  const std::string execution = requested_execution.empty()
                                    ? execution_json()
                                    : std::string(requested_execution);
  return std::string("{\"verb\":\"") + std::string(verb) +
         "\",\"request_id\":\"request-1\",\"output_directory\":\"outputs\"," +
         "\"contract_id\":\"" +
         std::string(
             ::kamerton::contracts::protocol::engine_protocol_contract_id) +
         "\",\"requested_execution\":" + execution +
         ",\"allow_substitution\":" + (allow_substitution ? "true" : "false") +
         ",\"configuration\":" + std::string(configuration) +
         ",\"inputs\":[],\"expected_outputs\":" +
         output_declarations(verb, result_output) + "}";
}

[[nodiscard]] inline ::kamerton::contracts::protocol::RunnerRequest
valid_request(std::string_view verb, bool result_output = false) {
  return ::kamerton::contracts::protocol::parse_request(
      bytes(request_json(verb, result_output)));
}

[[nodiscard]] inline std::string artifact_json(
    const ::kamerton::contracts::protocol::ArtifactReference &reference) {
  return std::string("{\"byte_count\":\"") + reference.byte_count() +
         "\",\"contract_id\":\"" + reference.contract_id() +
         "\",\"media_type\":\"" + reference.media_type() + "\",\"name\":\"" +
         reference.name() + "\",\"path\":\"" + reference.path() +
         "\",\"sha256\":\"" + reference.sha256() + "\"}";
}

[[nodiscard]] inline std::vector<std::byte> success_report(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    std::span<const ::kamerton::artifacts::ArtifactPayload> outputs = {}) {
  std::string output_json = "[";
  for (std::size_t index = 0U; index < outputs.size(); ++index) {
    if (index != 0U) {
      output_json.push_back(',');
    }
    output_json += artifact_json(outputs[index].reference());
  }
  output_json.push_back(']');
  const std::string capabilities =
      request.verb() == "capabilities" ? "{}" : "null";
  const std::string execution = execution_json();
  return bytes(
      std::string("{\"capabilities\":") + capabilities + ",\"contract_id\":\"" +
      std::string(
          ::kamerton::contracts::protocol::engine_protocol_contract_id) +
      "\",\"error\":null,\"exit_code\":0,\"inputs\":[],\"outputs\":" +
      output_json +
      ",\"provenance\":{\"selftest\":null,\"snapshots\":[],\"source_"
      "state_configuration_sha256\":null,\"train_steps\":[],\"update_"
      "evidence\":null}," +
      "\"refusal\":null,\"request_id\":\"" + request.request_id() +
      "\",\"request_sha256\":\"" + request.sha256() +
      "\",\"requested_execution\":" + execution +
      ",\"resolved_execution\":" + execution +
      ",\"status\":\"success\",\"verb\":\"" + request.verb() + "\"}");
}

template <typename Operation>
inline void expect_runner_error(Operation &&operation, RunnerErrorCode code) {
  ::kamerton::test::expect_error_code<RunnerError>(
      std::forward<Operation>(operation), code,
      "runner returned the wrong typed refusal",
      "runner accepted a forbidden operation");
}

[[nodiscard]] inline std::string hip_execution_json(bool bf16) {
  return execution_json(bf16 ? "bf16" : "fp32",
                        bf16 ? "cpp_hip_rocm_gfx1151_bf16"
                             : "unknown_configuration_a",
                        bf16 ? "hipblaslt" : "unknown_provider_a");
}

[[nodiscard]] inline std::string
output_declaration(std::string_view name, std::string_view contract_id,
                   std::string_view media_type) {
  return R"({"name":")" + std::string(name) + R"(","contract_id":")" +
         std::string(contract_id) + R"(","media_type":")" +
         std::string(media_type) + R"(","path":"outputs/)" + std::string(name) +
         R"("})";
}

[[nodiscard]] inline std::string populated_request_json(
    std::string_view verb, std::string_view configuration,
    std::string_view execution,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
    std::string_view expected_outputs) {
  auto request = request_json(verb, false, false, configuration, execution);
  std::string references;
  for (const auto &input : inputs) {
    if (!references.empty()) {
      references += ',';
    }
    references += artifact_json(input.reference());
  }
  const auto replace_slot = [&](std::string_view needle,
                                std::string_view replacement) {
    const std::size_t position = request.find(needle);
    if (position == std::string::npos) {
      throw std::runtime_error("request template slot is missing");
    }
    request.replace(position, needle.size(), replacement);
  };
  replace_slot("\"inputs\":[]", "\"inputs\":[" + references + "]");
  replace_slot("\"expected_outputs\":[]",
               "\"expected_outputs\":[" + std::string(expected_outputs) + "]");
  return request;
}

class MemoryWriter final : public ::kamerton::artifacts::ArtifactWriter {
public:
  explicit MemoryWriter(bool occupied = false) : occupied_(occupied) {}

  [[nodiscard]] bool exists(const std::filesystem::path &) const override {
    return occupied_;
  }

  [[nodiscard]] std::vector<::kamerton::artifacts::ArtifactWriteReceipt>
  publish_create_once(
      const std::filesystem::path &output_directory,
      std::span<const ::kamerton::artifacts::ArtifactWrite> writes) override {
    output_directory_ = output_directory;
    writes_.assign(writes.begin(), writes.end());
    std::vector<::kamerton::artifacts::ArtifactWriteReceipt> receipts;
    for (const ::kamerton::artifacts::ArtifactWrite &write : writes_) {
      receipts.emplace_back(write.destination(),
                            static_cast<std::uint64_t>(write.bytes().size()),
                            cryptography::sha256_hex(write.bytes()));
    }
    return receipts;
  }

  [[nodiscard]] std::span<const ::kamerton::artifacts::ArtifactWrite>
  writes() const noexcept {
    return writes_;
  }

private:
  bool occupied_;
  std::filesystem::path output_directory_;
  std::vector<::kamerton::artifacts::ArtifactWrite> writes_;
};

} // namespace kamerton::hip::runner::test_support

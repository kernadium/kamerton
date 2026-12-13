#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"

namespace kamerton::contracts::protocol::sequence_test_support {

namespace wire = kamerton::contracts::protocol::detail;

[[nodiscard]] inline std::span<const std::byte>
sequence_bytes(std::string_view value) noexcept {
  return std::as_bytes(std::span(value));
}

[[nodiscard]] inline RunnerRequest
build_sequence_request(std::string_view verb, std::string_view request_id,
                       wire::JsonValue::Array inputs) {
  const std::string raw =
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":")" +
      std::string(request_id) +
      R"(","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":")" +
      std::string(verb) + R"("})";
  auto document = wire::parse_protocol_json(sequence_bytes(raw));
  auto &object = std::get<wire::JsonObject>(document.storage);
  for (std::size_t field = 0U; field < object.names.size(); ++field) {
    if (object.names[field] == "inputs") {
      object.values[field].storage = std::move(inputs);
    }
  }
  return parse_request(wire::canonicalize_protocol_json(document));
}

} // namespace kamerton::contracts::protocol::sequence_test_support

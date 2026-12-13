#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/runner/forward_sequence.hpp"
#include "../training/train_test_support.hpp"
#include "forward_process_test_support.hpp"

namespace kamerton::hip::runner::forward_sequence_test_helpers {

using namespace kamerton::hip::runner::forward_process_test_support;
namespace detail = kamerton::hip::runner::detail;

[[nodiscard]] inline kamerton::artifacts::ArtifactPayload
control_input(std::uint32_t count) {
  const auto bytes = support::bytes(
      "{\"forward_count\":" + std::to_string(count) + ",\"schema\":\"" +
      std::string(detail::forward_control_schema) + "\"}");
  return kamerton::artifacts::ArtifactPayload(
      kamerton::contracts::protocol::OutputDeclaration(
          std::string(detail::forward_control_role),
          std::string(
              kamerton::contracts::protocol::engine_protocol_contract_id),
          "application/json", "forward-control.json"),
      bytes);
}

[[nodiscard]] inline kamerton::artifacts::ArtifactPayload
make_step_input(std::uint32_t ordinal, std::string_view role) {
  const std::array<float, graph::default_input_width> values{
      static_cast<float>(ordinal),
      0.5F,
      -0.25F,
      0.125F,
      -0.5F,
      0.25F,
      0.75F,
      -0.125F};
  const std::array records{
      record<float>("input", values, {1U, graph::default_input_width})};
  return process::tensor_input(std::string(role),
                               pack::write_tensor_pack(records, budget));
}

inline void append_indexed_step_inputs(
    std::vector<kamerton::artifacts::ArtifactPayload> &inputs,
    std::uint32_t count) {
  for (std::uint32_t ordinal = 0U; ordinal < count; ++ordinal) {
    inputs.push_back(make_step_input(
        ordinal, runner::train_test_support::step_role(ordinal, "input")));
  }
}

[[nodiscard]] inline std::vector<kamerton::artifacts::ArtifactPayload>
sequence_inputs(std::span<const std::string_view> roles) {
  auto original = inputs_for(true, "");
  original.pop_back();
  original.push_back(control_input(7U));
  std::uint32_t ordinal = 0U;
  for (const auto role : roles) {
    original.push_back(make_step_input(ordinal++, role));
  }
  return original;
}

[[nodiscard]] inline kamerton::contracts::protocol::RunnerRequest
sequence_request(std::span<const std::string_view> roles) {
  return kamerton::contracts::protocol::parse_request(
      support::bytes(request_json(true, "", sequence_inputs(roles))));
}

} // namespace kamerton::hip::runner::forward_sequence_test_helpers

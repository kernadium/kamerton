#include "doctest/doctest.h"

#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "sequence_request_test_support.hpp"

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
using protocol::sequence_test_support::build_sequence_request;
using protocol::sequence_test_support::sequence_bytes;

std::span<const std::byte> bytes(std::string_view value) {
  return sequence_bytes(value);
}

protocol::RunnerRequest sequence_request(
    std::vector<std::string> roles = {"parameters", "forward_sequence_control",
                                      "step_00000001_input",
                                      "step_00000000_input"},
    bool repeated_identity = false) {
  wire::JsonValue::Array inputs;
  std::size_t index = 0U;
  for (const auto &role : roles) {
    const auto identity = std::to_string(repeated_identity ? 0U : index++);
    const bool json = role == protocol::forward_sequence_control_role ||
                      role == "last_reset_event" ||
                      role == "parameter_state_report";
    inputs.push_back(protocol::artifact_reference_json(
        {role,
         std::string(json ? protocol::engine_protocol_contract_id
                          : "kamerton:tensorpack:1.0"),
         json ? "application/json" : "application/vnd.kamerton.tensorpack.v1",
         "inputs/" + role, "1",
         std::string(64U - identity.size(), '0') + identity}));
  }
  return build_sequence_request("forward", "sequence_grammar",
                                std::move(inputs));
}

TEST_CASE("Should share cyclic forward grammar when distinct K inputs use "
          "independent N counts") {
  // Given: two distinct inputs deliberately declared out of order.
  const auto request = sequence_request();
  // When: the shared parser admits the same wire grammar for both engines.
  const auto roles = protocol::forward_sequence_inputs(request);
  // Then: order is canonical and forward count is independent of file count.
  REQUIRE(roles.size() == 2U);
  CHECK(roles[0U] == "step_00000000_input");
  CHECK(roles[1U] == "step_00000001_input");
  CHECK(protocol::has_forward_sequence_inputs(request));
  for (const auto count : {2U, 5U, 4096U}) {
    const auto control =
        "{\"forward_count\":" + std::to_string(count) +
        ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
    CHECK(protocol::forward_sequence_count(request, bytes(control)) == count);
  }
}

TEST_CASE("Should refuse malformed cyclic controls when count or canonical "
          "bytes violate the contract") {
  // Given: one valid K2 request and independent invalid control encodings.
  const auto request = sequence_request();
  constexpr std::string_view controls[]{
      R"({"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":0,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":4294967296,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":2.0,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":-2,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":"2","schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":2,"schema":"wrong"})",
      R"({"extra":0,"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":02,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":2,"forward_count":3,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":9007199254740992,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"schema":"kamerton.forward-sequence-control/v1","forward_count":2})"};
  // When: the shared parser receives each actual malformed control.
  // Then: each control reports a refusal, not support.
  for (const auto control : controls) {
    CAPTURE(control);
    CHECK_THROWS_AS(static_cast<void>(protocol::forward_sequence_count(
                        request, bytes(control))),
                    protocol::ProtocolError);
    try {
      static_cast<void>(
          protocol::forward_sequence_count(request, bytes(control)));
    } catch (const protocol::ProtocolError &error) {
      CHECK(error.code() ==
            protocol::ProtocolErrorCode::invalid_request_schema);
    }
  }
}

TEST_CASE("Should distinguish session maximum from exact ordinary forward "
          "counts when evaluating sequence control limits") {
  // Given: a sequence request and bounds for session maximum and exact counts.
  const auto request = sequence_request();
  // When: the parser evaluates controls with counts within or outside mode
  // limits.
  for (const auto count : {4097U, 2147483647U}) {
    const auto control =
        "{\"forward_count\":" + std::to_string(count) +
        ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
    CHECK(protocol::forward_sequence_count(
              request, bytes(control),
              protocol::ForwardSequenceMode::session_maximum) == count);
    CHECK_THROWS_AS(static_cast<void>(protocol::forward_sequence_count(
                        request, bytes(control))),
                    protocol::ProtocolError);
  }
  for (const auto count : {0U, 1U, 2147483648U}) {
    const auto control =
        "{\"forward_count\":" + std::to_string(count) +
        ",\"schema\":\"kamerton.forward-sequence-control/v1\"}";
    CHECK_THROWS_AS(static_cast<void>(protocol::forward_sequence_count(
                        request, bytes(control),
                        protocol::ForwardSequenceMode::session_maximum)),
                    protocol::ProtocolError);
  }
  // Then: session inputs match admitted forward sequence roles.
  CHECK(protocol::forward_sequence_inputs(request).size() == 2U);
}

TEST_CASE("Should refuse the first excessive K when cyclic input inventory "
          "exceeds its bound") {
  // Given: the adjacent K=2046 inventory with unique real digest identities.
  std::vector<std::string> roles{"parameters", "forward_sequence_control"};
  for (std::size_t index = 0U; index < 2046U; ++index) {
    const auto digits = std::to_string(index);
    roles.push_back("step_" + std::string(8U - digits.size(), '0') + digits +
                    "_input");
  }
  const auto request = sequence_request(std::move(roles));
  // When: the inventory guard receives the first excessive input count.
  // Then: it reports usage, not an empty or truncated plan.
  CHECK_THROWS_AS(static_cast<void>(protocol::forward_sequence_inputs(request)),
                  protocol::ProtocolError);
  try {
    static_cast<void>(protocol::forward_sequence_inputs(request));
  } catch (const protocol::ProtocolError &error) {
    CHECK(error.code() == protocol::ProtocolErrorCode::invalid_request_schema);
  }
}

TEST_CASE("Should refuse malformed cyclic members when identities or ordinal "
          "roles violate the contract") {
  // Given: structural mutations of an otherwise complete K2 wire request.
  const std::vector<std::vector<std::string>> cases{
      {"parameters", "step_00000000_input"},
      {"forward_sequence_control", "step_00000000_input"},
      {"parameters", "forward_sequence_control"},
      {"parameters", "forward_sequence_control", "step_00000001_input"},
      {"parameters", "forward_sequence_control", "step_0000000x_input"},
      {"parameters", "forward_sequence_control", "step_00000000_target"},
      {"parameters", "forward_sequence_control", "step_00000000_input",
       "last_reset_event"}};
  // When: the shared production parser receives each mutated inventory.
  // Then: it detects every mutation with the configured protocol error.
  std::size_t case_index = 0U;
  for (const auto &roles : cases) {
    CAPTURE(case_index);
    CAPTURE(roles.front());
    CAPTURE(roles.size());
    const auto request = sequence_request(roles);
    CHECK_THROWS_AS(
        static_cast<void>(protocol::forward_sequence_inputs(request)),
        protocol::ProtocolError);
    try {
      static_cast<void>(protocol::forward_sequence_inputs(request));
    } catch (const protocol::ProtocolError &error) {
      CHECK(error.code() ==
            protocol::ProtocolErrorCode::invalid_request_schema);
    }
    ++case_index;
  }
  const auto repeated =
      sequence_request({"parameters", "forward_sequence_control",
                        "step_00000000_input", "step_00000001_input"},
                       true);
  CHECK_THROWS_AS(
      static_cast<void>(protocol::forward_sequence_inputs(repeated)),
      protocol::ProtocolError);
}
} // namespace

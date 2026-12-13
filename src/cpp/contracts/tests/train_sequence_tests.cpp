#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "sequence_request_test_support.hpp"

namespace {
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
using protocol::sequence_test_support::build_sequence_request;
using protocol::sequence_test_support::sequence_bytes;

[[nodiscard]] std::span<const std::byte> bytes(std::string_view value) {
  return sequence_bytes(value);
}

struct TrainRoleSpec final {
  std::string role;
  std::size_t identity_id;
  bool wrong_control_contract = false;
  bool wrong_step_contract = false;
};

[[nodiscard]] protocol::RunnerRequest
build_train_request(const std::vector<TrainRoleSpec> &specs) {
  wire::JsonValue::Array inputs;
  for (const auto &spec : specs) {
    const bool control = spec.role == "train_sequence_control";
    const auto identity = std::to_string(spec.identity_id);
    const bool use_json =
        control ? !spec.wrong_control_contract : spec.wrong_step_contract;
    const std::string contract =
        use_json ? "kamerton:engine_protocol:1.0" : "kamerton:tensorpack:1.0";
    const std::string media = use_json
                                  ? "application/json"
                                  : "application/vnd.kamerton.tensorpack.v1";
    inputs.push_back(protocol::artifact_reference_json(
        {spec.role, contract, media, "inputs/" + spec.role, "1",
         std::string(64U - identity.size(), '0') + identity}));
  }
  return build_sequence_request("train", "train_sequence_grammar",
                                std::move(inputs));
}

[[nodiscard]] std::vector<TrainRoleSpec>
distinct_pair_specs(std::size_t pair_count) {
  std::vector<TrainRoleSpec> specs;
  specs.reserve(1U + 2U * pair_count);
  specs.push_back({.role = "train_sequence_control", .identity_id = 0U});
  std::size_t next_id = 1U;
  for (std::size_t index = 0U; index < pair_count; ++index) {
    const auto digits = std::to_string(index);
    const auto prefix = "step_" + std::string(8U - digits.size(), '0') + digits;
    specs.push_back({.role = prefix + "_input", .identity_id = next_id++});
    specs.push_back({.role = prefix + "_target", .identity_id = next_id++});
  }
  return specs;
}

TEST_CASE("Should admit cyclic train sequence grammar when distinct K pairs "
          "and canonical step_count satisfy K<=L<=2147483647") {
  // Given: out-of-order K=2 pairs, shared-input distinct-target K=2 pairs, and
  // boundary K=2045 distinct pairs.
  const auto k2 = build_train_request({
      {.role = "step_00000001_target", .identity_id = 4U},
      {.role = "train_sequence_control", .identity_id = 0U},
      {.role = "step_00000000_input", .identity_id = 1U},
      {.role = "step_00000001_input", .identity_id = 3U},
      {.role = "step_00000000_target", .identity_id = 2U},
  });
  const auto shared_input_distinct_target = build_train_request({
      {.role = "train_sequence_control", .identity_id = 0U},
      {.role = "step_00000000_input", .identity_id = 10U},
      {.role = "step_00000000_target", .identity_id = 11U},
      {.role = "step_00000001_input", .identity_id = 10U},
      {.role = "step_00000001_target", .identity_id = 12U},
  });
  const auto k2045 = build_train_request(distinct_pair_specs(2045U));
  // When: the shared parser validates pair inventories and step counts.
  // Then: K=2, distinct-target K=2, and K=2045 are admitted with independent L.
  CHECK(protocol::has_train_sequence_control(k2));
  CHECK(protocol::train_sequence_pair_count(k2) == 2U);
  CHECK(protocol::train_sequence_pair_count(shared_input_distinct_target) ==
        2U);
  for (const auto count : {2U, 7U, 2147483647U}) {
    const auto control =
        R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
        std::to_string(count) + "}";
    CHECK(protocol::train_sequence_step_count(2U, bytes(control)) == count);
  }
  CHECK(protocol::train_sequence_pair_count(k2045) == 2045U);
  const auto max_control =
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":2045})";
  CHECK(protocol::train_sequence_step_count(2045U, bytes(max_control)) ==
        2045U);
}

TEST_CASE(
    "Should refuse malformed cyclic train controls with exact messages "
    "when bounds canonical bytes or duplicate keys violate the contract") {
  // Given: a valid K=2 pair count paired with malformed, out-of-range,
  // noncanonical, and duplicate-key control payloads.
  struct ControlCase final {
    std::string_view payload;
    const char *expected_message;
  };
  constexpr std::array cases{
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":0})",
          "train control requires canonical integer K <= step_count <= "
          "2147483647"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":1})",
          "train control requires canonical integer K <= step_count <= "
          "2147483647"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":2147483648})",
          "train control requires canonical integer K <= step_count <= "
          "2147483647"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":2.0})",
          "train control requires canonical unsigned digits"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":-2})",
          "train control requires canonical unsigned digits"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":"2"})",
          "train control schema/count differs"},
      ControlCase{
          R"({"schema":"kamerton.forward-sequence-control/v1","step_count":2})",
          "train control schema/count differs"},
      ControlCase{
          R"({"extra":0,"schema":"kamerton.train-sequence-control/v1","step_count":2})",
          "train control has an unknown or missing field"},
      ControlCase{
          R"({"step_count":2,"schema":"kamerton.train-sequence-control/v1"})",
          "train control requires canonical integer K <= step_count <= "
          "2147483647"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":02})",
          "request JSON number has a leading zero"},
      ControlCase{
          R"({"schema":"kamerton.train-sequence-control/v1","step_count":2,"step_count":2})",
          "request object keys must be unique after decoding"},
  };
  // When: each malformed control is passed to train_sequence_step_count.
  // Then: every mutation throws ProtocolError(invalid_request_schema) with its
  // exact contract message.
  for (const auto &row : cases) {
    CAPTURE(row.payload);
    CHECK_THROWS_WITH_AS(static_cast<void>(protocol::train_sequence_step_count(
                             2U, bytes(row.payload))),
                         row.expected_message, protocol::ProtocolError);
    try {
      static_cast<void>(
          protocol::train_sequence_step_count(2U, bytes(row.payload)));
    } catch (const protocol::ProtocolError &error) {
      CHECK(error.code() ==
            protocol::ProtocolErrorCode::invalid_request_schema);
    }
  }
}

TEST_CASE("Should refuse malformed cyclic train inventories with exact "
          "messages when bounds pair identity or roles fail") {
  // Given: mutated inventories covering K=0, K=2046, repeated (input, target)
  // pairs, unpaired/noncontiguous/bad-ordinal/bad-suffix roles, missing
  // control, and wrong contract types.
  struct InventoryCase final {
    std::string_view label;
    protocol::RunnerRequest request;
    const char *expected_message;
  };
  const std::array cases{
      InventoryCase{"missing_control",
                    build_train_request({
                        {.role = "step_00000000_input", .identity_id = 1U},
                        {.role = "step_00000000_target", .identity_id = 2U},
                    }),
                    "train sequence requires train_sequence_control"},
      InventoryCase{"wrong_control_contract",
                    build_train_request({
                        {.role = "train_sequence_control",
                         .identity_id = 0U,
                         .wrong_control_contract = true},
                        {.role = "step_00000000_input", .identity_id = 1U},
                        {.role = "step_00000000_target", .identity_id = 2U},
                    }),
                    "train_sequence_control must occur once as protocol JSON"},
      InventoryCase{"wrong_step_contract",
                    build_train_request({
                        {.role = "train_sequence_control", .identity_id = 0U},
                        {.role = "step_00000000_input",
                         .identity_id = 1U,
                         .wrong_step_contract = true},
                        {.role = "step_00000000_target", .identity_id = 2U},
                    }),
                    "train sequence step pairs require TensorPack format"},
      InventoryCase{
          "empty_pairs",
          build_train_request(
              {{.role = "train_sequence_control", .identity_id = 0U}}),
          "train sequence requires 1..2045 contiguous distinct step pairs"},
      InventoryCase{
          "k2046", build_train_request(distinct_pair_specs(2046U)),
          "train sequence requires 1..2045 contiguous distinct step pairs"},
      InventoryCase{
          "repeated_pair",
          build_train_request({
              {.role = "train_sequence_control", .identity_id = 0U},
              {.role = "step_00000000_input", .identity_id = 10U},
              {.role = "step_00000000_target", .identity_id = 11U},
              {.role = "step_00000001_input", .identity_id = 10U},
              {.role = "step_00000001_target", .identity_id = 11U},
          }),
          "train sequence requires distinct (input, target) pair identities"},
      InventoryCase{
          "unpaired",
          build_train_request({
              {.role = "train_sequence_control", .identity_id = 0U},
              {.role = "step_00000000_input", .identity_id = 1U},
          }),
          "train sequence step ordinals must be contiguous complete pairs"},
      InventoryCase{
          "noncontiguous",
          build_train_request({
              {.role = "train_sequence_control", .identity_id = 0U},
              {.role = "step_00000001_input", .identity_id = 1U},
              {.role = "step_00000001_target", .identity_id = 2U},
          }),
          "train sequence step ordinals must be contiguous complete pairs"},
      InventoryCase{"short_role",
                    build_train_request({
                        {.role = "train_sequence_control", .identity_id = 0U},
                        {.role = "step_0000", .identity_id = 1U},
                    }),
                    "train sequence step roles require eight ASCII digits"},
      InventoryCase{"non_digit_ordinal",
                    build_train_request({
                        {.role = "train_sequence_control", .identity_id = 0U},
                        {.role = "step_0000000x_input", .identity_id = 1U},
                        {.role = "step_0000000x_target", .identity_id = 2U},
                    }),
                    "train sequence step ordinals require eight ASCII digits"},
      InventoryCase{
          "bad_suffix",
          build_train_request({
              {.role = "train_sequence_control", .identity_id = 0U},
              {.role = "step_00000000_extra", .identity_id = 1U},
          }),
          "train sequence step roles must pair unique _input and _target"},
  };
  // When: each mutated inventory is checked by train_sequence_pair_count.
  // Then: every mutation throws ProtocolError(invalid_request_schema) with its
  // exact contract message.
  for (const auto &row : cases) {
    CAPTURE(row.label);
    CHECK_THROWS_WITH_AS(
        static_cast<void>(protocol::train_sequence_pair_count(row.request)),
        row.expected_message, protocol::ProtocolError);
    try {
      static_cast<void>(protocol::train_sequence_pair_count(row.request));
    } catch (const protocol::ProtocolError &error) {
      CHECK(error.code() ==
            protocol::ProtocolErrorCode::invalid_request_schema);
    }
  }

  // And: two train_sequence_control artifacts in one input span are refused.
  const std::array duplicate_controls{
      protocol::ArtifactReference(
          "train_sequence_control", "kamerton:engine_protocol:1.0",
          "application/json", "inputs/control_a", "1", std::string(64U, 'a')),
      protocol::ArtifactReference(
          "train_sequence_control", "kamerton:engine_protocol:1.0",
          "application/json", "inputs/control_b", "1", std::string(64U, 'b')),
      protocol::ArtifactReference(
          "step_00000000_input", "kamerton:tensorpack:1.0",
          "application/vnd.kamerton.tensorpack.v1", "inputs/step_0_in", "1",
          std::string(64U, '1')),
      protocol::ArtifactReference(
          "step_00000000_target", "kamerton:tensorpack:1.0",
          "application/vnd.kamerton.tensorpack.v1", "inputs/step_0_tgt", "1",
          std::string(64U, '2')),
  };
  CHECK_THROWS_WITH_AS(
      static_cast<void>(protocol::train_sequence_pair_count(
          std::span<const protocol::ArtifactReference>(duplicate_controls))),
      "train_sequence_control must occur once as protocol JSON",
      protocol::ProtocolError);
  try {
    static_cast<void>(protocol::train_sequence_pair_count(
        std::span<const protocol::ArtifactReference>(duplicate_controls)));
  } catch (const protocol::ProtocolError &error) {
    CHECK(error.code() == protocol::ProtocolErrorCode::invalid_request_schema);
  }
}

} // namespace

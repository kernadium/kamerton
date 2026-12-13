#include "doctest/doctest.h"

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include "../current_configuration_test_support.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/request_validation.hpp"
#include "kamerton/runner/runner_error.hpp"

namespace {

namespace configuration = kamerton::configuration;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace runner = kamerton::runner;

constexpr std::string_view sample_sha256 =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

struct RequestFixture final {
  std::string_view verb = "selftest";
  std::string_view contract_id = protocol::engine_protocol_contract_id;
  std::string_view request_id = "unit_request";
  std::string_view output_directory = "outputs";
  std::string_view configuration_json = "{}";
  std::string_view inputs_json = "[]";
  std::string_view outputs_json = "[]";
  bool allow_substitution = false;
};

[[nodiscard]] protocol::RunnerRequest
make_request(const RequestFixture &fixture) {
  wire::JsonObject exec;
  exec.names = {
      "accumulation_dtype", "backend_id",
      "compute_dtype",      "configuration_id",
      "device_id",          "engine_id",
      "master_dtype",       "materialization_permission",
      "provider_id",        "storage_dtype",
      "target_id",
  };
  for (const std::string_view field : exec.names) {
    const bool is_dtype = field.ends_with("_dtype");
    exec.values.push_back({.storage = std::string(is_dtype ? "fp32" : "none")});
  }
  wire::JsonObject root;
  root.names = {
      "allow_substitution",
      "configuration",
      "contract_id",
      "expected_outputs",
      "inputs",
      "output_directory",
      "request_id",
      "requested_execution",
      "verb",
  };
  root.values.push_back({.storage = fixture.allow_substitution});
  root.values.push_back(wire::parse_protocol_json(
      configuration::test_support::bytes(fixture.configuration_json)));
  root.values.push_back({.storage = std::string(fixture.contract_id)});
  root.values.push_back(wire::parse_protocol_json(
      configuration::test_support::bytes(fixture.outputs_json)));
  root.values.push_back(wire::parse_protocol_json(
      configuration::test_support::bytes(fixture.inputs_json)));
  root.values.push_back({.storage = std::string(fixture.output_directory)});
  root.values.push_back({.storage = std::string(fixture.request_id)});
  root.values.push_back({.storage = std::move(exec)});
  root.values.push_back({.storage = std::string(fixture.verb)});
  return protocol::parse_request(
      wire::canonicalize_protocol_json({.storage = std::move(root)}));
}

template <typename Operation>
void require_runner_error(Operation &&operation, runner::RunnerErrorCode code,
                          std::string_view expected_message) {
  try {
    operation();
  } catch (const runner::RunnerError &error) {
    CHECK(error.code() == code);
    CHECK(std::string_view(error.what()) == expected_message);
    return;
  }
  FAIL("expected RunnerError: ", expected_message);
}

} // namespace

TEST_CASE("Should accept canonical envelopes and refuse every invalid header "
          "field with exact messages when shared request validation executes") {
  // Given: valid selftest/capabilities requests and six requests each breaking
  // one envelope field.
  const auto valid_selftest = make_request({.verb = "selftest"});
  const auto valid_capabilities = make_request({
      .verb = "capabilities",
      .outputs_json =
          R"([{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"capability_evidence","path":"out/cap.json"}])",
  });
  const std::array<std::pair<RequestFixture, std::pair<runner::RunnerErrorCode,
                                                       std::string_view>>,
                   6U>
      envelope_refusals{{
          {{.verb = "unknown_verb"},
           {runner::RunnerErrorCode::unsupported_verb,
            "verb is outside the frozen ordinary-operation denominator"}},
          {{.contract_id = "kamerton:other:1.0"},
           {runner::RunnerErrorCode::unsupported_protocol,
            "request contract identity is unsupported"}},
          {{.request_id = "bad/id"},
           {runner::RunnerErrorCode::noncanonical_request_id,
            "request_id is outside the canonical identifier grammar"}},
          {{.output_directory = "/abs/output"},
           {runner::RunnerErrorCode::invalid_artifact,
            "output_directory is not a declared path"}},
          {{.configuration_json = "[]"},
           {runner::RunnerErrorCode::invalid_operation_shape,
            "configuration must be a JSON object"}},
          {{.allow_substitution = true},
           {runner::RunnerErrorCode::substitution_not_allowed,
            "this implementation does not permit execution substitution"}},
      }};
  // When: validate_request_envelope_and_artifacts inspects each envelope.
  const auto selftest_cmd =
      runner::validate_request_envelope_and_artifacts(valid_selftest);
  const auto capabilities_cmd =
      runner::validate_request_envelope_and_artifacts(valid_capabilities);
  // Then: valid envelopes return their matched command and every invalid
  // header field throws the exact typed code and literal message.
  CHECK(selftest_cmd == runner::ProtocolCommand::selftest);
  CHECK(capabilities_cmd == runner::ProtocolCommand::capabilities);
  for (const auto &[fixture, expected] : envelope_refusals) {
    const auto invalid_request = make_request(fixture);
    require_runner_error(
        [&] {
          static_cast<void>(
              runner::validate_request_envelope_and_artifacts(invalid_request));
        },
        expected.first, expected.second);
  }
}

TEST_CASE("Should refuse noncanonical artifacts, duplicate names, and invalid "
          "closed verb shapes with exact messages when shared request "
          "validation executes") {
  // Given: requests with noncanonical/duplicate input and output declarations
  // plus malformed capabilities and selftest shapes.
  const std::string bad_input =
      R"([{"byte_count":"0","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"input","path":"in/a.tpk","sha256":")" +
      std::string(sample_sha256) + R"("}])";
  const std::string dup_inputs =
      R"([{"byte_count":"4","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"input","path":"in/a.tpk","sha256":")" +
      std::string(sample_sha256) +
      R"("},{"byte_count":"4","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"input","path":"in/b.tpk","sha256":")" +
      std::string(sample_sha256) + R"("}])";
  const std::string bad_output =
      R"([{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"bad/name","path":"out/a.json"}])";
  const std::string dup_outputs =
      R"([{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"out","path":"out/a.json"},{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"out","path":"out/b.json"}])";
  const auto valid_selftest = make_request({.verb = "selftest"});
  const auto valid_capabilities = make_request({
      .verb = "capabilities",
      .outputs_json =
          R"([{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"capability_evidence","path":"out/cap.json"}])",
  });
  const auto bad_capabilities = make_request({.verb = "capabilities"});
  const auto bad_selftest = make_request({
      .verb = "selftest",
      .outputs_json =
          R"([{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"extra","path":"out/a.json"}])",
  });
  // When: artifact identity and verb-shape validators inspect each request.
  // Then: valid shapes pass while every malformed artifact or closed verb
  // shape refuses with the exact typed code and literal message.
  CHECK_NOTHROW(runner::validate_request_verb_shape(
      valid_selftest, runner::ProtocolCommand::selftest));
  CHECK_NOTHROW(runner::validate_request_verb_shape(
      valid_capabilities, runner::ProtocolCommand::capabilities));
  require_runner_error(
      [&] {
        static_cast<void>(runner::validate_request_envelope_and_artifacts(
            make_request({.verb = "forward", .inputs_json = bad_input})));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "input artifact identity is not canonical");
  require_runner_error(
      [&] {
        static_cast<void>(runner::validate_request_envelope_and_artifacts(
            make_request({.verb = "forward", .inputs_json = dup_inputs})));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "input artifact names must be unique");
  require_runner_error(
      [&] {
        static_cast<void>(runner::validate_request_envelope_and_artifacts(
            make_request({.verb = "forward", .outputs_json = bad_output})));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "output artifact identity is not canonical");
  require_runner_error(
      [&] {
        static_cast<void>(runner::validate_request_envelope_and_artifacts(
            make_request({.verb = "forward", .outputs_json = dup_outputs})));
      },
      runner::RunnerErrorCode::invalid_artifact,
      "output artifact names must be unique");
  require_runner_error(
      [&] {
        runner::validate_request_verb_shape(
            bad_capabilities, runner::ProtocolCommand::capabilities);
      },
      runner::RunnerErrorCode::invalid_operation_shape,
      "capabilities request has an invalid operation shape");
  require_runner_error(
      [&] {
        runner::validate_request_verb_shape(bad_selftest,
                                            runner::ProtocolCommand::selftest);
      },
      runner::RunnerErrorCode::invalid_operation_shape,
      "selftest request has an invalid operation shape");
}

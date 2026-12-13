#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "forward_sequence_test_helpers.hpp"
#include "kamerton/hip/runner/process.hpp"

namespace {
using namespace kamerton::hip::runner::forward_sequence_test_helpers;

void require_inventory_refusal_before_reads(
    const std::vector<kamerton::artifacts::ArtifactPayload> &inputs,
    std::string_view cause, std::string_view process_cause = {}) {
  const auto text = request_json(true, "", inputs);
  const auto request =
      kamerton::contracts::protocol::parse_request(support::bytes(text));
  const auto admitted = native::admit_payload(configuration(true, ""));
  const std::string expected(cause);
  CHECK_THROWS_WITH_AS(detail::validate_forward_request(request, admitted),
                       expected.c_str(), runner::RunnerError);
  const auto directory = case_directory();
  process::write_fixture(directory / "request.json", support::bytes(text));
  const auto request_path = (directory / "request.json").string();
  const auto report_path = (directory / "outputs/report.json").string();
  const std::array<std::string_view, 5U> arguments{
      "forward", "--request", request_path, "--report", report_path};
  // Every artifact, including weights, is absent. I/O must not win.
  CHECK(runner::run_process(arguments) == 2);
  // Failure reports retain input identities; the2046-input control legitimately
  // exceeds this tiny fixture's usual64KiB report reader, not a product bound.
  const auto report = native::text(kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", text.size() + 65536U));
  CHECK(report.contains(process_cause.empty() ? cause : process_cause));
  CHECK(report.contains("\"status\":\"usage_or_configuration_error\""));
}

TEST_CASE("Should refuse repeated input bytes when different forward roles "
          "share an identity") {
  // Given: Two different roles with the very same authenticated input bytes.
  const std::array<std::string_view, 2U> roles{"step_00000000_input",
                                               "step_00000001_input"};
  auto inputs = sequence_inputs(roles);
  inputs.back() =
      process::tensor_input(std::string(roles.back()),
                            std::vector<std::byte>(inputs[2U].bytes().begin(),
                                                   inputs[2U].bytes().end()));
  // When: native and ordinary process admission inspect the repeated identity.
  // Then: both refuse before weight reads.
  require_inventory_refusal_before_reads(
      inputs, "forward sequence requires distinct input artifact identities");
}

TEST_CASE("Should refuse a missing control when ordered forward inputs are "
          "otherwise valid") {
  // Given: An ordinary forward sequence whose control declaration is absent.
  const std::array<std::string_view, 1U> roles{"step_00000000_input"};
  auto inputs = sequence_inputs(roles);
  inputs.erase(inputs.begin() + 1);
  // When: native and process admission inspect the missing control.
  // Then: both retain the exact control/inventory cause.
  require_inventory_refusal_before_reads(
      inputs, "forward sequence requires control and 1..2045 distinct ordered "
              "input files");
}

TEST_CASE("Should refuse duplicate controls when a forward declaration occurs "
          "twice") {
  // Given: One legitimate input but two control declarations.
  const std::array<std::string_view, 1U> roles{"step_00000000_input"};
  auto inputs = sequence_inputs(roles);
  inputs.push_back(control_input(7U));
  // When: native and ordinary publication admission inspect duplicate controls.
  // Then: their control/name uniqueness guards refuse before any file read.
  require_inventory_refusal_before_reads(
      inputs, "forward sequence control must occur exactly once",
      "input artifact names must be unique");
}

TEST_CASE("Should refuse 2046 input files when the independent retained-file "
          "bound is exceeded") {
  // Given: Just one input past the declared finite resource bound, not a huge
  // model.
  const std::array<std::string_view, 0U> roles{};
  auto inputs = sequence_inputs(roles);
  append_indexed_step_inputs(inputs, detail::maximum_forward_inputs + 1U);
  // When: inventory admission inspects the excessive retained-file count.
  // Then: it wins before missing weights can become an I/O error.
  require_inventory_refusal_before_reads(
      inputs, "forward sequence requires control and 1..2045 distinct ordered "
              "input files");
}

TEST_CASE("Should admit every actual forward when ordered roles are contiguous "
          "independent of envelope array order") {
  // Given: One weights artifact and two actual forward roles in reverse JSON
  // order.
  const std::array<std::string_view, 2U> roles{"step_00000001_input",
                                               "step_00000000_input"};
  const auto request = sequence_request(roles);
  const auto admitted = native::admit_payload(configuration(true, ""));
  // When: Host admission validates the sequence before any device operation.
  CHECK_NOTHROW(detail::validate_forward_request(request, admitted));
  // Then: This is a sequence, not a rewritten single input or a target/cache
  // request.
  CHECK(detail::is_forward_sequence(request));
  CHECK(request.inputs().size() == 4U);
  CHECK(detail::forward_sequence_count(request, control_input(7U)) == 7U);
  CHECK(request.expected_outputs().size() == 1U);
}

TEST_CASE("Should refuse the exact role cause when forward ordinals are "
          "missing or malformed") {
  // Given: Distinct malformed inventories over otherwise authentic request
  // artifacts.
  struct Case final {
    std::vector<std::string_view> roles;
    const char *message;
  };
  const std::array rows{
      Case{{"step_00000001_input"},
           "forward input ordinals must be contiguous from zero"},
      Case{{"step_00000000_input", "step_00000002_input"},
           "forward input ordinals must be contiguous from zero"},
      Case{{"step_00000000_input", "step_00000001_target"},
           "forward sequence requires exact eight-digit input roles"},
      Case{{"step_00000000_input", "input"},
           "forward sequence requires exact eight-digit input roles"},
  };
  const auto admitted = native::admit_payload(configuration(true, ""));
  for (const auto &row : rows) {
    CAPTURE(row.roles.back());
    const auto request = sequence_request(row.roles);
    // When: The host checks the sequence grammar, not hardware availability.
    // Then: Its typed refusal preserves this case's exact cause.
    CHECK_THROWS_WITH_AS(detail::validate_forward_request(request, admitted),
                         row.message, runner::RunnerError);
  }
}

TEST_CASE(
    "Should refuse the count control when its closed payload is invalid") {
  // Given: two authentic distinct inputs and no model/data file reads.
  const std::array<std::string_view, 2U> roles{"step_00000000_input",
                                               "step_00000001_input"};
  const auto request = sequence_request(roles);
  const std::array<std::string_view, 7U> invalid{
      R"({"forward_count":0,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":4097,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":true,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"extra":0,"forward_count":7,"schema":"kamerton.forward-sequence-control/v1"})",
      R"({"forward_count":7,"schema":"different"})",
      R"( {"forward_count":7,"schema":"kamerton.forward-sequence-control/v1"})"};
  for (const auto text : invalid) {
    CAPTURE(text);
    const auto control = kamerton::artifacts::ArtifactPayload(
        kamerton::contracts::protocol::OutputDeclaration(
            std::string(detail::forward_control_role),
            std::string(
                kamerton::contracts::protocol::engine_protocol_contract_id),
            "application/json", "forward-control.json"),
        support::bytes(text));
    // When: the same production parser authenticates and admits the control.
    // Then: no malformed count reaches tensor/model materialization.
    CHECK_THROWS_AS(
        static_cast<void>(detail::forward_sequence_count(request, control)),
        runner::RunnerError);
  }
  CHECK(detail::forward_sequence_count(request, control_input(4096U)) == 4096U);
}

TEST_CASE("Should report allocation failure when process capacity refuses "
          "before input reads") {
  // Given: a valid ordinary request, absent model/input files and an injected
  // limit.
  const auto inputs = inputs_for(true, "");
  const auto directory = case_directory();
  const auto request_path = (directory / "request.json").string();
  const auto report_path = (directory / "outputs/report.json").string();
  process::write_fixture(directory / "request.json",
                         support::bytes(request_json(true, "", inputs)));
  const std::array<std::string_view, 5U> arguments{
      "forward", "--request", request_path, "--report", report_path};
  // When: the real process owner reaches its known-byte check before file
  // reads.
  CHECK(runner::run_process(arguments, engine::capacity::MaterializationLimit{
                                           1U, "TEST_ONLY:process"}) == 1);
  const auto report = native::text(kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", 65536U));
  // Then: a durable failed/1 capacity report is not misclassified as artifact
  // I/O.
  CHECK(report.contains("\"reason_code\":\"allocation_failed\""));
  CHECK(report.contains("TEST_ONLY:process"));
  CHECK(report.contains("\"status\":\"failed\""));
}

TEST_CASE("Should count declared K-input bytes when forward preflight precedes "
          "weight decoding") {
  for (const bool corrupt_payload : {false, true}) {
    CAPTURE(corrupt_payload);
    // Given: Enough small distinct input packs that their joint bytes exceed
    // the weights-only guard.
    const std::array<std::string_view, 0U> roles{};
    auto inputs = sequence_inputs(roles);
    inputs[1U] = control_input(128U);
    append_indexed_step_inputs(inputs, 64U);
    std::uint64_t known = std::stoull(inputs.front().reference().byte_count());
    for (std::size_t index = 2U; index < inputs.size(); ++index) {
      known += std::stoull(inputs[index].reference().byte_count());
    }
    const auto admitted = native::admit_payload(configuration(true, ""));
    REQUIRE(known - 1U >=
            engine::capacity::known_parameter_materialization_bytes(
                admitted.model_configuration()));
    const auto directory = case_directory();
    const auto request = request_json(true, "", inputs);
    process::write_fixture(directory / "request.json", support::bytes(request));
    for (const auto &input : inputs) {
      std::vector<std::byte> bytes(input.bytes().begin(), input.bytes().end());
      if (corrupt_payload && input.reference().name() == "parameters") {
        bytes.back() ^= std::byte{1U};
      }
      process::write_fixture(directory / input.reference().path(), bytes);
    }
    const auto request_path = (directory / "request.json").string();
    const auto report_path = (directory / "outputs/report.json").string();
    const std::array<std::string_view, 5U> arguments{
        "forward", "--request", request_path, "--report", report_path};
    // When: The ordinary owner sees a finite limit just below those known raw
    // input bytes.
    CHECK(runner::run_process(arguments,
                              engine::capacity::MaterializationLimit{
                                  known - 1U, "TEST_ONLY:declared"}) == 1);
    // Then: Admitted small file extents do not require payload decoding before
    // the typed capacity cause.
    const auto report = native::text(kamerton::artifacts::read_bounded_file(
        directory / "outputs/report.json", 65536U));
    CHECK(report.contains("\"reason_code\":\"allocation_failed\""));
    CHECK(report.contains("TEST_ONLY:declared"));
    CHECK(report.contains("\"status\":\"failed\""));
    CHECK(report.contains("\"outputs\":[]"));
  }
}

TEST_CASE("Should preserve artifact classes when sequence metadata precedes "
          "capacity") {
  // Given: Real bounded files, with one malformed declaration, extent or
  // content fault.
  for (const std::string_view fault :
       {"grammar", "bound", "extent", "content"}) {
    CAPTURE(fault);
    const std::array<std::string_view, 1U> roles{"step_00000000_input"};
    const auto inputs = sequence_inputs(roles);
    const auto directory = case_directory();
    const bool content = fault == "content";
    for (const auto &input : inputs) {
      auto payload =
          std::vector<std::byte>(input.bytes().begin(), input.bytes().end());
      if (content && &input == &inputs.front()) {
        payload.front() ^= std::byte{1U};
      }
      process::write_fixture(directory / input.reference().path(), payload);
    }
    auto text = request_json(true, "", inputs);
    if (!content) {
      const std::string original =
          "\"byte_count\":\"" + inputs.front().reference().byte_count() + "\"";
      const std::string replacement =
          std::string_view(fault) == "grammar" ? "abc"
          : std::string_view(fault) == "bound" ? "18446744073709551615"
                                               : "1";
      const auto position = text.find(original);
      REQUIRE(position != std::string::npos);
      text.replace(position, original.size(),
                   "\"byte_count\":\"" + replacement + "\"");
    }
    process::write_fixture(directory / "request.json", support::bytes(text));
    const auto request_path = (directory / "request.json").string();
    const auto report_path = (directory / "outputs/report.json").string();
    const std::array<std::string_view, 5U> arguments{
        "forward", "--request", request_path, "--report", report_path};
    // When: A low capacity limit competes with malformed metadata; valid
    // metadata still hashes afterward.
    const auto limit =
        content ? std::optional<engine::capacity::MaterializationLimit>{}
                : std::optional<engine::capacity::MaterializationLimit>{
                      {1U, "TEST_ONLY:metadata"}};
    const int expected = content || std::string_view(fault) == "extent" ? 4 : 2;
    CHECK(runner::run_process(arguments, limit) == expected);
    // Then: Neither malformed declaration nor same-size content damage becomes
    // allocation_failed.
    if (std::string_view(fault) != "grammar") {
      const auto report = native::text(kamerton::artifacts::read_bounded_file(
          directory / "outputs/report.json", 65536U));
      CHECK_FALSE(report.contains("allocation_failed"));
    }
  }
}

} // namespace

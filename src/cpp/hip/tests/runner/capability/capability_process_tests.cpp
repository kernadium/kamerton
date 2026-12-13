#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <variant>

#include <unistd.h>

#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "capability_process_test_support.hpp"
#include "capability_report_test_support.hpp"
#include "capability_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/publication.hpp"

// Capability process tests. Each synchronous child completes before the next
// begins; the no-device children hide every device from their own HIP runtime.
// Earlier GPU-only ordinary fixtures may initialize HIP in the parent, but no
// parent numerical work executes while a child is running.

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace process = runner::process_test_support;
namespace graph = runner::graph_process_test_support;
namespace support = runner::test_support;
namespace capability = runner::capability_test_support;
namespace cap = runner::capability_process_test_support;
using capability::member;
using native::expect;
using process::published;

/** Retained for gpu_capability_native_tests.cpp, which reads it after this
 * binary first uses HIP in-process. */
[[nodiscard]] std::filesystem::path parity_directory() {
  return std::filesystem::path(KAMERTON_RUNNER_TEST_DIRECTORY) /
         ("capabilities-parity-" + std::to_string(::getpid()));
}

void expect_executed_evidence(const detail::JsonValue &report,
                              const detail::JsonValue &evidence) {
  const auto &device =
      std::get<detail::JsonValue::Array>(
          member(member(report, "capabilities"), "device_rows").storage)
          .front();
  const auto &target = std::get<std::string>(
      member(member(device, "target_identity"), "value").storage);
  const auto &probes = std::get<detail::JsonValue::Array>(
      member(evidence, "dtype_route_probes").storage);
  const auto &answer = member(probes.front(), "known_answer");
  expect(target.starts_with("gfx1151") &&
             std::get<std::string>(
                 member(member(evidence, "runtime_device"), "gcn_arch_name")
                     .storage) == target &&
             std::get<std::string>(
                 member(answer, "runtime_architecture").storage) == target,
         "the target identity is not the executing device's gcnArchName");
  const auto &observed = std::get<detail::JsonValue::Array>(
      member(answer, "observed_words").storage);
  expect(observed.size() == 2U &&
             capability::word_of(observed[0]) == 0x41600000U &&
             capability::word_of(observed[1]) == 0x42000000U,
         "the executed bf16 known answer is not the expected vendor words");
}

TEST_CASE("Should publish reverifiable gfx1151 capability evidence when the "
          "process executes the capabilities verb") {
  // Given: the admitted gfx1151 capabilities request, retained for the
  // in-process parity case.
  const auto request_text = support::request_json(
      "capabilities", false, false, "{}", graph::device_execution());
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(request_text));
  const auto directory = parity_directory();
  expect(std::filesystem::create_directories(directory),
         "capability parity directory already exists");
  graph::retain_request(directory, request_text, {});
  // When: the ordinary executable runs the verb on the device.
  expect(process::run_executable(directory, "capabilities") == 0,
         "gfx1151 capabilities failed");
  const auto report_bytes = published(directory, "report.json");
  const auto evidence_bytes = published(directory, "capabilities.json");
  const auto report = detail::parse_protocol_json(report_bytes);
  const auto evidence = detail::parse_protocol_json(evidence_bytes);
  // Then: this process's reader reverifies the published evidence; fp32 is
  // present by its executed known answer on the observed device; and the
  // native composition of the recorded observation and producer reproduces
  // both published files byte for byte.
  const auto &outputs =
      std::get<detail::JsonValue::Array>(member(report, "outputs").storage);
  const runner::ExecutionResult reverified(
      0U, report_bytes,
      {::kamerton::artifacts::ArtifactPayload(
          detail::parse_artifact_reference(outputs.front(), "output"),
          evidence_bytes)});
  detail::authenticate_report(request, reverified);
  const auto &resident_rows = std::get<detail::JsonValue::Array>(
      member(member(report, "capabilities"), "resident_forward_sequence")
          .storage);
  expect(!resident_rows.empty(),
         "executed resident route observations are absent");
  for (const auto &row : resident_rows) {
    expect(std::get<std::string>(member(row, "status").storage) ==
               "implemented",
           "an admitted physical route did not execute its resident owner");
  }
  runner::capability_report_test_support::check_only_bf16_and_target(report);
  expect_executed_evidence(report, evidence);
  const auto recorded = capability::recorded_publication(report, evidence);
  expect(recorded.producer_argv == capability::canonical_argv(),
         "producer_argv does not name the canonical relative invocation");
  const auto recomposed = detail::capability_result(
      request, capability::execution_of(request),
      capability::recorded_observation(evidence), recorded);
  expect(std::ranges::equal(recomposed.report_bytes(), report_bytes) &&
             std::ranges::equal(recomposed.outputs().front().bytes(),
                                evidence_bytes),
         "native composition differs from the process publication");
}

TEST_CASE(
    "Should preserve route refusal classes and publish nothing when the device "
    "route observes no HIP device") {
  // Given: each refusal-relevant gfx1151 request and a child environment in
  // which HIP exposes no device (HIP_VISIBLE_DEVICES=-1 causes
  // hipGetDeviceCount to return hipErrorNoDevice).
  const std::array<std::string, 1U> hidden{"HIP_VISIBLE_DEVICES=-1"};
  for (const auto &route : cap::device_route_cases()) {
    CAPTURE(route.verb);
    const auto directory = process::case_directory("no-device");
    graph::retain_request(directory, route.request, route.inputs);
    // When: the ordinary device executable runs without a visible device.
    const int exit = process::run_executable(directory, route.verb, hidden);
    // Then: implemented verbs refuse under the advertised target predicate
    // with the native refusal's exact bytes.
    cap::expect_route_outcome(route, directory, exit);
  }
}

} // namespace

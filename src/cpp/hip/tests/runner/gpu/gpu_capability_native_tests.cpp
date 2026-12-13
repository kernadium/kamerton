#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>

#include <unistd.h>

#include "../../../source/runner/capability/capability_route.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../capability/capability_test_support.hpp"
#include "../graph_process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/application.hpp"

// In-process gfx1151 capability parity. It runs after every GPU child of this
// binary (file order: capability_process_tests.cpp retained the process
// publication this case compares with) and after the first in-process HIP use
// in gpu_backward_process_tests.cpp.

namespace {
namespace runner = kamerton::hip::runner;
namespace detail = runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace graph = runner::graph_process_test_support;
namespace support = runner::test_support;
namespace capability = runner::capability_test_support;
using native::expect;

constexpr std::uint64_t maximum_report_bytes = 16ULL * 1024ULL * 1024ULL;

TEST_CASE("Should reproduce the process capability publication from its own "
          "observation when the verb runs in-process") {
  // Given: the process publication retained by the capability process test
  // and the same request.
  const auto directory = std::filesystem::path(KAMERTON_RUNNER_TEST_DIRECTORY) /
                         ("capabilities-parity-" + std::to_string(::getpid()));
  expect(std::filesystem::exists(directory / "outputs/report.json"),
         "run the capability process test first: its publication is absent");
  const auto process_report = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs/report.json", maximum_report_bytes);
  const auto process_evidence = ::kamerton::artifacts::read_bounded_file(
      directory / "outputs/capabilities.json", maximum_report_bytes);
  const auto request = ::kamerton::contracts::protocol::parse_request(
      support::bytes(support::request_json("capabilities", false, false, "{}",
                                           graph::device_execution())));
  // When: this process executes the verb natively on its own device and its
  // observation is recomposed under the process's producer binding.
  const auto result = runner::execute_request(request, {});
  REQUIRE(result.exit_code() == 0U);
  detail::authenticate_report(request, result);
  const auto native_evidence =
      detail::parse_protocol_json(result.outputs().front().bytes());
  const auto recomposed = detail::capability_result(
      request, capability::execution_of(request),
      capability::recorded_observation(native_evidence),
      capability::recorded_publication(
          detail::parse_protocol_json(process_report),
          detail::parse_protocol_json(process_evidence)));
  // Then: the native observation equals the process observation in every
  // recorded field, so only the producer binding (the executing image)
  // distinguishes the two publications.
  expect(std::ranges::equal(recomposed.report_bytes(), process_report) &&
             std::ranges::equal(recomposed.outputs().front().bytes(),
                                process_evidence),
         "native and process capability observations differ");
}

} // namespace

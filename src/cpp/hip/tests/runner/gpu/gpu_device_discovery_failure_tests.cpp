#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "../graph_process_test_support.hpp"
#include "../process_test_support.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/hip/runner/process.hpp"

// HIP defines __noinline__; parse the standard/project headers before its
// macros.
#include <hip/hip_runtime.h>

namespace {
struct DeviceCountReply final {
  hipError_t status;
  int count;
  std::uint32_t successful_queries_before_fault = 0U;
};

// Test-target-only interposition, never a production flag or accumulated
// history.
thread_local std::optional<DeviceCountReply> injected_reply;

class ScopedDeviceCountReply final {
public:
  explicit ScopedDeviceCountReply(DeviceCountReply reply)
      : previous_(injected_reply) {
    injected_reply = reply;
  }
  ~ScopedDeviceCountReply() { injected_reply = previous_; }
  ScopedDeviceCountReply(const ScopedDeviceCountReply &) = delete;
  ScopedDeviceCountReply &operator=(const ScopedDeviceCountReply &) = delete;

private:
  std::optional<DeviceCountReply> previous_;
};
} // namespace

extern "C" hipError_t __real_hipGetDeviceCount(int *count);
extern "C" hipError_t __wrap_hipGetDeviceCount(int *count);
extern "C" hipError_t __wrap_hipGetDeviceCount(int *count) {
  if (injected_reply.has_value()) {
    if (injected_reply->successful_queries_before_fault != 0U) {
      --injected_reply->successful_queries_before_fault;
      return __real_hipGetDeviceCount(count);
    }
    *count = injected_reply->count;
    return injected_reply->status;
  }
  return __real_hipGetDeviceCount(count);
}

namespace {
namespace runner = kamerton::hip::runner;
namespace process = runner::process_test_support;
namespace support = runner::test_support;
namespace graph = runner::graph_process_test_support;

void require_published_device_count_outcome(DeviceCountReply reply,
                                            int expected,
                                            std::string_view cause) {
  const auto directory = process::case_directory();
  process::write_fixture(
      directory / "request.json",
      support::bytes(support::request_json("capabilities", false, false, "{}",
                                           graph::device_execution())));
  const auto request_path = (directory / "request.json").string();
  const auto report_path = (directory / "outputs/report.json").string();
  const std::array<std::string_view, 5U> arguments{
      "capabilities", "--request", request_path, "--report", report_path};
  const ScopedDeviceCountReply fault(reply);
  CHECK(runner::run_process(arguments) == expected);
  const auto report = kamerton::hip::engine::test_support::text(
      kamerton::artifacts::read_bounded_file(directory / "outputs/report.json",
                                             65536U));
  CHECK(report.contains(cause));
  const auto status = expected == 1   ? "\"status\":\"failed\""
                      : expected == 0 ? "\"status\":\"success\""
                                      : "\"status\":\"capability_refused\"";
  CHECK(report.contains(status));
  if (expected == 1) {
    CHECK(report.contains(hipGetErrorString(reply.status)));
    CHECK(report.contains("\"refusal\":null"));
  }
}

TEST_CASE("Should retain runtime failure when real capability discovery fails "
          "unexpectedly") {
  // Given: The real HIP device-query call is the sole test-target interposed
  // boundary.
  // When: discovery receives an unexpected driver status at each query stage.
  // Then: it fails with its actual cause, not target absence.
  require_published_device_count_outcome({hipErrorUnknown, 0}, 1,
                                         "hipGetDeviceCount");
  // The initial device query passes, then the actual DeviceContext acquisition
  // fails.
  require_published_device_count_outcome({hipErrorUnknown, 0, 1U}, 1,
                                         "hipGetDeviceCount");
  // Query plus the BF16 known-answer owner pass; failure is then inside the
  // resident capability owner's query path.
  require_published_device_count_outcome({hipErrorUnknown, 0, 2U}, 1,
                                         "hipGetDeviceCount");
}

TEST_CASE("Should preserve device absence when real capability discovery "
          "observes no device") {
  // Given: Both explicit absent-device outcomes, not arbitrary runtime errors.
  // When: the actual ordinary runner observes an explicit absent-device reply.
  // Then: it publishes its existing typed target refusal.
  require_published_device_count_outcome({hipSuccess, 0}, 5,
                                         "target_identity_not_observed");
  require_published_device_count_outcome({hipErrorNoDevice, 0}, 5,
                                         "target_identity_not_observed");
  // The same explicit absence after target/dtype observation is nonaffirmative
  // resident support, not an unexpected engine failure.
  require_published_device_count_outcome({hipErrorNoDevice, 0, 2U}, 0,
                                         "\"status\":\"not_started\"");
}

TEST_CASE(
    "Should forward to real HIP discovery when no test fault is installed") {
  // Given: No injected reply survives any preceding scope, including failed
  // assertions.
  REQUIRE_FALSE(injected_reply.has_value());
  int real_count = 0;
  int wrapped_count = 0;
  // When: The device-only test's wrapper is used in its ordinary default state.
  const auto real_status = __real_hipGetDeviceCount(&real_count);
  const auto wrapped_status = __wrap_hipGetDeviceCount(&wrapped_count);
  // Then: It preserves actual runtime success/count, without synthetic physical
  // evidence.
  CHECK(wrapped_status == real_status);
  CHECK(wrapped_count == real_count);
}
} // namespace

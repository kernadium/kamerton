#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include "roof_probe/errors.hpp"
#include "roof_probe/gpu_errors.hpp"
#include <array>
#include <string>

namespace kamerton::roof_probe {
namespace {
template <typename Check>
std::string outcome(Check check, const hipError_t status) {
  try {
    check(status, "stand-in status");
    return "success";
  } catch (const CapabilityRefusal &error) {
    return "refusal:" + error.reason();
  } catch (const ProbeError &) {
    return "failure";
  }
}

TEST_CASE("Should refuse missing devices when initial discovery observes "
          "device absence") {
  // Given: SDK status values, not a device call or a fabricated physical
  // result.
  REQUIRE(outcome(check_hip, hipSuccess) == "success");
  REQUIRE(outcome(check_hip_device_discovery, hipSuccess) == "success");
  // When: discovery and post-discovery checks consume the same SDK statuses.
  // Then: absent-device statuses are failures after discovery, not refusals.
  for (const auto status : {hipErrorNoDevice, hipErrorInvalidDevice}) {
    CHECK(outcome(check_hip_device_discovery, status) ==
          "refusal:gpu_device_unavailable");
    CHECK(outcome(check_hip, status) == "failure");
  }
  CHECK(outcome(check_hip_device_discovery, hipErrorUnknown) == "failure");
}

TEST_CASE("Should require a positive L2 extent when the device query cannot "
          "supply one") {
  // Given: a positive query control and absent/invalid query stand-ins.
  REQUIRE(require_device_l2_bytes(4096) == 4096);
  // When: the L2 guard consumes absent or invalid query values.
  // Then: only the unavailable query cases raise the typed refusal.
  for (const int value : {0, -1}) {
    try {
      static_cast<void>(require_device_l2_bytes(value));
      FAIL("missing L2 query was admitted");
    } catch (const CapabilityRefusal &error) {
      CHECK(error.reason() == "gpu_l2_cache_unavailable");
    }
  }
}
} // namespace
} // namespace kamerton::roof_probe

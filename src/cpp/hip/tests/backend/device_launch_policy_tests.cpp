#include "doctest/doctest.h"

#include <cstdint>
#include <stdexcept>

#include "../../source/backend/hip_device/occupancy_workgroup_cache.hpp"

namespace {
using kamerton::hip::backend::detail::OccupancyWorkgroupCache;

TEST_CASE("Should query each changed device when a launcher revisits its first "
          "device") {
  // Given: one launcher entry and device-dependent validated query results.
  OccupancyWorkgroupCache cache;
  int queries = 0;
  const auto query = [&] {
    ++queries;
    return static_cast<std::uint32_t>(queries);
  };
  // When: A-A-B-A visits reuse only the immediately matching device.
  CHECK(cache.workgroup_size_for(0, query) == 1U);
  CHECK(cache.workgroup_size_for(0, query) == 1U);
  CHECK(cache.workgroup_size_for(1, query) == 2U);
  CHECK(cache.workgroup_size_for(0, query) == 3U);
  // Then: a changed device cannot inherit another device's cached choice.
  CHECK(queries == 3);
}

TEST_CASE(
    "Should retain the prior device entry when an occupancy query fails") {
  // Given: an admitted choice and a failed query for another device.
  OccupancyWorkgroupCache cache;
  CHECK(cache.workgroup_size_for(0, [] { return 64U; }) == 64U);
  const auto failed_query = [] -> std::uint32_t {
    throw std::runtime_error("occupancy query failed");
  };
  // When: a failed query must not publish a partial entry or replace the prior
  // one.
  bool query_failed = false;
  try {
    static_cast<void>(cache.workgroup_size_for(1, failed_query));
  } catch (const std::runtime_error &) {
    query_failed = true;
  }
  CHECK(query_failed);
  CHECK(cache.workgroup_size_for(0, failed_query) == 64U);
  // Then: a successful retry selects and publishes its own device's result.
  CHECK(cache.workgroup_size_for(1, [] { return 32U; }) == 32U);
}

TEST_CASE("Should keep launchers independent when their kernels share a "
          "pointer type") {
  // Given: distinct launcher-owned entries and two queries of the same C++
  // type.
  OccupancyWorkgroupCache first;
  OccupancyWorkgroupCache second;
  const auto first_query = +[] { return 64U; };
  const auto second_query = +[] { return 32U; };
  // When: both launchers use the same device ordinal.
  CHECK(first.workgroup_size_for(0, first_query) == 64U);
  CHECK(second.workgroup_size_for(0, second_query) == 32U);
  // Then: neither cache is keyed merely by the common function-pointer type.
  CHECK(first.workgroup_size_for(0, second_query) == 64U);
  CHECK(second.workgroup_size_for(0, first_query) == 32U);
}
} // namespace

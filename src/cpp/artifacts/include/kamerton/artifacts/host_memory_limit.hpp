#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kamerton::artifacts {

/** Observed host physical/cgroup memory bound in bytes with its runtime query
 * source label. */
struct MaterializationLimit final {
  std::uint64_t bytes;
  std::string source;
};

/** runtime_query of host memory LIMITS (`/proc/meminfo` MemTotal and active
 * cgroupv2 ancestor `memory.max`), never MemAvailable or sampled free memory.
 */
[[nodiscard]] std::optional<MaterializationLimit>
query_host_materialization_limit(std::string_view proc_root);

/** runtime_query of host memory LIMITS rooted at `/proc`. */
[[nodiscard]] inline std::optional<MaterializationLimit>
query_host_materialization_limit() {
  return query_host_materialization_limit("/proc");
}

} // namespace kamerton::artifacts

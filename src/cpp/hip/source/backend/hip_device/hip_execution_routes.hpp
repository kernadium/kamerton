#pragma once

#include <array>
#include <string_view>

#include "kamerton/configuration/configuration.hpp"

namespace kamerton::hip::backend::detail {

/** Public route identity only: runtime availability remains an executed query.
 * Provider identifies the hipBLASLt driver; this table neither creates a host
 * fallback nor selects a new numerical path. */
struct HipExecutionRoute final {
  std::string_view configuration_id;
  std::string_view provider_id;
  std::string_view provider_route_id;
  std::string_view compute_dtype;
  configuration::NumericDataType compute_data_type;
};

struct HipExecutionRouteTable final {
  std::string_view engine_id;
  std::string_view backend_id;
  std::string_view target_id;
  /** compile_target: the device this route's registered identity names; the
   * build refuses to compile the device route for any other offload target,
   * and startup refuses any other runtime device. */
  std::string_view device_id;
  /** compile_target: required by the declared route, not a runtime query or
   * proof of the actual CMAKE_HIP_ARCHITECTURES used to build a binary. */
  std::string_view compile_target;
  std::string_view master_dtype;
  std::string_view accumulation_dtype;
  std::string_view materialization_permission;
  HipExecutionRoute bf16;

  [[nodiscard]] constexpr std::array<HipExecutionRoute, 1U> routes() const {
    return {bf16};
  }
};

inline constexpr HipExecutionRouteTable hip_execution_routes{
    .engine_id = "cpp_hip",
    .backend_id = "rocm_hip",
    .target_id = "gpu",
    .device_id = "gfx1151",
    .compile_target = "gfx1151",
    .master_dtype = "fp32",
    .accumulation_dtype = "fp32",
    .materialization_permission = "forbid",
    .bf16 =
        {
            .configuration_id = "cpp_hip_rocm_gfx1151_bf16",
            .provider_id = "hipblaslt",
            .provider_route_id = "cpp_hip.rocm_hip.hipblaslt",
            .compute_dtype = "bf16",
            .compute_data_type = configuration::NumericDataType::bf16,
        },
};

/** HIP gcnArchName may append colon-delimited target features, never a
 * different processor sharing the requested token's prefix. */
[[nodiscard]] inline bool
hip_device_identity_matches(std::string_view architecture,
                            std::string_view requested_device) {
  return architecture == requested_device ||
         (architecture.starts_with(requested_device) &&
          architecture.size() > requested_device.size() &&
          architecture[requested_device.size()] == ':');
}

} // namespace kamerton::hip::backend::detail

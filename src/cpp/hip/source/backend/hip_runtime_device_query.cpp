#include "hip_device/hip_device_executor.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>

#include "hip_device/hip_device_resources.hpp"
#include "hip_device/hip_device_validation.hpp"
#include "hip_device/hip_execution_routes.hpp"

namespace kamerton::hip::backend {
namespace {

[[nodiscard]] std::string text_of(std::span<const char> characters) {
  return {characters.begin(), std::ranges::find(characters, '\0')};
}

} // namespace

RuntimeDeviceQuery query_runtime_device() {
  RuntimeDeviceQuery query;
  std::int32_t count = 0;
  const auto count_status = hipGetDeviceCount(&count);
  if (count_status == hipErrorNoDevice ||
      (count_status == hipSuccess && count == 0)) {
    return query;
  }
  detail::require_hip(count_status, "hipGetDeviceCount");
  std::int32_t ordinal = 0;
  const auto device_status = hipGetDevice(&ordinal);
  if (device_status == hipErrorNoDevice) {
    return query;
  }
  detail::require_hip(device_status, "hipGetDevice");
  hipDeviceProp_t properties{};
  const auto properties_status = hipGetDeviceProperties(&properties, ordinal);
  if (properties_status == hipErrorNoDevice) {
    return query;
  }
  detail::require_hip(properties_status, "hipGetDeviceProperties");
  query.available = true;
  query.device_ordinal = ordinal;
  query.device_name = text_of(properties.name);
  query.architecture = text_of(properties.gcnArchName);
  query.compute_unit_count = properties.multiProcessorCount;
  query.warp_size = properties.warpSize;
  query.shared_memory_per_block = properties.sharedMemPerBlock;
  return query;
}

bool route_admits(const configuration::ExecutionConfiguration &execution) {
  try {
    detail::require_graph_execution_configuration(execution);
  } catch (const DeviceBackendError &) {
    return false;
  }
  return true;
}

} // namespace kamerton::hip::backend

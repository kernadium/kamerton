#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../../optimizer/device/device_port.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/tensor.hpp"

namespace kamerton::hip::backend {

namespace detail {
class DeviceContext;
class DeviceFinalNormalizedResidualGraphForwardState;
class DeviceInputProjectedResidualGraphForwardState;
class DeviceGraphLossForwardState;
class DeviceOutputProjectedResidualGraphForwardState;
class DeviceResidualGraphForwardState;
class DeviceSoftmaxCrossEntropyActivationCache;
class HipBlasLtHandle;
} // namespace detail
class HipOptimizerDevicePort;

enum class DeviceBackendErrorCode : std::uint8_t {
  no_device,
  runtime_failure,
  library_failure,
  unsupported_execution_configuration,
  invalid_extent,
  stale_or_missing_activation_cache,
  provider_problem_unsupported,
};

class DeviceBackendError final : public std::runtime_error {
public:
  DeviceBackendError(DeviceBackendErrorCode code, std::string_view message);

  [[nodiscard]] DeviceBackendErrorCode code() const noexcept { return code_; }

private:
  DeviceBackendErrorCode code_;
};

enum class MatrixStorageOrder : std::uint8_t {
  row_major,
  column_major,
};

/** Candidate-only evidence for one physically executed device operation. */
struct DeviceRouteEvidence final {
  std::string backend_id;
  std::string provider_id;
  std::string configuration_id;
  std::string requested_target_id;
  std::string requested_device_id;
  std::string runtime_device_name;
  std::string runtime_architecture;
  std::string numeric_route;
  std::string reduction_route;
  std::string contraction_policy;
  std::string nonfinite_status_route;
  std::size_t layout_materialization_count;
};

/** One executed observation of the HIP device this process's runtime selects
 * (the same hipGetDevice selection DeviceContext makes), taken without a
 * stream, library handle or kernel. `available` is false when the runtime
 * exposes no device or cannot resolve or describe the selected one. */
struct RuntimeDeviceQuery final {
  bool available = false;
  std::int32_t device_ordinal = 0;
  std::string device_name;
  std::string architecture;
  // runtime_query: filled from hipGetDeviceProperties by query_runtime_device;
  // zero only until queried or when no device is available.
  std::int64_t compute_unit_count = 0;
  std::int64_t warp_size = 0;
  std::uint64_t shared_memory_per_block = 0;
};

[[nodiscard]] RuntimeDeviceQuery query_runtime_device();

/** Whether the execution project-owned route's own admission, which every
 * execution device operation runs first, accepts one execution identity. */
[[nodiscard]] bool
route_admits(const configuration::ExecutionConfiguration &execution);

} // namespace kamerton::hip::backend

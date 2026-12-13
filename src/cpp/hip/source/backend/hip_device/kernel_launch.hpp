#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "hip_device_types.hpp"
#include "hip_device_validation.hpp"
#include "occupancy_workgroup_cache.hpp"

namespace kamerton::hip::backend::detail {

/** Grid and workgroup of a kernel that gives each output element its own
 * thread. */
struct ElementLaunch final {
  dim3 grid;
  dim3 workgroup;
};

/** The element count and the distinct occupancy/grid diagnostics of a launch.
 */
struct ElementLaunchRequest final {
  std::uint64_t element_count;
  std::string_view occupancy_role;
  std::string_view grid_role;
};

/** One thread per matrix element; widen before multiplying the dimensions. */
[[nodiscard]] constexpr ElementLaunchRequest
matrix_element_request(std::uint32_t rows, std::uint32_t columns,
                       std::string_view occupancy_role,
                       std::string_view grid_role) {
  return {
      .element_count = static_cast<std::uint64_t>(rows) * columns,
      .occupancy_role = occupancy_role,
      .grid_role = grid_role,
  };
}

/** runtime_query: the workgroup size HIP's occupancy calculator
 * (hipOccupancyMaxPotentialBlockSize) selects for `kernel` on the current
 * device, from that device's limits and the kernel's compiled register and LDS
 * use. Every kernel launched with it computes each output in one thread, in
 * the same operation order for any workgroup size, so the size changes
 * scheduling only, never a result bit. */
template <typename Kernel>
[[nodiscard]] std::uint32_t
occupancy_workgroup_size(Kernel kernel, std::string_view role,
                         OccupancyWorkgroupCache &cache) {
  int device_ordinal = 0;
  const hipError_t device_status = hipGetDevice(&device_ordinal);
  if (device_status != hipSuccess) {
    throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                             std::string("HIP device query failed for ") +
                                 std::string(role) + ": " +
                                 hipGetErrorString(device_status));
  }
  return cache.workgroup_size_for(device_ordinal, [&] {
    int minimum_grid_size = 0;
    int workgroup_size = 0;
    const hipError_t status = hipOccupancyMaxPotentialBlockSize(
        &minimum_grid_size, &workgroup_size, kernel, 0U, 0);
    if (status != hipSuccess || workgroup_size <= 0) {
      throw DeviceBackendError(DeviceBackendErrorCode::runtime_failure,
                               std::string("HIP occupancy query failed for ") +
                                   std::string(role) + ": " +
                                   hipGetErrorString(status));
    }
    return static_cast<std::uint32_t>(workgroup_size);
  });
}

/** Enough `workgroup_size`-thread workgroups for one thread per element. */
[[nodiscard]] inline ElementLaunch element_launch(std::uint64_t element_count,
                                                  std::uint32_t workgroup_size,
                                                  std::string_view role) {
  const std::uint64_t workgroups =
      (element_count + workgroup_size - 1U) / workgroup_size;
  return {
      .grid = dim3(checked_grid_dimension(workgroups, role)),
      .workgroup = dim3(workgroup_size),
  };
}

/** Query occupancy before validating the grid, using the caller's own cache. */
template <typename Kernel>
[[nodiscard]] ElementLaunch
occupancy_element_launch(Kernel kernel, OccupancyWorkgroupCache &cache,
                         ElementLaunchRequest request) {
  return element_launch(
      request.element_count,
      occupancy_workgroup_size(kernel, request.occupancy_role, cache),
      request.grid_role);
}

/** One cache per statically bound kernel and host thread. */
template <auto Kernel>
[[nodiscard]] OccupancyWorkgroupCache &kernel_occupancy_workgroup_cache() {
  static thread_local OccupancyWorkgroupCache workgroup_cache;
  return workgroup_cache;
}

/** Bind one kernel to occupancy and its zero-LDS element launch. The typed
 * launcher owns the device-keyed cache; ABI arguments remain explicit. */
template <auto Kernel, typename... Arguments>
void launch_occupancy_element_kernel(ElementLaunchRequest request,
                                     hipStream_t stream,
                                     Arguments &&...arguments) {
  const auto launch = occupancy_element_launch(
      Kernel, kernel_occupancy_workgroup_cache<Kernel>(), request);
  Kernel<<<launch.grid, launch.workgroup, 0U, stream>>>(
      std::forward<Arguments>(arguments)...);
}

/** The element of an element launch that the calling thread computes. */
[[nodiscard]] __device__ inline std::uint64_t launched_element() {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  return (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  // NOLINTEND(readability-static-accessed-through-instance)
}

/** One element of a row-major matrix computed by one thread of an element
 * launch; `row` is past the last row for the threads of the last, partial
 * workgroup. */
struct LaunchedMatrixElement final {
  std::uint64_t index;
  std::uint64_t row;
  std::uint64_t column;
};

[[nodiscard]] __device__ inline LaunchedMatrixElement
launched_matrix_element(std::uint64_t columns) {
  const std::uint64_t index = launched_element();
  return {.index = index, .row = index / columns, .column = index % columns};
}

} // namespace kamerton::hip::backend::detail

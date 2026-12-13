#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_compute_element.hpp"

namespace kamerton::kokkos::backend {

using DeviceExecutionSpace = Kokkos::DefaultExecutionSpace;
using DeviceMemorySpace = DeviceExecutionSpace::memory_space;

// Require an explicitly supported default execution space so generic Kokkos
// idioms never silently fall back to an unintended backend.
#ifdef KOKKOS_ENABLE_HIP
static_assert(std::is_same_v<DeviceExecutionSpace, Kokkos::HIP>,
              "The Kokkos HIP route requires HIP as its default space");
#elifdef KOKKOS_ENABLE_OPENMP
static_assert(std::is_same_v<DeviceExecutionSpace, Kokkos::OpenMP>,
              "The Kokkos OpenMP route requires OpenMP as its default space");
#else
static_assert(false,
              "Kamerton Kokkos requires HIP or OpenMP as its default space");
#endif

namespace detail {
struct DeviceTensorViewAccess;
}

template <DeviceComputeElement Element>
using DeviceStorage = Kokkos::View<Element *, DeviceMemorySpace>;
template <DeviceComputeElement Element>
using ConstDeviceStorage = Kokkos::View<const Element *, DeviceMemorySpace>;

using DeviceFloatStorage = DeviceStorage<float>;
using ConstDeviceFloatStorage = ConstDeviceStorage<float>;
using DeviceBFloat16Storage = DeviceStorage<DeviceBFloat16>;
using ConstDeviceBFloat16Storage = ConstDeviceStorage<DeviceBFloat16>;

enum class DeviceErrorCode : std::uint8_t {
  kokkos_not_initialized,
  unsupported_source_dtype,
  storage_extent_mismatch,
  storage_identity_mismatch,
  rank_mismatch,
  dimension_mismatch,
  shared_dimension_mismatch,
  shape_mismatch,
  class_index_out_of_range,
  invalid_epsilon,
  element_count_overflow,
  stale_or_missing_cache,
  runtime_failure,
  non_finite,
};

[[nodiscard]] std::string_view identifier(DeviceErrorCode code);

class DeviceError final : public std::runtime_error {
public:
  DeviceError(DeviceErrorCode code, std::string_view message);

  [[nodiscard]] DeviceErrorCode code() const noexcept { return code_; }

private:
  DeviceErrorCode code_;
};

/** A borrowed device allocation bound to one validated logical descriptor. */
template <DeviceComputeElement Element> class BasicDeviceTensorView final {
public:
  using element_type = Element;

  BasicDeviceTensorView(const DeviceStorage<Element> &storage,
                        contracts::TensorViewDescriptor descriptor);

  [[nodiscard]] const ConstDeviceStorage<Element> &storage() const noexcept {
    return storage_;
  }
  [[nodiscard]] const contracts::TensorViewDescriptor &
  descriptor() const noexcept {
    return descriptor_;
  }

private:
  friend struct detail::DeviceTensorViewAccess;

  ConstDeviceStorage<Element> storage_;
  contracts::TensorViewDescriptor descriptor_;
};

using DeviceTensorView = BasicDeviceTensorView<float>;
using DeviceBFloat16TensorView = BasicDeviceTensorView<DeviceBFloat16>;

/** Family-local evidence for one physically executed Kokkos/HIP route. */
struct DeviceRouteEvidence final {
  std::string runtime_architecture;
  std::string_view provider_id;
  std::string_view numeric_route;
  std::string_view reduction_route;
  std::string_view contraction_policy;
  std::string_view nonfinite_status_route;
  std::uint64_t layout_materialization_count;
};

} // namespace kamerton::kokkos::backend

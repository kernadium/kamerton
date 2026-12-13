#include "kamerton/kokkos/backend/device_tensor.hpp"

#ifdef KOKKOS_ENABLE_HIP
#include <hip/hip_runtime_api.h>
#elifdef KOKKOS_ENABLE_OPENMP
#include <fstream>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "device_tensor_internal.hpp"
#include "kamerton/contracts/element_data_type.hpp"

namespace kamerton::kokkos::backend {
namespace {

#ifdef KOKKOS_ENABLE_HIP
void require_hip(hipError_t status, std::string_view operation) {
  if (status == hipSuccess) {
    return;
  }
  throw DeviceError(DeviceErrorCode::runtime_failure,
                    std::string(operation) + ": " + hipGetErrorString(status));
}
#elifdef KOKKOS_ENABLE_OPENMP
[[nodiscard]] std::string observed_host_cpu_name() {
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (!line.starts_with("model name")) {
      continue;
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const std::size_t start = line.find_first_not_of(" \t", colon + 1U);
    if (start != std::string::npos) {
      return line.substr(start);
    }
  }
  return "host_cpu";
}
#endif

} // namespace

std::string_view identifier(DeviceErrorCode code) {
  static constexpr std::array<std::string_view, 14U> names{
      "kokkos_not_initialized",
      "unsupported_source_dtype",
      "storage_extent_mismatch",
      "storage_identity_mismatch",
      "rank_mismatch",
      "dimension_mismatch",
      "shared_dimension_mismatch",
      "shape_mismatch",
      "class_index_out_of_range",
      "invalid_epsilon",
      "element_count_overflow",
      "stale_or_missing_cache",
      "runtime_failure",
      "non_finite",
  };
  static_assert(std::to_underlying(DeviceErrorCode::non_finite) + 1U ==
                names.size());
  const auto index = std::to_underlying(code);
  if (index >= names.size()) {
    throw std::invalid_argument("device error code is outside the registry");
  }
  return names.at(index);
}

DeviceError::DeviceError(DeviceErrorCode code, std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {
  static_cast<void>(identifier(code));
}

template <DeviceComputeElement Element>
BasicDeviceTensorView<Element>::BasicDeviceTensorView(
    const DeviceStorage<Element> &storage,
    contracts::TensorViewDescriptor descriptor)
    : storage_(storage), descriptor_(descriptor) {
  constexpr auto expected_dtype = std::is_same_v<Element, float>
                                      ? contracts::ElementDataType::binary32
                                      : contracts::ElementDataType::bfloat16;
  detail::require_valid_device_tensor_view(
      storage, descriptor_, expected_dtype,
      {
          .not_initialized =
              "Kokkos must be initialized before device tensor admission",
          .dtype_mismatch =
              "device tensor dtype differs from its physical element",
          .extent_mismatch =
              "device storage extent differs from its descriptor",
          .identity_mismatch =
              "device storage identity does not authenticate its allocation",
      });
}

template class BasicDeviceTensorView<float>;
template class BasicDeviceTensorView<DeviceBFloat16>;

namespace detail {

std::atomic<ExecutionSpaceFenceWait> &
execution_space_fence_wait_slot() noexcept {
  static std::atomic<ExecutionSpaceFenceWait> slot{nullptr};
  return slot;
}

ScopedDeferredStatusPhase *&ScopedDeferredStatusPhase::active_slot() noexcept {
  thread_local ScopedDeferredStatusPhase *slot = nullptr;
  return slot;
}

ScopedSessionStoragePool *&ScopedSessionStoragePool::active_slot() noexcept {
  thread_local ScopedSessionStoragePool *slot = nullptr;
  return slot;
}

void unwind_deferred_status_phase(
    const DeviceExecutionSpace &execution_space) noexcept {
#ifdef KOKKOS_ENABLE_HIP
  static_cast<void>(hipStreamSynchronize(execution_space.hip_stream()));
#elifdef KOKKOS_ENABLE_OPENMP
  static_cast<void>(execution_space);
#endif
}

int execution_device_ordinal(
    const DeviceExecutionSpace &execution_space) noexcept {
#ifdef KOKKOS_ENABLE_HIP
  return execution_space.hip_device();
#elifdef KOKKOS_ENABLE_OPENMP
  static_cast<void>(execution_space);
  return 0;
#endif
}

RuntimeVersions runtime_versions() {
  RuntimeVersions versions{};
#ifdef KOKKOS_ENABLE_HIP
  require_hip(hipRuntimeGetVersion(&versions.hip_runtime),
              "hipRuntimeGetVersion");
  require_hip(hipDriverGetVersion(&versions.hip_driver), "hipDriverGetVersion");
#endif
  return versions;
}

DeviceTensorLayout
make_device_layout(const contracts::TensorViewDescriptor &descriptor) {
  DeviceTensorLayout layout;
  layout.storage_offset_elements = descriptor.storage_offset_elements();
  layout.rank = descriptor.shape().rank();
  for (std::size_t axis = 0U; axis < descriptor.shape().rank(); ++axis) {
    layout.dimensions[axis] = descriptor.shape().dimension(axis);
    layout.strides_elements[axis] = descriptor.strides_elements()[axis];
  }
  return layout;
}

std::size_t
checked_native_extent(const ::kamerton::configuration::TensorShape &shape,
                      std::string_view role) {
  const std::uint64_t element_count = shape.checked_element_count();
  if (element_count > std::numeric_limits<std::size_t>::max()) {
    throw DeviceError(DeviceErrorCode::element_count_overflow,
                      std::string(role) +
                          " element count exceeds the native extent");
  }
  return static_cast<std::size_t>(element_count);
}

void require_successful_launch(std::string_view operation) {
#ifdef KOKKOS_ENABLE_HIP
  require_hip(hipGetLastError(), operation);
#elifdef KOKKOS_ENABLE_OPENMP
  static_cast<void>(operation);
#endif
}

void require_clean_status(std::uint32_t status, std::string_view operation) {
  if (status != 0U) {
    throw DeviceError(DeviceErrorCode::non_finite,
                      std::string(operation) + " found a non-finite value");
  }
}

std::string runtime_architecture() {
#ifdef KOKKOS_ENABLE_HIP
  int device_index = 0;
  require_hip(hipGetDevice(&device_index), "hipGetDevice");
  return runtime_architecture(device_index);
#elifdef KOKKOS_ENABLE_OPENMP
  return runtime_architecture(0);
#endif
}

DeviceRouteEvidence kernel_route_evidence(const KernelRouteNames &names) {
  return DeviceRouteEvidence{
      .runtime_architecture = runtime_architecture(),
      .provider_id = "project_owned_kokkos",
      .numeric_route = names.numeric_route,
      .reduction_route = names.reduction_route,
      .contraction_policy = KAMERTON_FP_CONTRACT,
      .nonfinite_status_route =
          "device_uint32_atomic_or_persistent_nonfinite_status",
      .layout_materialization_count = 0U,
  };
}

std::string runtime_architecture(int device_index) {
  return runtime_device_properties(device_index).architecture;
}

RuntimeDeviceProperties runtime_device_properties(int device_index) {
#ifdef KOKKOS_ENABLE_HIP
  hipDeviceProp_t properties{};
  require_hip(hipGetDeviceProperties(&properties, device_index),
              "hipGetDeviceProperties");
  const std::span<const char> architecture_name(properties.gcnArchName);
  const std::span<const char> device_name(properties.name);
  return {
      .architecture = std::string(architecture_name.begin(),
                                  std::ranges::find(architecture_name, '\0')),
      .device_name = std::string(device_name.begin(),
                                 std::ranges::find(device_name, '\0')),
      .compute_unit_count =
          properties.multiProcessorCount > 0
              ? static_cast<std::uint64_t>(properties.multiProcessorCount)
              : 0U,
      .wave_width = properties.warpSize > 0
                        ? static_cast<std::uint64_t>(properties.warpSize)
                        : 0U,
      .shared_memory_per_block =
          static_cast<std::uint64_t>(properties.sharedMemPerBlock),
      .openmp_concurrency = 0U,
  };
#elifdef KOKKOS_ENABLE_OPENMP
  if (device_index != 0) {
    throw DeviceError(DeviceErrorCode::runtime_failure,
                      "Kokkos OpenMP execution device index must be zero");
  }
  const int concurrency = Kokkos::OpenMP().concurrency();
  return {
      .architecture = "openmp_cpu",
      .device_name = observed_host_cpu_name(),
      .compute_unit_count = 0U,
      .wave_width = 0U,
      .shared_memory_per_block = 0U,
      .openmp_concurrency =
          concurrency > 0 ? static_cast<std::uint64_t>(concurrency) : 0U,
  };
#endif
}

} // namespace detail
} // namespace kamerton::kokkos::backend

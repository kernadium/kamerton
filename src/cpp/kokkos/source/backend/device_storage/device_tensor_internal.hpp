#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "../compute_element.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"

namespace kamerton::kokkos::backend {
class DeviceProductWorkspace;
}

namespace kamerton::kokkos::backend::detail {

/** Allocate and upload a contiguous host payload through the default copy
 * boundary. Callers retain validation, labels, bookkeeping and fences. */
template <typename Storage>
[[nodiscard]] Storage upload_host_storage(
    std::span<const typename Storage::non_const_value_type> values,
    const std::string &label) {
  Storage storage(label, values.size());
  const auto host = Kokkos::create_mirror_view(storage);
  for (std::size_t index = 0U; index < values.size(); ++index) {
    host(index) = values[index];
  }
  Kokkos::deep_copy(storage, host);
  return storage;
}

enum class DeviceStatusBit : std::uint8_t {
  input_nonfinite = 1U,
  arithmetic_nonfinite = 2U,
};

using DeviceStatusStorage = Kokkos::View<std::uint32_t, DeviceMemorySpace>;

/** Host-side rank admission; callers retain their operand refusal order. */
template <DeviceComputeElement Element>
void require_rank(const BasicDeviceTensorView<Element> &tensor,
                  std::uint8_t expected_rank, std::string_view role) {
  if (tensor.descriptor().shape().rank() != expected_rank) {
    throw DeviceError(DeviceErrorCode::rank_mismatch,
                      std::string(role) + " rank differs from the contract");
  }
}

/** Host-side same-shape check for two operands; callers choose the error code
 * and message and keep their admission order. */
template <DeviceComputeElement Element>
void require_same_shape(const BasicDeviceTensorView<Element> &first,
                        const BasicDeviceTensorView<Element> &second,
                        DeviceErrorCode code, std::string_view message) {
  if (first.descriptor().shape() != second.descriptor().shape()) {
    throw DeviceError(code, message);
  }
}

/** Role labels and mismatch wording for two rank-2 equal-shape operands. */
struct BinaryRankTwoRoles final {
  std::string_view first_role;
  std::string_view second_role;
  std::string_view mismatch_message;
};

/** Require both operands to have rank 2 and identical shapes. */
template <DeviceComputeElement Element>
void require_matching_rank_two_shapes(
    const BasicDeviceTensorView<Element> &first,
    const BasicDeviceTensorView<Element> &second, BinaryRankTwoRoles roles) {
  require_rank(first, 2U, roles.first_role);
  require_rank(second, 2U, roles.second_role);
  require_same_shape(first, second, DeviceErrorCode::dimension_mismatch,
                     roles.mismatch_message);
}

/** Rank-2 operand shapes for [batch, in] x [out, in]^T backward admission. */
struct ProjectionBackwardShapes final {
  const ::kamerton::configuration::TensorShape *input;
  const ::kamerton::configuration::TensorShape *weight;
  const ::kamerton::configuration::TensorShape *result_gradient;
};

/** Host-side dimension check for dense and bias-free projection backward. */
inline void
require_projection_backward_dimensions(ProjectionBackwardShapes shapes,
                                       std::string_view message) {
  if (shapes.input->dimension(0U) != shapes.result_gradient->dimension(0U) ||
      shapes.input->dimension(1U) != shapes.weight->dimension(1U) ||
      shapes.weight->dimension(0U) != shapes.result_gradient->dimension(1U)) {
    throw DeviceError(DeviceErrorCode::dimension_mismatch, message);
  }
}

struct DeviceTensorAdmissionMessages final {
  const char *not_initialized;
  const char *dtype_mismatch;
  const char *extent_mismatch;
  const char *identity_mismatch;
};

/** Validate runtime initialization, dtype, storage extent and identity before
 * admitting a device tensor view. Callers provide contract error wording. */
template <typename Storage>
void require_valid_device_tensor_view(
    const Storage &storage, const contracts::TensorViewDescriptor &descriptor,
    contracts::ElementDataType expected_dtype,
    const DeviceTensorAdmissionMessages &messages) {
  if (!Kokkos::is_initialized()) {
    throw DeviceError(DeviceErrorCode::kokkos_not_initialized,
                      messages.not_initialized);
  }
  if (descriptor.element_data_type() != expected_dtype) {
    throw DeviceError(DeviceErrorCode::unsupported_source_dtype,
                      messages.dtype_mismatch);
  }
  if (descriptor.storage_extent_elements() != storage.extent(0)) {
    throw DeviceError(DeviceErrorCode::storage_extent_mismatch,
                      messages.extent_mismatch);
  }
  if (descriptor.storage_identity() !=
      contracts::StorageIdentity::for_owner(storage)) {
    throw DeviceError(DeviceErrorCode::storage_identity_mismatch,
                      messages.identity_mismatch);
  }
}

struct DeviceTensorLayout final {
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      dimensions{};
  std::array<std::uint64_t,
             ::kamerton::configuration::TensorShape::maximum_rank>
      strides_elements{};
  std::uint64_t storage_offset_elements = 0U;
  std::uint8_t rank = 0U;

  KOKKOS_INLINE_FUNCTION
  std::uint64_t storage_index(std::uint64_t logical_index) const noexcept {
    std::uint64_t storage_index_value = storage_offset_elements;
    std::uint64_t remaining_logical_index = logical_index;
    for (std::uint8_t remaining_rank = rank; remaining_rank > 0U;
         --remaining_rank) {
      const auto axis = static_cast<std::uint8_t>(remaining_rank - 1U);
      storage_index_value +=
          (remaining_logical_index % dimensions[axis]) * strides_elements[axis];
      remaining_logical_index /= dimensions[axis];
    }
    return storage_index_value;
  }

  KOKKOS_INLINE_FUNCTION
  std::uint64_t matrix_index(std::uint64_t row,
                             std::uint64_t column) const noexcept {
    return storage_offset_elements + (row * strides_elements[0U]) +
           (column * strides_elements[1U]);
  }

  KOKKOS_INLINE_FUNCTION
  std::uint64_t vector_index(std::uint64_t index) const noexcept {
    return storage_offset_elements + (index * strides_elements[0U]);
  }
};

[[nodiscard]] DeviceTensorLayout
make_device_layout(const contracts::TensorViewDescriptor &descriptor);
[[nodiscard]] std::size_t
checked_native_extent(const ::kamerton::configuration::TensorShape &shape,
                      std::string_view role);

void require_successful_launch(std::string_view operation);
void require_clean_status(std::uint32_t status, std::string_view operation);

struct KernelCompletionLabels final {
  const char *launch_error_context;
  const char *completion_fence_label;
};

using DirectExecutionSpaceFence = void (*)(const DeviceExecutionSpace &,
                                           const char *);
using ExecutionSpaceFenceWait = void (*)(const DeviceExecutionSpace &,
                                         const char *,
                                         DirectExecutionSpaceFence);

[[nodiscard]] std::atomic<ExecutionSpaceFenceWait> &
execution_space_fence_wait_slot() noexcept;

/** Shipping execution-space wrapper that calls DeviceExecutionSpace::fence
 * directly unless an execution-space fence observer is installed on the slot.
 */
struct ShippingExecutionSpace final {
  const DeviceExecutionSpace *space = nullptr;

  void fence(const char *label) const {
    const auto direct = [](const DeviceExecutionSpace &target,
                           const char *fence_label) {
      target.fence(fence_label);
    };
    if (const auto wait =
            execution_space_fence_wait_slot().load(std::memory_order_acquire);
        wait != nullptr) {
      wait(*space, label, direct);
    } else {
      direct(*space, label);
    }
  }
};

/** Single shipping completion sequence for status-checked Kokkos kernels:
 * verify launch acceptance, fence the execution space, then read the raw
 * status word. Callers retain typed status validation and error precedence. */
template <typename ExecutionSpace, typename LaunchCheck, typename StatusReader>
[[nodiscard]] inline std::uint32_t complete_checked_kernel_status(
    const ExecutionSpace &execution_space, const KernelCompletionLabels &labels,
    LaunchCheck &&require_launch, StatusReader &&read_status) {
  std::forward<LaunchCheck>(require_launch)(labels.launch_error_context);
  execution_space.fence(labels.completion_fence_label);
  return std::forward<StatusReader>(read_status)();
}

/** Complete this launcher on its execution instance, then read its raw status.
 * The caller retains its typed validation and error precedence. */
[[nodiscard]] inline std::uint32_t
read_completed_kernel_status(const DeviceExecutionSpace &execution_space,
                             const DeviceStatusStorage &device_status,
                             const KernelCompletionLabels &labels) {
  return complete_checked_kernel_status(
      ShippingExecutionSpace{.space = &execution_space}, labels,
      require_successful_launch, [&] {
        std::uint32_t host_status = 0U;
        Kokkos::deep_copy(host_status, device_status);
        return host_status;
      });
}

void unwind_deferred_status_phase(
    const DeviceExecutionSpace &execution_space) noexcept;

/** Phase-scoped non-finite status accumulator that shares one device status
 * word across queued kernels and defers fencing/readback until the phase
 * boundary. Any unwound scope with pending work fences before releasing the
 * status view so no in-flight kernel can touch freed device memory. */
class ScopedDeferredStatusPhase final {
public:
  explicit ScopedDeferredStatusPhase(const char *status_label)
      : previous_(active_slot()),
        status_(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                   std::string(status_label))) {
    Kokkos::deep_copy(execution_space_, status_, 0U);
    active_slot() = this;
  }

  ScopedDeferredStatusPhase(const ScopedDeferredStatusPhase &) = delete;
  ScopedDeferredStatusPhase &
  operator=(const ScopedDeferredStatusPhase &) = delete;
  ScopedDeferredStatusPhase(ScopedDeferredStatusPhase &&) = delete;
  ScopedDeferredStatusPhase &operator=(ScopedDeferredStatusPhase &&) = delete;

  ~ScopedDeferredStatusPhase() noexcept {
    active_slot() = previous_;
    if (pending_ && Kokkos::is_initialized()) {
      unwind_deferred_status_phase(execution_space_);
    }
  }

  [[nodiscard]] static ScopedDeferredStatusPhase *active() noexcept {
    return active_slot();
  }

  [[nodiscard]] const DeviceStatusStorage &status() const noexcept {
    return status_;
  }

  void mark_pending() noexcept { pending_ = true; }

  [[nodiscard]] std::uint32_t
  complete_status(const KernelCompletionLabels &labels) {
    const std::uint32_t bits =
        read_completed_kernel_status(execution_space_, status_, labels);
    pending_ = false;
    return bits;
  }

  void complete_and_validate(const KernelCompletionLabels &labels,
                             std::string_view validation_operation) {
    const std::uint32_t bits = complete_status(labels);
    require_clean_status(bits, validation_operation);
  }

private:
  [[nodiscard]] static ScopedDeferredStatusPhase *&active_slot() noexcept;

  DeviceExecutionSpace execution_space_;
  ScopedDeferredStatusPhase *previous_ = nullptr;
  DeviceStatusStorage status_;
  bool pending_ = false;
};

/** Session-scoped handle binding make_checked_device_storage() to a session's
 * DeviceProductWorkspace storage pool so temporary and recurrent activation or
 * gradient allocations are reused once their Kokkos refcount returns to 1. */
class ScopedSessionStoragePool final {
public:
  explicit ScopedSessionStoragePool(DeviceProductWorkspace &workspace) noexcept
      : previous_(active_slot()), workspace_(&workspace) {
    active_slot() = this;
  }

  ScopedSessionStoragePool(const ScopedSessionStoragePool &) = delete;
  ScopedSessionStoragePool &
  operator=(const ScopedSessionStoragePool &) = delete;
  ScopedSessionStoragePool(ScopedSessionStoragePool &&) = delete;
  ScopedSessionStoragePool &operator=(ScopedSessionStoragePool &&) = delete;

  ~ScopedSessionStoragePool() noexcept { active_slot() = previous_; }

  [[nodiscard]] static ScopedSessionStoragePool *active() noexcept {
    return active_slot();
  }

  [[nodiscard]] DeviceFloatStorage acquire_float(std::size_t extent,
                                                 const char *allocation_label);
  [[nodiscard]] DeviceBFloat16Storage
  acquire_bf16(std::size_t extent, const char *allocation_label);

private:
  [[nodiscard]] static ScopedSessionStoragePool *&active_slot() noexcept;

  ScopedSessionStoragePool *previous_ = nullptr;
  DeviceProductWorkspace *workspace_ = nullptr;
};

using DeviceElementRange =
    Kokkos::RangePolicy<DeviceExecutionSpace, Kokkos::IndexType<std::uint64_t>>;

/** Execute one status-isolated range kernel, leaving typed validation to its
 * caller. */
template <typename KernelFunctor>
[[nodiscard]] std::uint32_t launch_completed_status_phase(
    const DeviceExecutionSpace &execution_space,
    const DeviceStatusStorage &device_status, const DeviceElementRange &range,
    const char *kernel_label, const KernelCompletionLabels &completion_labels,
    const KernelFunctor &kernel) {
  Kokkos::deep_copy(execution_space, device_status, 0U);
  Kokkos::parallel_for(kernel_label, range, kernel);
  return read_completed_kernel_status(execution_space, device_status,
                                      completion_labels);
}

struct RuntimeDeviceProperties final {
  std::string architecture;
  std::string device_name;
  std::uint64_t compute_unit_count;
  std::uint64_t wave_width;
  std::uint64_t shared_memory_per_block;
  std::uint64_t openmp_concurrency = 0U;
};

struct RuntimeVersions final {
  int hip_runtime;
  int hip_driver;
};

[[nodiscard]] int
execution_device_ordinal(const DeviceExecutionSpace &execution_space) noexcept;
[[nodiscard]] RuntimeVersions runtime_versions();
[[nodiscard]] RuntimeDeviceProperties
runtime_device_properties(int device_index);
[[nodiscard]] std::string runtime_architecture();
[[nodiscard]] std::string runtime_architecture(int device_index);

/** One project-owned kernel's own numeric and reduction routes. */
struct KernelRouteNames final {
  std::string_view numeric_route;
  std::string_view reduction_route;
};

/** One kernel's own fp32 and bf16 numeric routes and its reduction route. */
struct ElementRouteNames final {
  std::string_view fp32_numeric_route;
  std::string_view bf16_numeric_route;
  std::string_view reduction_route;
};

/** The route evidence of one project-owned Kokkos kernel: its own routes
 * inside the fields every kernel shares (this device's architecture, the
 * project-owned provider, the build's contraction mode, the persistent
 * device nonfinite status and no layout materialization). */
[[nodiscard]] DeviceRouteEvidence
kernel_route_evidence(const KernelRouteNames &names);

/** The route evidence of a kernel whose numeric route follows its element
 * type: fp32 elements report the fp32 route, bf16 elements the bf16 one. */
template <DeviceComputeElement Element>
[[nodiscard]] DeviceRouteEvidence
kernel_route_evidence(const ElementRouteNames &names) {
  return kernel_route_evidence(KernelRouteNames{
      .numeric_route = std::is_same_v<Element, float>
                           ? names.fp32_numeric_route
                           : names.bf16_numeric_route,
      .reduction_route = names.reduction_route,
  });
}

KOKKOS_INLINE_FUNCTION
void record_nonfinite(float value, DeviceStatusBit bit,
                      const DeviceStatusStorage &status) {
  if (!Kokkos::isfinite(value)) {
    Kokkos::atomic_fetch_or(&status(), std::to_underlying(bit));
  }
}

template <DeviceComputeElement Element>
KOKKOS_INLINE_FUNCTION Element
checked_stored_value(float value, const DeviceStatusStorage &status) {
  record_nonfinite(value, DeviceStatusBit::arithmetic_nonfinite, status);
  const Element stored = stored_value<Element>(value);
  record_nonfinite(compute_value(stored), DeviceStatusBit::arithmetic_nonfinite,
                   status);
  return stored;
}

} // namespace kamerton::kokkos::backend::detail

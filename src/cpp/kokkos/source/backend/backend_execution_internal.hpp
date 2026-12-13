#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "device_storage/device_tensor_internal.hpp"

namespace kamerton::kokkos::backend::detail {

/** Row-major column width for decomposing one flat logical matrix index. */
struct DeviceMatrixWidth final {
  std::uint64_t columns;
};

/** Zero-based row/column coordinates for rank-2 device storage indexing. */
struct DeviceMatrixCoordinate final {
  std::uint64_t row;
  std::uint64_t column;
};

/** Decompose one row-major logical element index into row and column. */
[[nodiscard]] KOKKOS_INLINE_FUNCTION DeviceMatrixCoordinate matrix_coordinate(
    std::uint64_t logical_index, DeviceMatrixWidth width) noexcept {
  return {
      .row = logical_index / width.columns,
      .column = logical_index % width.columns,
  };
}

/** Layout descriptor paired with device storage for device-side reads and
 * input non-finite checks. */
template <typename Storage> struct DeviceBoundTensor final {
  DeviceTensorLayout layout;
  Storage storage;

  KOKKOS_INLINE_FUNCTION
  Storage::non_const_value_type
  raw_linear(std::uint64_t logical_index) const noexcept {
    return storage(layout.storage_index(logical_index));
  }

  KOKKOS_INLINE_FUNCTION
  Storage::non_const_value_type raw_vector(std::uint64_t index) const noexcept {
    return storage(layout.vector_index(index));
  }

  KOKKOS_INLINE_FUNCTION
  float at_linear(std::uint64_t logical_index) const {
    return compute_value(storage(layout.storage_index(logical_index)));
  }

  KOKKOS_INLINE_FUNCTION
  float load_linear(std::uint64_t logical_index,
                    const DeviceStatusStorage &status) const {
    const float value = at_linear(logical_index);
    record_nonfinite(value, DeviceStatusBit::input_nonfinite, status);
    return value;
  }

  KOKKOS_INLINE_FUNCTION
  float at_matrix(DeviceMatrixCoordinate position) const {
    return compute_value(
        storage(layout.matrix_index(position.row, position.column)));
  }

  KOKKOS_INLINE_FUNCTION
  float load_matrix(DeviceMatrixCoordinate position,
                    const DeviceStatusStorage &status) const {
    const float value = at_matrix(position);
    record_nonfinite(value, DeviceStatusBit::input_nonfinite, status);
    return value;
  }

  KOKKOS_INLINE_FUNCTION
  float at_vector(std::uint64_t index) const {
    return compute_value(storage(layout.vector_index(index)));
  }

  KOKKOS_INLINE_FUNCTION
  float load_vector(std::uint64_t index,
                    const DeviceStatusStorage &status) const {
    const float value = at_vector(index);
    record_nonfinite(value, DeviceStatusBit::input_nonfinite, status);
    return value;
  }
};

/** Bind a tensor view's layout and device storage for kernel capture. */
template <typename TensorView>
[[nodiscard]] inline auto bind_device_tensor(const TensorView &view) {
  using StorageType = std::remove_cvref_t<decltype(view.storage())>;
  return DeviceBoundTensor<StorageType>{
      .layout = make_device_layout(view.descriptor()),
      .storage = view.storage(),
  };
}

/** Extent role and Kokkos allocation label for checked storage creation. */
struct CheckedStorageLabel final {
  std::string_view extent_role;
  const char *allocation_label;
};

/** Allocate or reuse session-pooled uninitialized device storage after checking
 * native element-count bounds. Every caller writes all [0, extent) elements
 * before any subsequent read. */
template <typename Storage>
[[nodiscard]] Storage
make_checked_device_storage(const ::kamerton::configuration::TensorShape &shape,
                            const CheckedStorageLabel &label) {
  const std::size_t extent = checked_native_extent(shape, label.extent_role);
  if (auto *const pool = ScopedSessionStoragePool::active(); pool != nullptr) {
    if constexpr (std::is_same_v<Storage, DeviceFloatStorage>) {
      return pool->acquire_float(extent, label.allocation_label);
    } else if constexpr (std::is_same_v<Storage, DeviceBFloat16Storage>) {
      return pool->acquire_bf16(extent, label.allocation_label);
    }
  }
  return Storage(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                    std::string(label.allocation_label)),
                 extent);
}

KOKKOS_INLINE_FUNCTION
void check_input(float value, const DeviceStatusStorage &status) {
  record_nonfinite(value, DeviceStatusBit::input_nonfinite, status);
}

KOKKOS_INLINE_FUNCTION
float check_arithmetic(float value, const DeviceStatusStorage &status) {
  record_nonfinite(value, DeviceStatusBit::arithmetic_nonfinite, status);
  return value;
}

/** Reuse the active deferred phase's status word when one is open; otherwise
 * allocate a standalone uninitialized status word for the immediate reset. */
[[nodiscard]] inline DeviceStatusStorage
resolve_status_storage(const char *standalone_label) {
  if (const auto *const deferred = ScopedDeferredStatusPhase::active();
      deferred != nullptr) {
    return deferred->status();
  }
  return DeviceStatusStorage(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                                std::string(standalone_label)));
}

/** Clear a standalone status word to zero without clobbering accumulated bits
 * belonging to an active deferred phase. */
inline void
reset_status_if_standalone(const DeviceExecutionSpace &execution_space,
                           const DeviceStatusStorage &device_status) {
  if (ScopedDeferredStatusPhase::active() == nullptr) {
    Kokkos::deep_copy(execution_space, device_status, 0U);
  }
}

/** Checked output buffer, resolved non-finite status word, and element count.
 */
template <DeviceComputeElement Element> struct CheckedOutputAllocation final {
  DeviceStorage<Element> output;
  DeviceStatusStorage nonfinite_status;
  std::uint64_t element_count = 0U;
};

/** Validate the output element count, allocate or reuse output storage, and
 * resolve the active deferred or standalone status word. */
template <DeviceComputeElement Element>
[[nodiscard]] CheckedOutputAllocation<Element>
allocate_checked_output_and_status(
    const ::kamerton::configuration::TensorShape &shape,
    const CheckedStorageLabel &storage_label, const char *status_label) {
  const std::uint64_t element_count = shape.checked_element_count();
  return {
      .output = make_checked_device_storage<DeviceStorage<Element>>(
          shape, storage_label),
      .nonfinite_status = resolve_status_storage(status_label),
      .element_count = element_count,
  };
}

/** Launch an intermediate kernel phase sharing an already-initialized status
 * word and verify HIP/Kokkos launch acceptance without fencing. */
template <typename KernelFunctor>
void launch_status_subphase(const DeviceExecutionSpace &execution_space,
                            std::uint64_t element_count,
                            const char *kernel_label,
                            std::string_view launch_error_context,
                            const KernelFunctor &kernel) {
  Kokkos::parallel_for(kernel_label,
                       DeviceElementRange(execution_space, 0U, element_count),
                       kernel);
  require_successful_launch(launch_error_context);
  if (auto *const deferred = ScopedDeferredStatusPhase::active();
      deferred != nullptr) {
    deferred->mark_pending();
  }
}

/** Kernel label, completion strings and host clean-status context. */
struct StatusKernelSpec final {
  const char *kernel_label;
  KernelCompletionLabels completion_labels;
  std::string_view validation_operation;
};

/** Run one range kernel with a reset status word and validate its bits. */
template <typename KernelFunctor, typename StatusValidator>
void execute_validated_status_kernel(
    const DeviceExecutionSpace &execution_space,
    const DeviceStatusStorage &device_status, std::uint64_t element_count,
    const StatusKernelSpec &spec, const KernelFunctor &kernel,
    StatusValidator &&validate_status) {
  const std::uint32_t status = launch_completed_status_phase(
      execution_space, device_status,
      DeviceElementRange(execution_space, 0U, element_count), spec.kernel_label,
      spec.completion_labels, kernel);
  std::forward<StatusValidator>(validate_status)(status,
                                                 spec.validation_operation);
}

/** Execute a status-checked kernel phase: when an outer deferred phase is open,
 * enqueue on its shared status word without fencing; otherwise reset, fence,
 * and require zero status bits immediately. */
template <typename KernelFunctor>
void execute_checked_status_kernel(const DeviceExecutionSpace &execution_space,
                                   const DeviceStatusStorage &device_status,
                                   std::uint64_t element_count,
                                   const StatusKernelSpec &spec,
                                   const KernelFunctor &kernel) {
  if (ScopedDeferredStatusPhase::active() != nullptr) {
    launch_status_subphase(execution_space, element_count, spec.kernel_label,
                           spec.completion_labels.launch_error_context, kernel);
    return;
  }
  execute_validated_status_kernel(execution_space, device_status, element_count,
                                  spec, kernel, require_clean_status);
}

/** Predeclared preflight and differentiate kernel specifications backed by
 * static string literals (zero heap allocations per invocation). */
struct BackwardPhaseSpecs final {
  StatusKernelSpec preflight;
  StatusKernelSpec differentiate;
};

/** Build one StatusKernelSpec from static literals ordered as
 * {kernel_label, launch_error_context, completion_fence_label,
 * validation_operation}. */
[[nodiscard]] constexpr StatusKernelSpec
make_status_phase(const std::array<const char *, 4U> &literals) noexcept {
  return {
      .kernel_label = literals[0U],
      .completion_labels =
          {
              .launch_error_context = literals[1U],
              .completion_fence_label = literals[2U],
          },
      .validation_operation = literals[3U],
  };
}

/** Run device preflight while preserving the forward cache on refusal, commit
 * one-use cache consumption at arithmetic entry, then run differentiation. */
template <typename BackwardProgram, typename ConsumeCache,
          typename StatusValidator>
void execute_preflight_consume_differentiate(
    const BackwardProgram &program, std::uint64_t element_count,
    const BackwardPhaseSpecs &specs, ConsumeCache &&consume_cache,
    StatusValidator &&validate_status) {
  const DeviceExecutionSpace execution_space;
  execute_validated_status_kernel(
      execution_space, program.nonfinite_status, element_count, specs.preflight,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        program.preflight(logical_index);
      },
      validate_status);
  std::forward<ConsumeCache>(consume_cache)();
  execute_validated_status_kernel(
      execution_space, program.nonfinite_status, element_count,
      specs.differentiate,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        program.differentiate(logical_index);
      },
      std::forward<StatusValidator>(validate_status));
}

template <typename BackwardProgram, typename ConsumeCache>
void execute_preflight_consume_differentiate(const BackwardProgram &program,
                                             std::uint64_t element_count,
                                             const BackwardPhaseSpecs &specs,
                                             ConsumeCache &&consume_cache) {
  if (ScopedDeferredStatusPhase::active() != nullptr) {
    // Inside a committed deferred graph backward phase, differentiation checks
    // every input operand directly into the shared phase status word.
    std::forward<ConsumeCache>(consume_cache)();
    const DeviceExecutionSpace execution_space;
    launch_status_subphase(
        execution_space, element_count, specs.differentiate.kernel_label,
        specs.differentiate.completion_labels.launch_error_context,
        KOKKOS_LAMBDA(const std::uint64_t logical_index) {
          program.differentiate(logical_index);
        });
    return;
  }
  execute_preflight_consume_differentiate(
      program, element_count, specs, std::forward<ConsumeCache>(consume_cache),
      require_clean_status);
}

/** Allocation, status, and kernel labels for a binary rank-2 forward op. */
struct BinaryElementwiseForwardSpec final {
  BinaryRankTwoRoles shape_roles;
  CheckedStorageLabel output_storage;
  const char *status_label = nullptr;
  StatusKernelSpec kernel;
};

/** Pair of loaded fp32 operands passed into a binary elementwise kernel. */
struct BinaryElementValues final {
  float first = 0.0F;
  float second = 0.0F;
};

/** Validate two rank-2 equal-shape operands, allocate output storage, and run
 * an elementwise kernel storing checked Element outputs. */
template <DeviceComputeElement Element, typename ComputeValue>
[[nodiscard]] DeviceStorage<Element>
execute_binary_elementwise_forward(const BasicDeviceTensorView<Element> &first,
                                   const BasicDeviceTensorView<Element> &second,
                                   const BinaryElementwiseForwardSpec &spec,
                                   ComputeValue compute) {
  require_matching_rank_two_shapes(first, second, spec.shape_roles);
  const auto &result_shape = first.descriptor().shape();
  const std::uint64_t element_count = result_shape.checked_element_count();
  DeviceStorage<Element> output =
      make_checked_device_storage<DeviceStorage<Element>>(result_shape,
                                                          spec.output_storage);
  const DeviceStatusStorage nonfinite_status =
      resolve_status_storage(spec.status_label);
  const auto first_view = bind_device_tensor(first);
  const auto second_view = bind_device_tensor(second);
  const DeviceExecutionSpace execution_space;
  execute_checked_status_kernel(
      execution_space, nonfinite_status, element_count, spec.kernel,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        const BinaryElementValues values{
            .first = first_view.load_linear(logical_index, nonfinite_status),
            .second = second_view.load_linear(logical_index, nonfinite_status),
        };
        output(logical_index) = checked_stored_value<Element>(
            compute(values, nonfinite_status), nonfinite_status);
      });
  return output;
}

/** Launch the final kernel phase sharing an initialized status word, fence,
 * and return the accumulated status bits. */
template <typename KernelFunctor>
[[nodiscard]] std::uint32_t
finish_status_phase(const DeviceExecutionSpace &execution_space,
                    const DeviceStatusStorage &device_status,
                    std::uint64_t element_count, const char *kernel_label,
                    const KernelCompletionLabels &completion_labels,
                    const KernelFunctor &kernel) {
  Kokkos::parallel_for(kernel_label,
                       DeviceElementRange(execution_space, 0U, element_count),
                       kernel);
  return read_completed_kernel_status(execution_space, device_status,
                                      completion_labels);
}

/** Launch the final kernel phase sharing an initialized status word; defer
 * fencing and status readback while an outer deferred phase is active. */
template <typename KernelFunctor>
void finish_checked_status_phase(const DeviceExecutionSpace &execution_space,
                                 const DeviceStatusStorage &device_status,
                                 std::uint64_t element_count,
                                 const StatusKernelSpec &spec,
                                 const KernelFunctor &kernel) {
  if (ScopedDeferredStatusPhase::active() != nullptr) {
    launch_status_subphase(execution_space, element_count, spec.kernel_label,
                           spec.completion_labels.launch_error_context, kernel);
    return;
  }
  const std::uint32_t status =
      finish_status_phase(execution_space, device_status, element_count,
                          spec.kernel_label, spec.completion_labels, kernel);
  require_clean_status(status, spec.validation_operation);
}

/** Numeric-route names selected by an ordered pair of compute element types. */
struct ElementPairRouteNames final {
  std::string_view fp32_fp32;
  std::string_view fp32_bf16;
  std::string_view bf16_fp32;
  std::string_view bf16_bf16;
};

/** Select the route name matching First and Second compute element types. */
template <DeviceComputeElement First, DeviceComputeElement Second>
constexpr std::string_view
element_pair_route(const ElementPairRouteNames &names) {
  if constexpr (std::is_same_v<First, float> && std::is_same_v<Second, float>) {
    return names.fp32_fp32;
  } else if constexpr (std::is_same_v<First, float>) {
    return names.fp32_bf16;
  } else if constexpr (std::is_same_v<Second, float>) {
    return names.bf16_fp32;
  } else {
    return names.bf16_bf16;
  }
}

/** Private passkey restricting one-use backward cache construction and
 * consumption to internal Kokkos backend operations. */
struct BackwardCacheAuthorityKey final {};

inline constexpr std::string_view swiglu_backward_cache_refusal =
    "SwiGLU-forward cache is missing or consumed";

} // namespace kamerton::kokkos::backend::detail

#pragma once

#include <cstdint>

#include "backend_execution_internal.hpp"

namespace kamerton::kokkos::backend::detail {

/** Status and kernel labels of one logical-order conversion. */
struct LogicalConversionLabels final {
  const char *status_label;
  StatusKernelSpec kernel;
};

/** Offset and element count of one physically contiguous source slice. */
struct ContiguousSliceRange final {
  std::uint64_t offset = 0U;
  std::uint64_t count = 0U;
};

/** Convert `slice.count` physically contiguous elements starting at
 * `slice.offset` in `source_storage` into the first elements of `destination`
 * as one standalone status-checked kernel without per-element rank/stride
 * division. */
template <DeviceComputeElement Target, DeviceComputeElement Source>
void convert_contiguous_values(
    const ConstDeviceStorage<Source> &source_storage,
    ContiguousSliceRange slice, const DeviceStorage<Target> &destination,
    const LogicalConversionLabels &labels,
    DeviceStatusBit source_bit = DeviceStatusBit::input_nonfinite) {
  const DeviceStatusStorage nonfinite_status =
      resolve_status_storage(labels.status_label);
  const DeviceExecutionSpace execution_space;
  const std::uint64_t storage_offset = slice.offset;

  execute_checked_status_kernel(
      execution_space, nonfinite_status, slice.count, labels.kernel,
      KOKKOS_LAMBDA(const std::uint64_t linear_index) {
        const float value =
            compute_value(source_storage(storage_offset + linear_index));
        record_nonfinite(value, source_bit, nonfinite_status);
        destination(linear_index) =
            checked_stored_value<Target>(value, nonfinite_status);
      });
}

/** Convert every logical element of `source`, in logical order, into the first
 * elements of `destination` as one standalone status-checked kernel: each
 * input is checked, then stored once as Target (BF16 round-to-nearest-even). */
template <DeviceComputeElement Target, DeviceComputeElement Source>
void convert_logical_values(const BasicDeviceTensorView<Source> &source,
                            const DeviceStorage<Target> &destination,
                            const LogicalConversionLabels &labels) {
  const std::uint64_t element_count =
      source.descriptor().shape().checked_element_count();
  const DeviceStatusStorage nonfinite_status =
      resolve_status_storage(labels.status_label);
  const auto source_view = bind_device_tensor(source);
  const DeviceExecutionSpace execution_space;

  execute_checked_status_kernel(
      execution_space, nonfinite_status, element_count, labels.kernel,
      KOKKOS_LAMBDA(const std::uint64_t logical_index) {
        const float value =
            source_view.load_linear(logical_index, nonfinite_status);
        destination(logical_index) =
            checked_stored_value<Target>(value, nonfinite_status);
      });
}

} // namespace kamerton::kokkos::backend::detail

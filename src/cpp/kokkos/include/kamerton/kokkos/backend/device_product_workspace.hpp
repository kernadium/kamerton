#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/backend/matrix_multiplication.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"

namespace kamerton::kokkos::backend {

namespace detail {
class ScopedSessionStoragePool;
}

/** FP32 operand and product scratchpad reused by every Kokkos Kernels matrix
 * product in a session.
 *
 * Allocated once for the session's largest product without initialization;
 * each product overwrites only the elements it uses and refuses any product
 * whose operand or output extent exceeds the allocated capacity.
 */
class DeviceProductWorkspace final {
public:
  struct Capacity final {
    std::uint64_t left_elements;
    std::uint64_t right_elements;
    std::uint64_t product_elements;
  };

  struct Buffers final {
    DeviceFloatStorage left;
    DeviceFloatStorage right;
    DeviceFloatStorage product;
  };

  explicit DeviceProductWorkspace(const Capacity &capacity);

  DeviceProductWorkspace(const DeviceProductWorkspace &) = delete;
  DeviceProductWorkspace &operator=(const DeviceProductWorkspace &) = delete;
  DeviceProductWorkspace(DeviceProductWorkspace &&) noexcept = default;
  DeviceProductWorkspace &
  operator=(DeviceProductWorkspace &&) noexcept = default;
  ~DeviceProductWorkspace() = default;

  /** Largest forward-only projection capacities for one model and batch size.
   */
  [[nodiscard]] static Capacity
  for_forward(const configuration::ModelConfiguration &model,
              std::uint64_t batch_size);

  /** Largest forward and backward projection capacities for one model and
   * batch size. */
  [[nodiscard]] static Capacity
  for_model(const configuration::ModelConfiguration &model,
            std::uint64_t batch_size);

  [[nodiscard]] const Capacity &capacity() const noexcept { return capacity_; }
  [[nodiscard]] const Buffers &buffers() const noexcept { return buffers_; }

private:
  friend class detail::ScopedSessionStoragePool;

  [[nodiscard]] DeviceFloatStorage
  acquire_pooled_float(std::size_t extent, const char *allocation_label);
  [[nodiscard]] DeviceBFloat16Storage
  acquire_pooled_bf16(std::size_t extent, const char *allocation_label);

  Capacity capacity_;
  Buffers buffers_;
  std::vector<DeviceFloatStorage> float_pool_;
  std::vector<DeviceBFloat16Storage> bf16_pool_;
};

/** Matrix product through KokkosBlas::gemm: both operands are widened exactly
 * to FP32 rows in the session's reusable workspace, summed in FP32 in library
 * order, and stored once in Output. */
template <DeviceComputeElement Element, DeviceComputeElement Output = Element>
[[nodiscard]] BasicDeviceMatrixMultiplicationResult<Output>
device_library_matrix_multiplication(
    const BasicDeviceTensorView<Element> &left,
    const BasicDeviceTensorView<Element> &right,
    DeviceProductWorkspace &workspace);

} // namespace kamerton::kokkos::backend

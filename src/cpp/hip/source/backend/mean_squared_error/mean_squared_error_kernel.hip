#include "mean_squared_error_kernel.hpp"

#include <cstdint>

#include "../device_storage/device_tensor_index_device.hpp"
#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

// One workgroup. Each lane computes one square of the current chunk of
// consecutive elements; lane 0 then adds the chunk's squares in ascending
// element order, so the sum is the same sequential ascending sum for any
// workgroup size.
__global__ void device_mean_squared_error_forward_kernel(
    DeviceTensorView prediction, DeviceTensorView target,
    std::uint64_t element_count, float *loss, std::uint32_t *nonfinite_status) {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  // Rule: cppcoreguidelines-avoid-non-const-global-variables
  // Reason: HIP declares a launch's dynamic LDS as extern __shared__; it is
  // per-workgroup scratch sized at launch, not a global.
  // Owner: CPP HIP
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  extern __shared__ float chunk_squares[];
  const std::uint32_t loss_status =
      status_mask(NonFiniteDeviceStatusBit::loss_forward_nonfinite);
  float square_sum = 0.0F;
  for (std::uint64_t chunk = 0U; chunk < element_count; chunk += blockDim.x) {
    const std::uint64_t logical_index = chunk + threadIdx.x;
    if (logical_index < element_count) {
      const float prediction_value =
          prediction.values[logical_storage_index(logical_index, prediction)];
      const float target_value =
          target.values[logical_storage_index(logical_index, target)];
      record_nonfinite(prediction_value,
                       status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                       nonfinite_status);
      record_nonfinite(target_value,
                       status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                       nonfinite_status);
      const float error = prediction_value - target_value;
      record_nonfinite(error, loss_status, nonfinite_status);
      const float square = error * error;
      record_nonfinite(square, loss_status, nonfinite_status);
      chunk_squares[threadIdx.x] = square;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
      const std::uint64_t chunk_end = chunk + blockDim.x < element_count
                                          ? chunk + blockDim.x
                                          : element_count;
      for (std::uint64_t index = chunk; index < chunk_end; ++index) {
        square_sum = square_sum + chunk_squares[index - chunk];
        record_nonfinite(square_sum, loss_status, nonfinite_status);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    const float result = square_sum / static_cast<float>(element_count);
    record_nonfinite(result, loss_status, nonfinite_status);
    loss[0U] = result;
  }
  // NOLINTEND(readability-static-accessed-through-instance)
}

__global__ void device_mean_squared_error_backward_kernel(
    DeviceTensorView prediction, DeviceTensorView target,
    DeviceTensorView loss_gradient, std::uint64_t element_count,
    DeviceComputeWritePointer prediction_gradient,
    std::uint32_t *nonfinite_status) {
  // One thread per element: d(prediction) = (2 * error / count) * upstream.
  const std::uint64_t logical_index = launched_element();
  if (logical_index >= element_count) {
    return;
  }
  const float upstream = loss_gradient.values[loss_gradient.offset];
  record_nonfinite(
      upstream, status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  const float denominator = static_cast<float>(element_count);
  const float prediction_value =
      prediction.values[logical_storage_index(logical_index, prediction)];
  const float target_value =
      target.values[logical_storage_index(logical_index, target)];
  record_nonfinite(
      prediction_value,
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  record_nonfinite(
      target_value,
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite),
      nonfinite_status);
  const float error = prediction_value - target_value;
  record_nonfinite(
      error, status_mask(NonFiniteDeviceStatusBit::loss_backward_nonfinite),
      nonfinite_status);
  float gradient = (2.0F * error) / denominator;
  record_nonfinite(
      gradient, status_mask(NonFiniteDeviceStatusBit::loss_backward_nonfinite),
      nonfinite_status);
  gradient = gradient * upstream;
  record_nonfinite(
      gradient, status_mask(NonFiniteDeviceStatusBit::loss_backward_nonfinite),
      nonfinite_status);
  prediction_gradient[logical_index] = gradient;
  if (prediction_gradient.storage() == ComputeStorage::bfloat16) {
    record_nonfinite(prediction_gradient.load(logical_index),
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     nonfinite_status);
  }
}

} // namespace

void launch_device_mean_squared_error_forward(DeviceTensorView prediction,
                                              DeviceTensorView target,
                                              std::uint64_t element_count,
                                              float *loss,
                                              std::uint32_t *nonfinite_status,
                                              hipStream_t stream) {
  static thread_local OccupancyWorkgroupCache workgroup_cache;
  const std::uint32_t workgroup_size =
      occupancy_workgroup_size(device_mean_squared_error_forward_kernel,
                               "mean squared error forward", workgroup_cache);
  device_mean_squared_error_forward_kernel<<<
      1U, workgroup_size, workgroup_size * sizeof(float), stream>>>(
      prediction, target, element_count, loss, nonfinite_status);
}

void launch_device_mean_squared_error_backward(
    DeviceTensorView prediction, DeviceTensorView target,
    DeviceTensorView loss_gradient, std::uint64_t element_count,
    DeviceComputeWritePointer prediction_gradient,
    std::uint32_t *nonfinite_status, hipStream_t stream) {
  if (element_count == 0U) {
    return;
  }
  launch_occupancy_element_kernel<device_mean_squared_error_backward_kernel>(
      {
          .element_count = element_count,
          .occupancy_role = "mean squared error backward",
          .grid_role = "mean squared error gradient elements",
      },
      stream, prediction, target, loss_gradient, element_count,
      prediction_gradient, nonfinite_status);
}

} // namespace kamerton::hip::backend::detail

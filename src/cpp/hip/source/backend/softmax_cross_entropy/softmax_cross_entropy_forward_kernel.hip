#include "softmax_cross_entropy_forward_kernel.hpp"

#include <cmath>
#include <cstdint>

#include "../device_storage/device_tensor_index_device.hpp"
#include "../hip_device/kernel_launch.hpp"
#include "../nonfinite_device_status/nonfinite_device_status.hpp"
#include "../nonfinite_device_status/nonfinite_device_status_device.hpp"

namespace kamerton::hip::backend::detail {
namespace {

struct SoftmaxRow final {
  DeviceMatrixView logits{};
  DeviceUInt32VectorView class_index{};
  float *softmax_probability{};
  std::uint64_t output_width{};
  std::uint32_t *nonfinite_status{};
};

/** One row's loss: find the maximum and its first argmax column, sum
 * exp(logit - max) over all other columns in ascending order into
 * non_maximum_sum (tied later maxima still contribute 1.0f), normalize each
 * probability by denominator = 1.0f + non_maximum_sum (reordering only the
 * single separated 1.0f term to the front of the denominator sum), and compute
 * pure binary32 log1pf(non_maximum_sum) + (max - selected logit) to avoid
 * log(1 + small) cancellation. The exponentials are recomputed for the
 * probabilities; expf of the same argument is the same value, so no per-row
 * scratch is needed. */
__device__ float softmax_row_loss(const SoftmaxRow &operands,
                                  std::uint64_t row) {
  const std::uint32_t input_status =
      status_mask(NonFiniteDeviceStatusBit::input_nonfinite);
  const std::uint32_t operation_status =
      status_mask(NonFiniteDeviceStatusBit::loss_forward_nonfinite);
  float row_maximum = matrix_value(operands.logits, row, 0U);
  std::uint64_t first_maximum_column = 0U;
  record_nonfinite(row_maximum, input_status, operands.nonfinite_status);
  for (std::uint64_t column = 1U; column < operands.output_width; ++column) {
    const float value = matrix_value(operands.logits, row, column);
    record_nonfinite(value, input_status, operands.nonfinite_status);
    if (value > row_maximum) {
      row_maximum = value;
      first_maximum_column = column;
    }
    record_nonfinite(row_maximum, operation_status, operands.nonfinite_status);
  }

  float non_maximum_sum = 0.0F;
  for (std::uint64_t column = 0U; column < operands.output_width; ++column) {
    const float value = matrix_value(operands.logits, row, column);
    record_nonfinite(value, input_status, operands.nonfinite_status);
    const float shifted = value - row_maximum;
    record_nonfinite(shifted, operation_status, operands.nonfinite_status);
    const float exponential = ::expf(shifted);
    record_nonfinite(exponential, operation_status, operands.nonfinite_status);
    if (column != first_maximum_column) {
      non_maximum_sum = non_maximum_sum + exponential;
      record_nonfinite(non_maximum_sum, operation_status,
                       operands.nonfinite_status);
    }
  }
  const float denominator = 1.0F + non_maximum_sum;
  record_nonfinite(denominator, operation_status, operands.nonfinite_status);

  for (std::uint64_t column = 0U; column < operands.output_width; ++column) {
    const float exponential =
        ::expf(matrix_value(operands.logits, row, column) - row_maximum);
    const float probability = exponential / denominator;
    record_nonfinite(probability, operation_status, operands.nonfinite_status);
    if (operands.softmax_probability != nullptr) {
      operands.softmax_probability[(row * operands.output_width) + column] =
          probability;
    }
  }

  const std::uint32_t selected_class =
      operands.class_index.values[operands.class_index.offset +
                                  (row * operands.class_index.stride)];
  const float selected_logit = matrix_value(
      operands.logits, row, static_cast<std::uint64_t>(selected_class));
  record_nonfinite(selected_logit, input_status, operands.nonfinite_status);
  const float log_denominator = ::log1pf(non_maximum_sum);
  record_nonfinite(log_denominator, operation_status,
                   operands.nonfinite_status);
  const float selected_separation = row_maximum - selected_logit;
  record_nonfinite(selected_separation, operation_status,
                   operands.nonfinite_status);
  const float row_loss = log_denominator + selected_separation;
  record_nonfinite(row_loss, operation_status, operands.nonfinite_status);
  return row_loss;
}

// One workgroup. Each lane computes one row of the current chunk of
// consecutive rows; lane 0 then adds the chunk's row losses in ascending row
// order, so the batch sum is the same sequential ascending sum for any
// workgroup size.
__global__ void
device_softmax_cross_entropy_forward_kernel(SoftmaxRow operands, float *loss,
                                            std::uint64_t batch_size) {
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
  extern __shared__ float chunk_row_losses[];
  const std::uint32_t operation_status =
      status_mask(NonFiniteDeviceStatusBit::loss_forward_nonfinite);
  float loss_sum = 0.0F;
  for (std::uint64_t chunk = 0U; chunk < batch_size; chunk += blockDim.x) {
    const std::uint64_t row = chunk + threadIdx.x;
    if (row < batch_size) {
      chunk_row_losses[threadIdx.x] = softmax_row_loss(operands, row);
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
      const std::uint64_t chunk_end =
          chunk + blockDim.x < batch_size ? chunk + blockDim.x : batch_size;
      for (std::uint64_t summed = chunk; summed < chunk_end; ++summed) {
        loss_sum = loss_sum + chunk_row_losses[summed - chunk];
        record_nonfinite(loss_sum, operation_status, operands.nonfinite_status);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    const float mean_loss = loss_sum / static_cast<float>(batch_size);
    record_nonfinite(mean_loss, operation_status, operands.nonfinite_status);
    loss[0U] = mean_loss;
  }
  // NOLINTEND(readability-static-accessed-through-instance)
}

} // namespace

void launch_device_softmax_cross_entropy_forward(
    DeviceMatrixView logits, DeviceUInt32VectorView class_index,
    float *softmax_probability, float *loss, std::uint64_t batch_size,
    std::uint64_t output_width, std::uint32_t *nonfinite_status,
    hipStream_t stream) {
  static thread_local OccupancyWorkgroupCache workgroup_cache;
  const std::uint32_t workgroup_size = occupancy_workgroup_size(
      device_softmax_cross_entropy_forward_kernel,
      "softmax cross-entropy forward", workgroup_cache);
  device_softmax_cross_entropy_forward_kernel<<<
      1U, workgroup_size, workgroup_size * sizeof(float), stream>>>(
      {
          .logits = logits,
          .class_index = class_index,
          .softmax_probability = softmax_probability,
          .output_width = output_width,
          .nonfinite_status = nonfinite_status,
      },
      loss, batch_size);
}

} // namespace kamerton::hip::backend::detail

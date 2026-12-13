#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "../device_storage/device_compute_pointer.hpp"
#include "../device_storage/device_tensor_index_device.hpp"
#include "nonfinite_device_status.hpp"

namespace kamerton::hip::backend::detail {

// Rule: bugprone-easily-swappable-parameters
// Reason: Status helper orders the floating value before its integer mask.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
__device__ inline void record_nonfinite(float value, std::uint32_t mask,
                                        std::uint32_t *status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  static_assert(std::is_same_v<std::uint32_t, unsigned int>);
  if (!isfinite(value)) {
    atomicOr(status, mask);
  }
}

/** Check both already-loaded operands before one binary32 addition, then
 * check its result. Each operand and result retains its caller-owned status. */
// Rule: bugprone-easily-swappable-parameters
// Reason: Device primitive orders left/right values, their respective masks,
// then result mask; call sites keep each status role explicit.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] __device__ __forceinline__ float
checked_sum(float left, float right, std::uint32_t left_status_mask,
            std::uint32_t right_status_mask, std::uint32_t result_status_mask,
            std::uint32_t *nonfinite_status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  record_nonfinite(left, left_status_mask, nonfinite_status);
  record_nonfinite(right, right_status_mask, nonfinite_status);
  const float sum = left + right;
  record_nonfinite(sum, result_status_mask, nonfinite_status);
  return sum;
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Preserve separate binary32 multiply/add and status order.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] __device__ __forceinline__ float
checked_product_sum(float left, float right, float sum,
                    std::uint32_t operation_mask, std::uint32_t *status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const float product = left * right;
  record_nonfinite(product, operation_mask, status);
  sum = sum + product;
  record_nonfinite(sum, operation_mask, status);
  return sum;
}

[[nodiscard]] __device__ __forceinline__ float
stable_gate_exponential(float gate) {
  return gate >= 0.0F ? expf(-gate) : expf(gate);
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Callers keep intervening finite checks in place.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] __device__ __forceinline__ float
stable_gate_sigmoid(float gate, float exponential) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  return gate >= 0.0F ? 1.0F / (1.0F + exponential)
                      : exponential / (1.0F + exponential);
}

struct SiluGateTerms final {
  float exponential;
  float sigmoid;
  float silu;
};

[[nodiscard]] __device__ __forceinline__ SiluGateTerms
stable_silu_terms(float gate) {
  const float exponential = stable_gate_exponential(gate);
  const float sigmoid = stable_gate_sigmoid(gate, exponential);
  const float silu = gate * sigmoid;
  return {.exponential = exponential, .sigmoid = sigmoid, .silu = silu};
}

struct SiluDerivativeTerms final {
  float correction;
  float derivative;
};

[[nodiscard]] __device__ __forceinline__ SiluDerivativeTerms
silu_derivative_terms(const SiluGateTerms &gate) {
  const float correction = gate.silu * (1.0F - gate.sigmoid);
  const float derivative = gate.sigmoid + correction;
  return {.correction = correction, .derivative = derivative};
}

__device__ __forceinline__ void
record_silu_gate_status(const SiluGateTerms &gate, std::uint32_t mask,
                        std::uint32_t *status) {
  record_nonfinite(gate.exponential, mask, status);
  record_nonfinite(gate.sigmoid, mask, status);
  record_nonfinite(gate.silu, mask, status);
}

__device__ __forceinline__ void
checked_compute_store(DeviceComputeWritePointer output, std::uint64_t index,
                      float value, std::uint32_t *status) {
  output[index] = value;
  if (output.storage() == ComputeStorage::bfloat16) {
    record_nonfinite(output.load(index),
                     status_mask(NonFiniteDeviceStatusBit::input_nonfinite),
                     status);
  }
}

/** Row and column bounds for one ascending column reduction. */
struct ColumnSumShape final {
  std::uint64_t rows;
  std::uint64_t width;
};

/** Per-row coordinates, checked gradient, and status masks for one step. */
struct AscendingColumnStep final {
  std::uint64_t row;
  std::uint64_t column;
  float gradient;
  std::uint32_t input_mask;
  std::uint32_t operation_mask;
};

/** Read and check each row's result gradient, pass it to the summand, and store
 *  the checked column sum accumulated in ascending row order. */
template <typename Summand>
__device__ inline void store_ascending_column_sum(
    std::uint64_t column, ColumnSumShape shape,
    DeviceMatrixView result_gradient, NonFiniteDeviceStatusBit operation_bit,
    float *output, std::uint32_t *nonfinite_status, const Summand &summand) {
  if (column >= shape.width) {
    return;
  }
  const std::uint32_t input_mask =
      status_mask(NonFiniteDeviceStatusBit::backward_input_nonfinite);
  const std::uint32_t operation_mask = status_mask(operation_bit);
  float sum = 0.0F;
  for (std::uint64_t row = 0U; row < shape.rows; ++row) {
    const float gradient = matrix_value(result_gradient, row, column);
    record_nonfinite(gradient, input_mask, nonfinite_status);
    const float contribution = summand(AscendingColumnStep{
        .row = row,
        .column = column,
        .gradient = gradient,
        .input_mask = input_mask,
        .operation_mask = operation_mask,
    });
    sum = sum + contribution;
    record_nonfinite(sum, operation_mask, nonfinite_status);
  }
  record_nonfinite(sum, operation_mask, nonfinite_status);
  output[column] = sum;
}

/** Reduce one per-lane binary32 sum across a fixed power-of-two workgroup in
 * deterministic halving-stride tree order, checking every intermediate sum. */
template <std::uint32_t WorkgroupSize>
__device__ inline float fixed_workgroup_sum(float value, float *shared_values,
                                            std::uint32_t operation_mask,
                                            std::uint32_t *nonfinite_status) {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  shared_values[threadIdx.x] = value;
  __syncthreads();
  for (std::uint32_t stride = WorkgroupSize / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      shared_values[threadIdx.x] =
          shared_values[threadIdx.x] + shared_values[threadIdx.x + stride];
      record_nonfinite(shared_values[threadIdx.x], operation_mask,
                       nonfinite_status);
    }
    __syncthreads();
  }
  return shared_values[0U];
  // NOLINTEND(readability-static-accessed-through-instance)
}

} // namespace kamerton::hip::backend::detail

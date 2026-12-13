#pragma once

#include <Kokkos_MathematicalFunctions.hpp>

#include "../device_storage/device_tensor_internal.hpp"

namespace kamerton::kokkos::backend::detail {

/** Evaluate the shared sign-selected fp32 sigmoid and record every store:
 * sigmoid_gate = 1 / (1 + exp(-gate)) when gate >= 0, otherwise
 * exp(gate) / (1 + exp(gate)) (GRAPH-001 sigmoid_gate, NUMERICS-001
 * operation_table.swiglu). Both branches take exp of a non-positive argument,
 * so the exponential cannot overflow. */
KOKKOS_INLINE_FUNCTION
float device_stable_sigmoid(float gate_value,
                            const DeviceStatusStorage &nonfinite_status) {
  const bool nonnegative = gate_value >= 0.0F;
  const float exponent_argument = nonnegative ? -gate_value : gate_value;
  record_nonfinite(exponent_argument, DeviceStatusBit::arithmetic_nonfinite,
                   nonfinite_status);
  const float exponential = Kokkos::exp(exponent_argument);
  record_nonfinite(exponential, DeviceStatusBit::arithmetic_nonfinite,
                   nonfinite_status);
  const float denominator = 1.0F + exponential;
  record_nonfinite(denominator, DeviceStatusBit::arithmetic_nonfinite,
                   nonfinite_status);
  const float sigmoid =
      nonnegative ? 1.0F / denominator : exponential / denominator;
  record_nonfinite(sigmoid, DeviceStatusBit::arithmetic_nonfinite,
                   nonfinite_status);
  return sigmoid;
}

} // namespace kamerton::kokkos::backend::detail

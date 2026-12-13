#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "q8_moment_views.hpp"

/**
 * cpp_hip optimizer device program (ARCH-001 optimizer_device_ports,
 * optimizer_device_program role): the OPT-STATE-001 reference association
 * and the OPT-AGE-001 per-cohort beta products as fixed HIP device entry
 * points. It includes only its permitted compiler header, performs no runtime
 * work (allocation, copies, launches and synchronization belong to the backend
 * adapter) and never names the adapter. Every arithmetic statement below is one
 * binary32 primitive; reference_update pins contraction off, and division and
 * square root are the compiler's correctly rounded binary32 operations.
 */
namespace kamerton::hip::optimizer::device_program {

/** Status bits one program ORs into its single status word. They equal the
 * optimizer port's declared bits (the adapter asserts the equality). */
inline constexpr std::uint32_t gradient_nonfinite_status = 1U;
inline constexpr std::uint32_t result_nonfinite_status = 2U;
inline constexpr std::uint32_t cohort_address_status = 4U;

// Rule: performance-enum-size
// Reason: Fixed-width host/device launch ABI.
// Owner: CPP HIP
// NOLINTNEXTLINE(performance-enum-size)
enum class CohortAddressing : std::uint32_t {
  element = 0U,
  row = 1U,
  column = 2U,
};

/** OPT-AGE-001 update_cohort_partition index of a flat row-major element. */
struct DeviceCohortAddress final {
  std::uint64_t base;
  std::uint64_t columns;
  CohortAddressing addressing;
};

/** Materialized binary32 configuration scalars and one parameter's role. */
struct UpdateScalars final {
  float learning_rate;
  float beta_one;
  float beta_two;
  float optimizer_epsilon;
  float weight_decay;
  std::uint32_t decays;
  DeviceCohortAddress cohort_address;
  std::uint64_t cohort_count;
};

__device__ inline void record_status(std::uint32_t *status, std::uint32_t bit) {
  static_assert(std::is_same_v<std::uint32_t, unsigned int>);
  atomicOr(status, bit);
}

/** One primitive's result, recording a nonfinite value. */
__device__ inline float checked(float value, std::uint32_t *status) {
  if (!isfinite(value)) {
    record_status(status, result_nonfinite_status);
  }
  return value;
}

/** Cohort of `element`, or cohort_count when the address leaves the plan. */
__device__ inline std::uint64_t cohort_of(const UpdateScalars &scalars,
                                          std::uint64_t element) {
  const DeviceCohortAddress &address = scalars.cohort_address;
  std::uint64_t offset = element;
  if (address.addressing == CohortAddressing::row) {
    offset = address.columns == 0U ? scalars.cohort_count
                                   : element / address.columns;
  } else if (address.addressing == CohortAddressing::column) {
    offset = address.columns == 0U ? scalars.cohort_count
                                   : element % address.columns;
  }
  const std::uint64_t cohort = address.base + offset;
  return cohort < address.base ? scalars.cohort_count : cohort;
}

struct UpdateOutcome final {
  float parameter;
  float first_moment;
  float second_moment;
};

/**
 * OPT-STATE-001 reference association for one active element whose cohort
 * products were already advanced exactly once (OPT-AGE-001):
 *   m' = beta_one * m + (1 - beta_one) * g
 *   v' = beta_two * v + (1 - beta_two) * g * g
 *   direction = (m' / (1 - p1)) / (sqrt(v' / (1 - p2)) + epsilon)
 *   w' = w * (1 - learning_rate * weight_decay) - learning_rate * direction,
 * with the decay multiplier exactly one for a non-decayed bias.
 */
__device__ inline UpdateOutcome
// Rule: bugprone-easily-swappable-parameters
// Reason: OPT-STATE reference order is parameter, gradient, moments,
// products.
// Owner: CPP HIP
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
reference_update(float parameter, float gradient, float first_moment,
                 float second_moment, float first_product, float second_product,
                 const UpdateScalars &scalars, std::uint32_t *status) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  // Reference uncontracted binary32 association (OPT-STATE-001 permits
  // reassociation and fusion within TOL-001; this kernel keeps one
  // uncontracted binary32 primitive per statement).
#pragma clang fp contract(off)
  const float one_minus_beta_one = checked(1.0F - scalars.beta_one, status);
  const float one_minus_beta_two = checked(1.0F - scalars.beta_two, status);
  const float retained_first = checked(scalars.beta_one * first_moment, status);
  const float gradient_share = checked(one_minus_beta_one * gradient, status);
  const float next_first = checked(retained_first + gradient_share, status);
  const float gradient_square = checked(gradient * gradient, status);
  const float retained_second =
      checked(scalars.beta_two * second_moment, status);
  const float square_share =
      checked(one_minus_beta_two * gradient_square, status);
  const float next_second = checked(retained_second + square_share, status);
  const float first_correction = checked(1.0F - first_product, status);
  const float second_correction = checked(1.0F - second_product, status);
  const float corrected_first = checked(next_first / first_correction, status);
  const float corrected_second =
      checked(next_second / second_correction, status);
  const float root_second = checked(sqrtf(corrected_second), status);
  const float denominator =
      checked(root_second + scalars.optimizer_epsilon, status);
  const float direction = checked(corrected_first / denominator, status);
  const float decay_fraction =
      checked(scalars.learning_rate * scalars.weight_decay, status);
  const float multiplier =
      scalars.decays != 0U ? checked(1.0F - decay_fraction, status) : 1.0F;
  const float decayed = checked(parameter * multiplier, status);
  const float delta = checked(scalars.learning_rate * direction, status);
  return {
      .parameter = checked(decayed - delta, status),
      .first_moment = next_first,
      .second_moment = next_second,
  };
}

/** OPT-AGE-001 product_update for one cohort: an active cohort multiplies
 * each product by its beta exactly once; a frozen cohort keeps both. */
struct AdvanceCohortProducts final {
  CohortProductBuffers buffers;
  float beta_one;
  float beta_two;
  std::uint32_t *status;

  __device__ void operator()(std::uint64_t cohort) const {
    if (buffers.frozen[cohort] != 0U) {
      buffers.next_first_beta_product[cohort] =
          buffers.first_beta_product[cohort];
      buffers.next_second_beta_product[cohort] =
          buffers.second_beta_product[cohort];
      return;
    }
    buffers.next_first_beta_product[cohort] =
        checked(buffers.first_beta_product[cohort] * beta_one, status);
    buffers.next_second_beta_product[cohort] =
        checked(buffers.second_beta_product[cohort] * beta_two, status);
  }
};

/** One element of a parameter whose moments are stored as binary32. */
struct UpdateBinary32MomentParameter final {
  Binary32MomentBuffers buffers;
  UpdateScalars scalars;
  std::uint32_t *status;

  __device__ void operator()(std::uint64_t element) const {
    const float gradient_value = buffers.gradient[element];
    if (!isfinite(gradient_value)) {
      record_status(status, gradient_nonfinite_status);
    }
    const std::uint64_t cohort = cohort_of(scalars, element);
    if (cohort >= scalars.cohort_count) {
      record_status(status, cohort_address_status);
      return;
    }
    if (buffers.frozen[cohort] != 0U) {
      buffers.next_parameter[element] = buffers.parameter[element];
      buffers.next_first_moment[element] = buffers.first_moment[element];
      buffers.next_second_moment[element] = buffers.second_moment[element];
      return;
    }
    const UpdateOutcome outcome = reference_update(
        buffers.parameter[element], gradient_value,
        buffers.first_moment[element], buffers.second_moment[element],
        buffers.next_first_beta_product[cohort],
        buffers.next_second_beta_product[cohort], scalars, status);
    buffers.next_parameter[element] = outcome.parameter;
    buffers.next_first_moment[element] = outcome.first_moment;
    buffers.next_second_moment[element] = outcome.second_moment;
  }
};

/** Grid-stride entry point applying one element program to [0, count). */
template <typename ElementProgram>
__global__ void run_element_program(ElementProgram program,
                                    std::uint64_t element_count) {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  const std::uint64_t first =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t element = first; element < element_count;
       element += stride) {
    program(element);
  }
  // NOLINTEND(readability-static-accessed-through-instance)
}

} // namespace kamerton::hip::optimizer::device_program

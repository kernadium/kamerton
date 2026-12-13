#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <cstdint>

namespace kamerton::kokkos::optimizer::device_program {

struct DeviceCohortLayout final {
  std::uint64_t base;
  std::uint64_t divisor;
  std::uint8_t kind;

  KOKKOS_INLINE_FUNCTION
  std::uint64_t ordinal(std::uint64_t flat_index) const noexcept {
    if (kind == 1U) {
      return base + (flat_index / divisor);
    }
    if (kind == 2U) {
      return base + (flat_index % divisor);
    }
    return base + flat_index;
  }
};

struct ElementUpdate final {
  float parameter;
  float first_moment;
  float second_moment;
};

/** Named inputs preserve the closed scalar transition's operand roles. */
struct ElementUpdateRequest final {
  float parameter;
  float gradient;
  float first_moment;
  float second_moment;
  float next_first_product;
  float next_second_product;
  float beta_one;
  float beta_two;
  float one_minus_beta_one;
  float one_minus_beta_two;
  float learning_rate;
  float epsilon;
  float decay_multiplier;
  bool apply_weight_decay;
};

/** One element of the fp32 AdamW transition (NUMERICS-001
 * operation_table.optimizer), evaluated in this order:
 *   first = beta_one * first_moment + (1 - beta_one) * gradient
 *   second = beta_two * second_moment + (1 - beta_two) * (gradient^2)
 *   corrected_first = first / (1 - next_first_product)
 *   corrected_second = second / (1 - next_second_product)
 *   parameter' = parameter * decay_multiplier
 *                - learning_rate * (corrected_first
 *                                   / (sqrt(corrected_second) + epsilon))
 * The products are the cohort's already advanced OPT-AGE-001 values, and
 * decay_multiplier = 1 - learning_rate * weight_decay applies only to decayed
 * tensors. Any non-finite or out-of-domain intermediate sets status bit 4. */
template <typename Status>
KOKKOS_INLINE_FUNCTION ElementUpdate
update_element(const ElementUpdateRequest &request, const Status &status) {
  // The exact optimizer bytes (OPT-STATE-001): every product and sum in this
  // update is rounded separately, never contracted, whatever the build's mode.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  const float updated_first = (request.beta_one * request.first_moment) +
                              (request.one_minus_beta_one * request.gradient);
  const float gradient_square = request.gradient * request.gradient;
  const float updated_second = (request.beta_two * request.second_moment) +
                               (request.one_minus_beta_two * gradient_square);
  const float first_correction = 1.0F - request.next_first_product;
  const float second_correction = 1.0F - request.next_second_product;
  const float corrected_first = updated_first / first_correction;
  const float corrected_second = updated_second / second_correction;
  const float denominator = Kokkos::sqrt(corrected_second) + request.epsilon;
  const float adaptive_direction = corrected_first / denominator;
  const float decayed =
      request.parameter *
      (request.apply_weight_decay ? request.decay_multiplier : 1.0F);
  const float updated_parameter =
      decayed - (request.learning_rate * adaptive_direction);
  if (!Kokkos::isfinite(updated_first) || !Kokkos::isfinite(updated_second) ||
      updated_second < 0.0F || !Kokkos::isfinite(first_correction) ||
      !Kokkos::isfinite(second_correction) || first_correction <= 0.0F ||
      second_correction <= 0.0F || !Kokkos::isfinite(corrected_first) ||
      !Kokkos::isfinite(corrected_second) || corrected_second < 0.0F ||
      !Kokkos::isfinite(denominator) || denominator <= 0.0F ||
      !Kokkos::isfinite(adaptive_direction) ||
      !Kokkos::isfinite(updated_parameter)) {
    Kokkos::atomic_fetch_or(&status(), 4U);
  }
  return {
      .parameter = updated_parameter,
      .first_moment = updated_first,
      .second_moment = updated_second,
  };
}

struct CohortProductSample final {
  float first = 0.0F;
  float second = 0.0F;
};

template <typename Status>
KOKKOS_INLINE_FUNCTION void
validate_cohort_products(const CohortProductSample &sample,
                         const Status &status) noexcept {
  if (!Kokkos::isfinite(sample.first) || !Kokkos::isfinite(sample.second)) {
    Kokkos::atomic_fetch_or(&status(), 1U);
  }
  if (sample.first < 0.0F || sample.first > 1.0F || sample.second < 0.0F ||
      sample.second > 1.0F ||
      __builtin_bit_cast(std::uint32_t, sample.first) == 0x8000'0000U ||
      __builtin_bit_cast(std::uint32_t, sample.second) == 0x8000'0000U) {
    Kokkos::atomic_fetch_or(&status(), 2U);
  }
}

struct UpdateStepInputs final {
  float parameter = 0.0F;
  float gradient = 0.0F;
  float first_moment = 0.0F;
  float second_moment = 0.0F;
};

template <typename Status>
KOKKOS_INLINE_FUNCTION void
validate_update_inputs(const UpdateStepInputs &inputs,
                       const Status &status) noexcept {
  if (!Kokkos::isfinite(inputs.parameter) ||
      !Kokkos::isfinite(inputs.gradient) ||
      !Kokkos::isfinite(inputs.first_moment) ||
      !Kokkos::isfinite(inputs.second_moment)) {
    Kokkos::atomic_fetch_or(&status(), 1U);
  }
  if (inputs.second_moment < 0.0F) {
    Kokkos::atomic_fetch_or(&status(), 2U);
  }
}

/** Closed OPT-AGE-001 product transition for resolved freeze bytes:
 * next_first_product = first_product * beta_one and next_second_product =
 * second_product * beta_two, unless the cohort is frozen, when both products
 * keep their values. */
template <typename InputProducts, typename OutputProducts, typename Frozen,
          typename Status>
struct AdvanceCohortProducts final {
  InputProducts old_first;
  InputProducts old_second;
  OutputProducts next_first;
  OutputProducts next_second;
  Frozen frozen;
  Status status;
  float beta_one;
  float beta_two;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t cohort) const {
    const float first = old_first(cohort);
    const float second = old_second(cohort);
    validate_cohort_products({.first = first, .second = second}, status);
    const bool is_frozen = frozen(cohort) != 0U;
    const float next_first_value = is_frozen ? first : first * beta_one;
    const float next_second_value = is_frozen ? second : second * beta_two;
    if (!Kokkos::isfinite(next_first_value) ||
        !Kokkos::isfinite(next_second_value)) {
      Kokkos::atomic_fetch_or(&status(), 4U);
    }
    next_first(cohort) = next_first_value;
    next_second(cohort) = next_second_value;
  }
};

/** Closed fp32 AdamW parameter/moment transition for one resolved tensor. */
template <typename InputValues, typename OutputValues, typename Products,
          typename Frozen, typename Status>
struct UpdateParameter final {
  InputValues old_parameter;
  InputValues gradient;
  InputValues old_first;
  InputValues old_second;
  OutputValues next_parameter;
  OutputValues next_first;
  OutputValues next_second;
  Products next_first_products;
  Products next_second_products;
  Frozen frozen;
  Status status;
  DeviceCohortLayout cohort_layout;
  float beta_one;
  float beta_two;
  float one_minus_beta_one;
  float one_minus_beta_two;
  float learning_rate;
  float epsilon;
  float decay_multiplier;
  bool apply_weight_decay;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t index) const {
    const std::uint64_t cohort = cohort_layout.ordinal(index);
    const float parameter_value = old_parameter(index);
    const float gradient_value = gradient(index);
    const float first_value = old_first(index);
    const float second_value = old_second(index);
    validate_update_inputs(
        {
            .parameter = parameter_value,
            .gradient = gradient_value,
            .first_moment = first_value,
            .second_moment = second_value,
        },
        status);
    if (frozen(cohort) != 0U) {
      next_parameter(index) = parameter_value;
      next_first(index) = first_value;
      next_second(index) = second_value;
      return;
    }

    const ElementUpdate update = update_element(
        {
            .parameter = parameter_value,
            .gradient = gradient_value,
            .first_moment = first_value,
            .second_moment = second_value,
            .next_first_product = next_first_products(cohort),
            .next_second_product = next_second_products(cohort),
            .beta_one = beta_one,
            .beta_two = beta_two,
            .one_minus_beta_one = one_minus_beta_one,
            .one_minus_beta_two = one_minus_beta_two,
            .learning_rate = learning_rate,
            .epsilon = epsilon,
            .decay_multiplier = decay_multiplier,
            .apply_weight_decay = apply_weight_decay,
        },
        status);
    next_parameter(index) = update.parameter;
    next_first(index) = update.first_moment;
    next_second(index) = update.second_moment;
  }
};

} // namespace kamerton::kokkos::optimizer::device_program

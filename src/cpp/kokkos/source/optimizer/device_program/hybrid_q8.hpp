#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>

#include "adamw32_step.hpp"
#include "q8_codebook_words.hpp"

namespace kamerton::kokkos::optimizer::device_program {

// contract: OPT-STATE-001 block_layout.block_size; each q8 tensor keeps one
// first-moment and one second-moment scale per 256 consecutive elements (the
// last block may be shorter), so changing it changes every persisted q8 scale
// count.
inline constexpr std::uint64_t q8_block_size = 256U;

/** The active OPT-STATE-001 exact authenticated table value for one code. */
KOKKOS_INLINE_FUNCTION
float q8_codebook_value(std::uint8_t kind, std::uint8_t code) noexcept {
  return __builtin_bit_cast(float, q8_codebook_word(kind, code));
}

struct Q8BlockQuery final {
  std::uint64_t block = 0U;
  std::uint64_t element_count = 0U;
};

struct Q8BlockSpan final {
  std::uint64_t start = 0U;
  std::uint64_t length = 0U;
};

KOKKOS_INLINE_FUNCTION
Q8BlockSpan q8_block_span(const Q8BlockQuery &query) noexcept {
  const std::uint64_t start = query.block * q8_block_size;
  const std::uint64_t remaining = query.element_count - start;
  return {
      .start = start,
      .length = remaining < q8_block_size ? remaining : q8_block_size,
  };
}

struct Q8ScalePair final {
  float first = 0.0F;
  float second = 0.0F;
};

struct Q8ScaleFlags final {
  bool first_zero = false;
  bool second_zero = false;
};

template <typename Status>
KOKKOS_INLINE_FUNCTION Q8ScaleFlags validate_q8_scale_pair(
    const Q8ScalePair &scales, const Status &status) noexcept {
  const std::uint32_t first_bits =
      __builtin_bit_cast(std::uint32_t, scales.first);
  const std::uint32_t second_bits =
      __builtin_bit_cast(std::uint32_t, scales.second);
  if (!Kokkos::isfinite(scales.first) || !Kokkos::isfinite(scales.second)) {
    Kokkos::atomic_fetch_or(&status(), 1U);
  }
  if (scales.first < 0.0F || scales.second < 0.0F ||
      first_bits == 0x8000'0000U || second_bits == 0x8000'0000U) {
    Kokkos::atomic_fetch_or(&status(), 2U);
  }
  return {
      .first_zero = (first_bits & 0x7fff'ffffU) == 0U,
      .second_zero = (second_bits & 0x7fff'ffffU) == 0U,
  };
}

struct Q8CodePair final {
  std::uint8_t first = 0U;
  std::uint8_t second = 0U;
};

struct DecodedQ8Pair final {
  float first = 0.0F;
  float second = 0.0F;
};

struct Q8EndpointState final {
  bool first = false;
  bool second = false;
};

KOKKOS_INLINE_FUNCTION
DecodedQ8Pair decode_q8_pair(const Q8ScalePair &scales,
                             const Q8CodePair &codes) noexcept {
  return {
      .first = scales.first * q8_codebook_value(0U, codes.first),
      .second = scales.second * q8_codebook_value(1U, codes.second),
  };
}

template <typename Status>
KOKKOS_INLINE_FUNCTION void
track_q8_block_codes(const Q8CodePair &codes, const Q8ScaleFlags &flags,
                     Q8EndpointState &endpoints,
                     const Status &status) noexcept {
  endpoints.first = endpoints.first || codes.first == 0U || codes.first == 255U;
  endpoints.second = endpoints.second || codes.second == 255U;
  if ((flags.first_zero && codes.first != 127U) ||
      (flags.second_zero && codes.second != 0U)) {
    Kokkos::atomic_fetch_or(&status(), 2U);
  }
}

template <typename Status>
KOKKOS_INLINE_FUNCTION DecodedQ8Pair
track_and_decode_q8_codes(const Q8CodePair &codes, const Q8ScalePair &scales,
                          const Q8ScaleFlags &flags, Q8EndpointState &endpoints,
                          const Status &status) noexcept {
  track_q8_block_codes(codes, flags, endpoints, status);
  return decode_q8_pair(scales, codes);
}

template <typename Status>
KOKKOS_INLINE_FUNCTION void
validate_q8_block_endpoints(const Q8ScaleFlags &flags,
                            const Q8EndpointState &endpoints,
                            const Status &status) noexcept {
  if ((!flags.first_zero && !endpoints.first) ||
      (!flags.second_zero && !endpoints.second)) {
    Kokkos::atomic_fetch_or(&status(), 2U);
  }
}

// A moment's bits with the sign cleared. As unsigned integers they order like
// the magnitudes, so a block maximum needs no floating-point comparison.
KOKKOS_INLINE_FUNCTION
std::uint32_t q8_magnitude_bits(float value) noexcept {
  return __builtin_bit_cast(std::uint32_t, value) & 0x7fff'ffffU;
}

KOKKOS_INLINE_FUNCTION
double absolute_distance(float left, float right) noexcept {
  const double difference =
      static_cast<double>(left) - static_cast<double>(right);
  return difference < 0.0 ? -difference : difference;
}

/** Nearest table entry with exact lower-numeric-code tie breaking. */
KOKKOS_INLINE_FUNCTION
std::uint8_t nearest_q8_code(std::uint8_t kind, float value) noexcept {
  std::uint16_t first = 0U;
  std::uint16_t last = 256U;
  while (first < last) {
    const std::uint16_t middle =
        static_cast<std::uint16_t>(first + ((last - first) / 2U));
    if (q8_codebook_value(kind, static_cast<std::uint8_t>(middle)) < value) {
      first = static_cast<std::uint16_t>(middle + 1U);
    } else {
      last = middle;
    }
  }
  if (first == 0U) {
    return 0U;
  }
  if (first == 256U) {
    return 255U;
  }
  const auto upper = static_cast<std::uint8_t>(first);
  const auto lower = static_cast<std::uint8_t>(first - 1U);
  const std::uint8_t candidate =
      absolute_distance(q8_codebook_value(kind, upper), value) <
              absolute_distance(q8_codebook_value(kind, lower), value)
          ? upper
          : lower;
  return candidate;
}

/** Encode one value from a nonzero-scale block. */
KOKKOS_INLINE_FUNCTION
std::uint8_t encode_q8_value(std::uint8_t kind, float raw_value,
                             float scale) noexcept {
  const std::uint32_t raw_bits = __builtin_bit_cast(std::uint32_t, raw_value);
  if (kind == 0U && (raw_bits & 0x7fff'ffffU) == 0U) {
    // OPT-STATE-001: both raw zero signs select the sole positive zero.
    return std::uint8_t{127U};
  }
  return nearest_q8_code(kind, raw_value / scale);
}

struct Q8BlockInput final {
  Q8BlockSpan span;
  Q8ScalePair scales;
  Q8ScaleFlags flags;
};

struct Q8BlockMaximum final {
  std::uint32_t first;
  std::uint32_t second;
};

/** One q8 block: validate/decode, update in fp32, then encode new storage. */
template <typename InputValues, typename InputCodes, typename InputScales,
          typename OutputValues, typename OutputCodes, typename OutputScales,
          typename Products, typename Frozen, typename Status>
struct UpdateHybridQ8Block final {
  InputValues old_parameter;
  InputValues gradient;
  InputCodes old_first_code;
  InputScales old_first_scale;
  InputCodes old_second_code;
  InputScales old_second_scale;
  OutputValues next_parameter;
  OutputCodes next_first_code;
  OutputScales next_first_scale;
  OutputCodes next_second_code;
  OutputScales next_second_scale;
  Products next_first_products;
  Products next_second_products;
  Frozen frozen;
  Status status;
  DeviceCohortLayout cohort_layout;
  std::uint64_t element_count;
  float beta_one;
  float beta_two;
  float one_minus_beta_one;
  float one_minus_beta_two;
  float learning_rate;
  float epsilon;
  float decay_multiplier;
  bool apply_weight_decay;

  KOKKOS_INLINE_FUNCTION
  ElementUpdate next_update(std::uint64_t index, const ElementUpdate &current,
                            float gradient_value) const {
    const std::uint64_t cohort = cohort_layout.ordinal(index);
    if (frozen(cohort) != 0U) {
      return current;
    }
    return update_element(
        {
            .parameter = current.parameter,
            .gradient = gradient_value,
            .first_moment = current.first_moment,
            .second_moment = current.second_moment,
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
  }

  KOKKOS_INLINE_FUNCTION
  Q8BlockMaximum update_parameters(const Q8BlockInput &input) const {
    Q8EndpointState endpoints;
    std::uint32_t first_maximum = 0U;
    std::uint32_t second_maximum = 0U;
    for (std::uint64_t offset = 0U; offset < input.span.length; ++offset) {
      const std::uint64_t index = input.span.start + offset;
      const DecodedQ8Pair decoded = track_and_decode_q8_codes(
          {
              .first = old_first_code(index),
              .second = old_second_code(index),
          },
          input.scales, input.flags, endpoints, status);
      const float parameter_value = old_parameter(index);
      const float gradient_value = gradient(index);
      validate_update_inputs(
          {
              .parameter = parameter_value,
              .gradient = gradient_value,
              .first_moment = decoded.first,
              .second_moment = decoded.second,
          },
          status);
      const ElementUpdate update =
          next_update(index,
                      {
                          .parameter = parameter_value,
                          .first_moment = decoded.first,
                          .second_moment = decoded.second,
                      },
                      gradient_value);
      next_parameter(index) = update.parameter;
      first_maximum =
          Kokkos::max(first_maximum, q8_magnitude_bits(update.first_moment));
      second_maximum =
          Kokkos::max(second_maximum, q8_magnitude_bits(update.second_moment));
    }
    validate_q8_block_endpoints(input.flags, endpoints, status);
    return {
        .first = first_maximum,
        .second = second_maximum,
    };
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t block) const {
    const Q8BlockSpan span =
        q8_block_span({.block = block, .element_count = element_count});
    const Q8ScalePair scales = {
        .first = old_first_scale(block),
        .second = old_second_scale(block),
    };
    const Q8ScaleFlags flags = validate_q8_scale_pair(scales, status);
    const Q8BlockMaximum maximum = update_parameters({
        .span = span,
        .scales = scales,
        .flags = flags,
    });
    const float next_first_scale_value =
        __builtin_bit_cast(float, maximum.first);
    const float next_second_scale_value =
        __builtin_bit_cast(float, maximum.second);
    next_first_scale(block) = next_first_scale_value;
    next_second_scale(block) = next_second_scale_value;
    for (std::uint64_t offset = 0U; offset < span.length; ++offset) {
      const std::uint64_t index = span.start + offset;
      const DecodedQ8Pair decoded =
          decode_q8_pair(scales, {
                                     .first = old_first_code(index),
                                     .second = old_second_code(index),
                                 });
      const ElementUpdate update =
          next_update(index,
                      {
                          .parameter = old_parameter(index),
                          .first_moment = decoded.first,
                          .second_moment = decoded.second,
                      },
                      gradient(index));
      next_first_code(index) = maximum.first == 0U
                                   ? std::uint8_t{127U}
                                   : encode_q8_value(0U, update.first_moment,
                                                     next_first_scale_value);
      next_second_code(index) = maximum.second == 0U
                                    ? std::uint8_t{0U}
                                    : encode_q8_value(1U, update.second_moment,
                                                      next_second_scale_value);
    }
  }
};

} // namespace kamerton::kokkos::optimizer::device_program

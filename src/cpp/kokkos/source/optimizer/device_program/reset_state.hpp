#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>

#include "hybrid_q8.hpp"

namespace kamerton::kokkos::optimizer::device_program {

template <typename Input, typename Output, typename Status>
struct CopyParameter final {
  Input input;
  Output output;
  Status status;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t index) const {
    const float value = input(index);
    if (!Kokkos::isfinite(value)) {
      Kokkos::atomic_fetch_or(&status(), 1U);
    }
    output(index) = value;
  }
};

template <typename Input, typename Output, typename Status>
struct CopyFp32Moments final {
  Input old_first;
  Input old_second;
  Output next_first;
  Output next_second;
  Status status;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t index) const {
    const float first = old_first(index);
    const float second = old_second(index);
    if (!Kokkos::isfinite(first) || !Kokkos::isfinite(second)) {
      Kokkos::atomic_fetch_or(&status(), 1U);
    }
    if (second < 0.0F ||
        __builtin_bit_cast(std::uint32_t, second) == 0x80000000U) {
      Kokkos::atomic_fetch_or(&status(), 2U);
    }
    next_first(index) = first;
    next_second(index) = second;
  }
};

template <typename InputCodes, typename InputScales, typename OutputCodes,
          typename OutputScales, typename Status>
struct CopyQ8Moments final {
  InputCodes old_first_code;
  InputScales old_first_scale;
  InputCodes old_second_code;
  InputScales old_second_scale;
  OutputCodes next_first_code;
  OutputScales next_first_scale;
  OutputCodes next_second_code;
  OutputScales next_second_scale;
  Status status;
  std::uint64_t element_count;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t block) const {
    const Q8ScalePair scales = {
        .first = old_first_scale(block),
        .second = old_second_scale(block),
    };
    const Q8ScaleFlags flags = validate_q8_scale_pair(scales, status);
    const Q8BlockSpan span =
        q8_block_span({.block = block, .element_count = element_count});
    Q8EndpointState endpoints;
    for (std::uint64_t offset = 0U; offset < span.length; ++offset) {
      const std::uint64_t index = span.start + offset;
      const Q8CodePair codes = {
          .first = old_first_code(index),
          .second = old_second_code(index),
      };
      const DecodedQ8Pair moments =
          track_and_decode_q8_codes(codes, scales, flags, endpoints, status);
      if (!Kokkos::isfinite(moments.first) ||
          !Kokkos::isfinite(moments.second)) {
        Kokkos::atomic_fetch_or(&status(), 1U);
      }
      if (moments.second < 0.0F) {
        Kokkos::atomic_fetch_or(&status(), 2U);
      }
      next_first_code(index) = codes.first;
      next_second_code(index) = codes.second;
    }
    validate_q8_block_endpoints(flags, endpoints, status);
    next_first_scale(block) = scales.first;
    next_second_scale(block) = scales.second;
  }
};

template <typename Input, typename Output, typename Status>
struct CopyCohortProducts final {
  Input old_first;
  Input old_second;
  Output next_first;
  Output next_second;
  Status status;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t cohort) const {
    const float first = old_first(cohort);
    const float second = old_second(cohort);
    validate_cohort_products({.first = first, .second = second}, status);
    next_first(cohort) = first;
    next_second(cohort) = second;
  }
};

/** Writes reset material onto one matrix row (axis 0) or column (axis 1). */
template <typename Material, typename Parameter>
struct ResetParameterSlice final {
  Material material;
  Parameter parameter;
  std::uint64_t fixed_index;
  std::uint64_t matrix_width;
  std::uint8_t axis;

  KOKKOS_INLINE_FUNCTION
  std::uint64_t element_index(std::uint64_t offset) const noexcept {
    return axis == 0U ? (fixed_index * matrix_width) + offset
                      : (offset * matrix_width) + fixed_index;
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t offset) const {
    parameter(element_index(offset)) = material(offset);
  }
};

/** Writes a parameter reset slice and zeroes both fp32 moments on the same
 * matrix elements. */
template <typename Material, typename Parameter, typename Moment>
struct ResetFp32Slice final {
  ResetParameterSlice<Material, Parameter> parameter_slice;
  Moment first_moment;
  Moment second_moment;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t offset) const {
    parameter_slice(offset);
    const std::uint64_t index = parameter_slice.element_index(offset);
    first_moment(index) = 0.0F;
    second_moment(index) = 0.0F;
  }
};

template <typename InputCodes, typename InputScales, typename OutputCodes,
          typename OutputScales, typename Selected, typename Status>
struct ReencodeResetQ8Blocks final {
  InputCodes old_first_code;
  InputScales old_first_scale;
  InputCodes old_second_code;
  InputScales old_second_scale;
  OutputCodes next_first_code;
  OutputScales next_first_scale;
  OutputCodes next_second_code;
  OutputScales next_second_scale;
  Selected selected_indices;
  Status status;
  std::uint64_t element_count;
  std::uint64_t matrix_width;
  std::uint8_t axis;

  KOKKOS_INLINE_FUNCTION
  bool selected(std::uint64_t index) const {
    const std::uint64_t candidate =
        axis == 0U ? index / matrix_width : index % matrix_width;
    for (std::uint64_t item = 0U; item < selected_indices.extent(0); ++item) {
      if (selected_indices(item) == candidate) {
        return true;
      }
    }
    return false;
  }

  KOKKOS_INLINE_FUNCTION
  DecodedQ8Pair decoded_or_zero(std::uint64_t index,
                                const Q8ScalePair &scales) const {
    if (selected(index)) {
      return {.first = 0.0F, .second = 0.0F};
    }
    return decode_q8_pair(scales, {
                                      .first = old_first_code(index),
                                      .second = old_second_code(index),
                                  });
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t block) const {
    const Q8BlockSpan span =
        q8_block_span({.block = block, .element_count = element_count});
    bool touched = false;
    for (std::uint64_t offset = 0U; offset < span.length; ++offset) {
      touched = touched || selected(span.start + offset);
    }
    if (!touched) {
      return;
    }

    const Q8ScalePair old_scales = {
        .first = old_first_scale(block),
        .second = old_second_scale(block),
    };
    std::uint32_t first_maximum = 0U;
    std::uint32_t second_maximum = 0U;
    for (std::uint64_t offset = 0U; offset < span.length; ++offset) {
      const DecodedQ8Pair moments =
          decoded_or_zero(span.start + offset, old_scales);
      first_maximum =
          Kokkos::max(first_maximum, q8_magnitude_bits(moments.first));
      second_maximum =
          Kokkos::max(second_maximum, q8_magnitude_bits(moments.second));
    }
    const float first_scale = __builtin_bit_cast(float, first_maximum);
    const float second_scale = __builtin_bit_cast(float, second_maximum);
    next_first_scale(block) = first_scale;
    next_second_scale(block) = second_scale;
    for (std::uint64_t offset = 0U; offset < span.length; ++offset) {
      const std::uint64_t index = span.start + offset;
      const DecodedQ8Pair moments = decoded_or_zero(index, old_scales);
      next_first_code(index) =
          first_maximum == 0U ? std::uint8_t{127U}
                              : encode_q8_value(0U, moments.first, first_scale);
      next_second_code(index) =
          second_maximum == 0U
              ? std::uint8_t{0U}
              : encode_q8_value(1U, moments.second, second_scale);
    }
    if (!Kokkos::isfinite(first_scale) || !Kokkos::isfinite(second_scale)) {
      Kokkos::atomic_fetch_or(&status(), 1U);
    }
  }
};

template <typename Products, typename Selected>
struct ResetCohortProducts final {
  Products first;
  Products second;
  Selected selected_cohorts;

  KOKKOS_INLINE_FUNCTION
  void operator()(std::uint64_t selection) const {
    const std::uint64_t cohort = selected_cohorts(selection);
    first(cohort) = 1.0F;
    second(cohort) = 1.0F;
  }
};

} // namespace kamerton::kokkos::optimizer::device_program

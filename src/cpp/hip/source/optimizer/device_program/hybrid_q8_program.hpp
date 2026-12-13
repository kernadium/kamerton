#pragma once

#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "adamw32_program.hpp"
#include "q8_moment_views.hpp"

/**
 * cpp_hip hybrid blockwise q8 device program (OPT-STATE-001 hybrid_flow and
 * codec_format_layer): decode the authenticated old codes, update from those
 * decoded moments and the newly computed unquantized moments, then re-encode
 * every block that holds an active element. The block scale is the
 * block-parallel absolute maximum (sign bit cleared), each code is the nearest
 * codebook entry by binary64 distance to the one binary32 quotient, and an
 * exact tie keeps the lower code. An entirely frozen block stays
 * byte-identical.
 */
namespace kamerton::hip::optimizer::device_program {

/** contract: OPT-STATE-001 block_layout.block_size. One workgroup lane owns
 * one block element, so the launch extent equals this constant; a different
 * value would change every q8 scale and code. */
inline constexpr std::uint32_t q8_block_elements = 256U;
/** contract: OPT-STATE-001 codebook_payloads.entry_count_each. */
inline constexpr std::uint32_t q8_codebook_entries = 256U;
/** contract: OPT-STATE-001 zero-block canonical spellings. Unsigned code 0
 * denotes arithmetic zero only when the block scale is +0. */
inline constexpr std::uint8_t signed_zero_code = 127U;
inline constexpr std::uint8_t unsigned_zero_block_code = 0U;

/** Lowest code whose binary64 distance to the binary32 quotient is minimal. */
__device__ inline std::uint32_t nearest_code(float quotient,
                                             const float *codebook) {
  const double exact_quotient = static_cast<double>(quotient);
  std::uint32_t low = 0U;
  std::uint32_t high = q8_codebook_entries;
  while (low < high) {
    const std::uint32_t middle = (low + high) / 2U;
    if (static_cast<double>(codebook[middle]) < exact_quotient) {
      low = middle + 1U;
    } else {
      high = middle;
    }
  }
  if (low == 0U) {
    return 0U;
  }
  if (low == q8_codebook_entries) {
    return q8_codebook_entries - 1U;
  }
  const double lower_distance =
      exact_quotient - static_cast<double>(codebook[low - 1U]);
  const double upper_distance =
      static_cast<double>(codebook[low]) - exact_quotient;
  return upper_distance < lower_distance ? low : (low - 1U);
}

/** Shared per-block scratch of one q8 workgroup. */
struct HybridQ8Scratch final {
  float signed_codebook[q8_codebook_entries];
  float unsigned_codebook[q8_codebook_entries];
  std::uint32_t first_magnitude[q8_block_elements];
  std::uint32_t second_magnitude[q8_block_elements];
};

struct HybridQ8Logical final {
  float first_moment;
  float second_moment;
  bool active;
};

/** Shared OPT-STATE q8 block encoding for update and reset transitions.
 * The transition owns parameter changes and returns logical moments; this
 * codec preserves an untouched block's exact codes and scales. */
template <typename BlockProgram>
// NOLINTNEXTLINE(readability-function-size) source-exception: rules=SOURCE_COMPLEXITY; reason=One q8 workgroup transition retains barrier placement and ordered scale and code publication for untouched blocks; owner=CPP HIP
__device__ void transition_q8_block(const BlockProgram &program,
                                    std::uint64_t block, std::uint32_t lane,
                                    HybridQ8Scratch &scratch) {
  scratch.signed_codebook[lane] = program.buffers.signed_codebook[lane];
  scratch.unsigned_codebook[lane] = program.buffers.unsigned_codebook[lane];
  __syncthreads();
  const std::uint64_t element = (block * q8_block_elements) + lane;
  const bool in_range = element < program.element_count;
  HybridQ8Logical logical{
      .first_moment = 0.0F,
      .second_moment = 0.0F,
      .active = false,
  };
  if (in_range) {
    logical = program.decode_and_transition(block, element, scratch);
  }
  constexpr std::uint32_t magnitude_mask = 0x7fff'ffffU;
  scratch.first_magnitude[lane] =
      std::bit_cast<std::uint32_t>(logical.first_moment) & magnitude_mask;
  scratch.second_magnitude[lane] =
      std::bit_cast<std::uint32_t>(logical.second_moment) & magnitude_mask;
  const bool block_changed = __syncthreads_or(logical.active ? 1 : 0) != 0;
  // Block-parallel absolute maximum; max is exact in any lane order.
  for (std::uint32_t stride = q8_block_elements / 2U; stride > 0U;
       stride >>= 1U) {
    if (lane < stride) {
      const std::uint32_t partner = lane + stride;
      // Rule: readability-use-std-min-max
      // Reason: Keep guarded LDS writes in device code without host std::max
      // calls.
      // Owner: CPP HIP
      // NOLINTBEGIN(readability-use-std-min-max)
      if (scratch.first_magnitude[partner] > scratch.first_magnitude[lane]) {
        scratch.first_magnitude[lane] = scratch.first_magnitude[partner];
      }
      if (scratch.second_magnitude[partner] > scratch.second_magnitude[lane]) {
        scratch.second_magnitude[lane] = scratch.second_magnitude[partner];
      }
      // NOLINTEND(readability-use-std-min-max)
    }
    __syncthreads();
  }
  if (!block_changed) {
    if (in_range) {
      program.buffers.moment_outputs.first_code[element] =
          program.buffers.moment_inputs.first_code[element];
      program.buffers.moment_outputs.second_code[element] =
          program.buffers.moment_inputs.second_code[element];
    }
    if (lane == 0U) {
      program.buffers.moment_outputs.first_scale[block] =
          program.buffers.moment_inputs.first_scale[block];
      program.buffers.moment_outputs.second_scale[block] =
          program.buffers.moment_inputs.second_scale[block];
    }
    return;
  }
  const std::uint32_t first_scale_bits = scratch.first_magnitude[0U];
  const std::uint32_t second_scale_bits = scratch.second_magnitude[0U];
  const float block_first_scale = std::bit_cast<float>(first_scale_bits);
  const float block_second_scale = std::bit_cast<float>(second_scale_bits);
  if (lane == 0U) {
    program.buffers.moment_outputs.first_scale[block] = block_first_scale;
    program.buffers.moment_outputs.second_scale[block] = block_second_scale;
  }
  if (!in_range) {
    return;
  }
  const std::uint32_t first_bits =
      std::bit_cast<std::uint32_t>(logical.first_moment);
  if (first_scale_bits == 0U || (first_bits & magnitude_mask) == 0U) {
    program.buffers.moment_outputs.first_code[element] = signed_zero_code;
  } else {
    const float quotient =
        checked(logical.first_moment / block_first_scale, program.status);
    program.buffers.moment_outputs.first_code[element] =
        static_cast<std::uint8_t>(
            nearest_code(quotient, &scratch.signed_codebook[0U]));
  }
  if (second_scale_bits == 0U) {
    program.buffers.moment_outputs.second_code[element] =
        unsigned_zero_block_code;
  } else {
    const float quotient =
        checked(logical.second_moment / block_second_scale, program.status);
    program.buffers.moment_outputs.second_code[element] =
        static_cast<std::uint8_t>(
            nearest_code(quotient, &scratch.unsigned_codebook[0U]));
  }
}

/** One 256-element block of a hybrid q8 parameter. */
struct UpdateHybridQ8Block final {
  using Scratch = HybridQ8Scratch;

  HybridQ8Buffers buffers;
  UpdateScalars scalars;
  std::uint64_t element_count;
  std::uint32_t *status;

  /** Decode and, for an active element, update; frozen elements keep their
   * decoded logical moments and parameter. */
  __device__ HybridQ8Logical
  decode_and_transition(std::uint64_t block, std::uint64_t element,
                        const HybridQ8Scratch &scratch) const {
    const float gradient_value = buffers.gradient[element];
    if (!isfinite(gradient_value)) {
      record_status(status, gradient_nonfinite_status);
    }
    // Decode: one binary32 multiplication of scale by codebook entry.
    const float old_first = checked(
        buffers.moment_inputs.first_scale[block] *
            scratch.signed_codebook[buffers.moment_inputs.first_code[element]],
        status);
    const float old_second = checked(
        buffers.moment_inputs.second_scale[block] *
            scratch
                .unsigned_codebook[buffers.moment_inputs.second_code[element]],
        status);
    const std::uint64_t cohort = cohort_of(scalars, element);
    if (cohort >= scalars.cohort_count) {
      record_status(status, cohort_address_status);
      buffers.next_parameter[element] = buffers.parameter[element];
      return {
          .first_moment = old_first,
          .second_moment = old_second,
          .active = false,
      };
    }
    if (buffers.frozen[cohort] != 0U) {
      buffers.next_parameter[element] = buffers.parameter[element];
      return {
          .first_moment = old_first,
          .second_moment = old_second,
          .active = false,
      };
    }
    const UpdateOutcome outcome = reference_update(
        buffers.parameter[element], gradient_value, old_first, old_second,
        buffers.next_first_beta_product[cohort],
        buffers.next_second_beta_product[cohort], scalars, status);
    buffers.next_parameter[element] = outcome.parameter;
    return {
        .first_moment = outcome.first_moment,
        .second_moment = outcome.second_moment,
        .active = true,
    };
  }

  __device__ void operator()(std::uint64_t block, std::uint32_t lane,
                             HybridQ8Scratch &scratch) const {
    transition_q8_block(*this, block, lane, scratch);
  }
};

/** One workgroup of q8_block_elements lanes per block of a block program. */
template <typename BlockProgram>
__global__ void __launch_bounds__(q8_block_elements)
    run_block_program(BlockProgram program) {
  // Rule: readability-static-accessed-through-instance
  // Reason: Preserve HIP's public device builtin spelling, not vendor-
  // internal types.
  // Owner: CPP HIP
  // NOLINTBEGIN(readability-static-accessed-through-instance)
  static_assert(
      std::is_same_v<typename BlockProgram::Scratch, HybridQ8Scratch>);
  static_assert(std::is_trivially_default_constructible_v<HybridQ8Scratch>);
  // Rule: bugprone-dynamic-static-initializers
  // Reason: AMD LLVM 24.0.0git compiler build
  // d6f6cb691863e9258034ab48c1dfce21689d5606 passes the trivial-default
  // assertion above; four builtin arrays have no dynamic initializer.
  // Transition writes precede the existing barriers and reads.
  // Owner: CPP HIP
  // NOLINTNEXTLINE(bugprone-dynamic-static-initializers)
  __shared__ HybridQ8Scratch scratch;
  program(blockIdx.x, threadIdx.x, scratch);
  // NOLINTEND(readability-static-accessed-through-instance)
}

} // namespace kamerton::hip::optimizer::device_program

#pragma once

#include <cstdint>

#include "hybrid_q8_program.hpp"
#include "q8_moment_views.hpp"

namespace kamerton::hip::optimizer::device_program {

/** OPT-AGE-001 reset: selected products become +1; every other product
 * stays bit-identical. Reset never changes the global update count. */
struct ResetCohortProducts final {
  ResetCohortBuffers buffers;

  __device__ void operator()(std::uint64_t cohort) const {
    const bool reset = buffers.selected[cohort] != 0U;
    buffers.next_first_beta_product[cohort] =
        reset ? 1.0F : buffers.first_beta_product[cohort];
    buffers.next_second_beta_product[cohort] =
        reset ? 1.0F : buffers.second_beta_product[cohort];
  }
};

/** Selected parameter elements take authenticated PRNG material and fresh
 * moments. The mask is derived from exact selected rows/columns by optim. */
struct ResetBinary32MomentParameter final {
  ResetBinary32Buffers buffers;
  std::uint32_t *status;

  __device__ void operator()(std::uint64_t element) const {
    const bool reset = buffers.selected[element] != 0U;
    buffers.next_parameter[element] =
        reset ? checked(buffers.material[element], status)
              : buffers.parameter[element];
    buffers.next_first_moment[element] =
        reset ? 0.0F : buffers.first_moment[element];
    buffers.next_second_moment[element] =
        reset ? 0.0F : buffers.second_moment[element];
  }
};

/** Reset selected logical moments before the shared q8 block codec. A
 * partially selected block decodes untouched moments and re-encodes the
 * complete block; an untouched block retains exact old codes and scales. */
struct ResetHybridQ8Block final {
  using Scratch = HybridQ8Scratch;

  ResetHybridQ8Buffers buffers;
  std::uint64_t element_count;
  std::uint32_t *status;

  __device__ HybridQ8Logical
  decode_and_transition(std::uint64_t block, std::uint64_t element,
                        const HybridQ8Scratch &scratch) const {
    if (buffers.selected[element] != 0U) {
      buffers.next_parameter[element] =
          checked(buffers.material[element], status);
      return {.first_moment = 0.0F, .second_moment = 0.0F, .active = true};
    }
    buffers.next_parameter[element] = buffers.parameter[element];
    return {
        .first_moment = checked(
            buffers.moment_inputs.first_scale[block] *
                scratch
                    .signed_codebook[buffers.moment_inputs.first_code[element]],
            status),
        .second_moment =
            checked(buffers.moment_inputs.second_scale[block] *
                        scratch.unsigned_codebook[buffers.moment_inputs
                                                      .second_code[element]],
                    status),
        .active = false,
    };
  }

  __device__ void operator()(std::uint64_t block, std::uint32_t lane,
                             HybridQ8Scratch &scratch) const {
    transition_q8_block(*this, block, lane, scratch);
  }
};

} // namespace kamerton::hip::optimizer::device_program

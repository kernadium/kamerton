#include "kamerton/hip/random_number_generation/neuron_reset_address.hpp"

#include <cstdint>

#include "kamerton/determinism/stream_constants.hpp"

namespace kamerton::hip::random_number_generation {
namespace {

// contract (PRNG-001 explicit_neuron_reset): the radix is the
// maximum random-matrix count; each matrix and generation owns 128 streams
// for the 256-attempt window; the largest block-matrix ordinal is
// 3 + 3 * 99999999; the largest generation is floor(2^60 / (300000002 * 128));
// the largest element index is 2147483647 * 2147483647 - 1. Changing any of
// them changes every reset stream and is a PRNG-001 contract event.
constexpr std::uint64_t matrix_ordinal_radix = 300'000'002U;
constexpr std::uint64_t streams_per_matrix = 128U;
constexpr std::uint32_t attempt_count = 256U;
constexpr std::uint64_t maximum_block_matrix_ordinal = 300'000'000U;
constexpr std::uint64_t maximum_generation = 30'023'997U;
constexpr std::uint64_t maximum_element_index = 4'611'686'014'132'420'608U;

void require_operands(const NeuronResetElement &element,
                      std::uint32_t sampler_attempt) {
  if (element.random_matrix_ordinal == 0U ||
      element.random_matrix_ordinal > maximum_block_matrix_ordinal) {
    throw NeuronResetAddressError(
        "neuron reset matrix ordinal is outside the block matrices");
  }
  if (element.neuron_reset_generation == 0U ||
      element.neuron_reset_generation > maximum_generation) {
    throw NeuronResetAddressError(
        "neuron reset generation is outside the explicit_neuron_reset domain");
  }
  if (element.element_index > maximum_element_index ||
      sampler_attempt >= attempt_count) {
    throw NeuronResetAddressError(
        "neuron reset element or sampler attempt is outside PRNG-001");
  }
}

} // namespace

NeuronResetAddress neuron_reset_address(const NeuronResetElement &element,
                                        std::uint32_t sampler_attempt) {
  namespace constants = determinism::stream_constants;
  require_operands(element, sampler_attempt);
  // The stated evaluation order; under the operand bounds no step can wrap
  // (the largest offset is below 2^60), and the result is rechecked against
  // the assigned subdomain.
  const std::uint64_t generation_offset =
      (element.neuron_reset_generation - 1U) * matrix_ordinal_radix;
  const std::uint64_t matrix_offset =
      (generation_offset + element.random_matrix_ordinal) * streams_per_matrix;
  const std::uint64_t stream_id =
      constants::neuron_reset_base + matrix_offset +
      static_cast<std::uint64_t>(sampler_attempt / 2U);
  if (stream_id < constants::neuron_reset_base ||
      stream_id > constants::neuron_reset_maximum) {
    throw NeuronResetAddressError(
        "neuron reset stream is outside the assigned complete subdomain");
  }
  const auto first_lane =
      static_cast<std::uint8_t>(2U * (sampler_attempt % 2U));
  return {
      .stream_id = stream_id,
      .block_counter = element.element_index,
      .first_lane = first_lane,
      .second_lane = static_cast<std::uint8_t>(first_lane + 1U),
  };
}

} // namespace kamerton::hip::random_number_generation

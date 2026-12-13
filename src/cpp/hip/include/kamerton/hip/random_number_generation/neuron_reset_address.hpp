#pragma once

#include <cstdint>
#include <stdexcept>

namespace kamerton::hip::random_number_generation {

/** An explicit_neuron_reset operand outside its PRNG-001 bound, refused before
 * any stream is formed or any destination is allocated. */
class NeuronResetAddressError final : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

/** One selected element of one reset block matrix: its PRNG-001
 * random-matrix ordinal, the authenticated prior-plus-one neuron reset
 * generation of its block-intermediate slice, and its GRAPH-001 row-major
 * element index inside the complete owning matrix. */
struct NeuronResetElement final {
  std::uint64_t random_matrix_ordinal;
  std::uint64_t neuron_reset_generation;
  std::uint64_t element_index;
};

/** One PRNG-001 explicit_neuron_reset Philox address: the stream and block
 * counter one sampler attempt of one element reads, and the two lanes of that
 * attempt's candidate pair. */
struct NeuronResetAddress final {
  std::uint64_t stream_id;
  std::uint64_t block_counter;
  std::uint8_t first_lane;
  std::uint8_t second_lane;

  friend bool operator==(const NeuronResetAddress &,
                         const NeuronResetAddress &) = default;
};

/**
 * PRNG-001 explicit_neuron_reset.address:
 *   stream_id = 0x4000000000000000 + (((neuron_reset_generation - 1)
 *               * 300000002 + random_matrix_ordinal) * 128
 *               + floor(sampler_attempt / 2)),
 *   block_counter = element_index, first_lane = 2 * (sampler_attempt mod 2),
 *   second_lane = first_lane + 1.
 * Every operand is checked before any product or sum: the block-matrix
 * ordinal in [1, 300000000], the generation in [1, 30023997], the element
 * index at most 4611686014132420608 and the attempt below 256; the stream
 * stays inside the assigned complete subdomain. Refuses with
 * NeuronResetAddressError.
 */
[[nodiscard]] NeuronResetAddress
neuron_reset_address(const NeuronResetElement &element,
                     std::uint32_t sampler_attempt);

} // namespace kamerton::hip::random_number_generation

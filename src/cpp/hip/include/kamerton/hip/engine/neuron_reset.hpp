#pragma once

#include <cstdint>
#include <vector>

#include "kamerton/configuration/configuration.hpp"

namespace kamerton::hip::engine {

/** The three binary32 slices one reset coordinate materializes, each in
 * model-index order: the selected up-projection row, gate-projection row and
 * down-projection column. */
struct NeuronResetWeights final {
  std::vector<float> up_projection_row;
  std::vector<float> gate_projection_row;
  std::vector<float> down_projection_column;
};

/**
 * PRNG-001 explicit_neuron_reset.materialization: fresh weights
 * for one block-intermediate coordinate and its authenticated prior-plus-one
 * neuron reset generation, keyed by the authenticated initialization
 * parameter_seed. Each element runs the normal sampler
 * (acceptance, binary32 order, 256-attempt window, execution math) at its
 * explicit_neuron_reset address, then round32(normal * effective_scale) with
 * the role scales: up and gate use 1/sqrt(model_width); down uses
 * 1/sqrt(intermediate_width) times the 1/sqrt(block_count) depth factor.
 * Random-matrix ordinals are 1 + 3b (up), 2 + 3b (gate) and 3 + 3b (down);
 * block counters are the GRAPH-001 row-major element indices
 * intermediate_index * model_width + model_index (up, gate) and
 * model_index * intermediate_width + intermediate_index (down).
 * Every address is checked before any destination is allocated; no parameter
 * or optimizer state is read or changed.
 */
[[nodiscard]] NeuronResetWeights materialize_neuron_reset_weights(
    const configuration::ModelConfiguration &model_configuration,
    std::uint64_t parameter_seed, std::uint64_t block_number,
    std::uint64_t intermediate_index, std::uint32_t neuron_reset_generation);

} // namespace kamerton::hip::engine

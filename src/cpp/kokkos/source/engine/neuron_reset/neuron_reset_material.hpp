#pragma once

#include <span>
#include <vector>

#include "kamerton/contracts/optimizer_reset.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"

namespace kamerton::kokkos::engine::detail {

/** Engine-owned PRNG traversal for exact ephemeral reset weight slices. */
[[nodiscard]] std::vector<contracts::optimizer_reset::SliceMaterial>
materialize_neuron_reset_slices(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    std::span<const contracts::optimizer_reset::Selection> selections);

} // namespace kamerton::kokkos::engine::detail

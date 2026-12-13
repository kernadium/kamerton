#pragma once

#include <string>
#include <vector>

#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/graph.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::engine {

/** Complete backend-owned retained inventory, without forward arithmetic. */
[[nodiscard]] std::vector<tensorpack::TensorRecord>
dump_activation_cache(const InitializedEngine &engine,
                      const GraphForwardResult &forward_result);

/** Model/workload-derived cap, never a caller-size allocation authority. */
[[nodiscard]] tensorpack::ResourceBudget activation_cache_resource_budget(
    const configuration::ModelConfiguration &model,
    const configuration::WorkloadConfiguration &workload);

/** Restores one private backward authority after producer-report admission.
 * Exact inventory, finite payload and source parameter equality are checked
 * before uploading any activation. No forward arithmetic is executed.
 */
[[nodiscard]] GraphForwardResult load_activation_cache(
    InitializedEngine &engine, const tensorpack::TensorPack &pack,
    const ParameterGenerationIdentity &generation, std::string batch_identity);

} // namespace kamerton::kokkos::engine

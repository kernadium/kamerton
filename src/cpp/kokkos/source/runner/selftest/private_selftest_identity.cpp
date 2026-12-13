#include "private_selftest.hpp"

namespace kamerton::kokkos::runner::detail {

std::vector<artifacts::SelftestResult> project_private_selftest_results(
    std::span<const PrivateSelftestResult> results) {
  return artifacts::project_selftest_results(
      results,
      [](const GraphSelftestObservations &graph) {
        return artifacts::SelftestGraphObservation{
            .activation_cache = graph.activation_cache,
            .backward = graph.backward,
            .gradients = graph.gradients,
        };
      },
      [](const OptimizerApplyObservation &apply) {
        return artifacts::SelftestOptimizerObservation{
            .optimizer_variant = apply.optimizer_variant,
            .apply_index = apply.apply_index,
            .parameters = apply.parameters,
            .state_tensorpack = apply.checkpoint.state_tensorpack_bytes,
        };
      });
}

} // namespace kamerton::kokkos::runner::detail

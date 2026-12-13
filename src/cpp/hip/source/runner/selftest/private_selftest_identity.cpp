#include "private_selftest.hpp"

#include "kamerton/tensorpack/record_inventory.hpp"

namespace kamerton::hip::runner::detail {
namespace codec = ::kamerton::tensorpack;

std::vector<artifacts::SelftestResult> project_private_selftest_results(
    std::span<const PrivateSelftestResult> results) {
  return artifacts::project_selftest_results(
      results,
      [](const GraphSelftestObservations &graph) {
        return artifacts::SelftestGraphObservation{
            .activation_cache = graph.activation_cache,
            .backward = graph.backward,
            .gradients = codec::write_tensor_pack(
                graph.gradients,
                codec::record_resource_budget(graph.gradients)),
        };
      },
      [](const OptimizerApplyObservation &apply) {
        return artifacts::SelftestOptimizerObservation{
            .optimizer_variant = apply.optimizer_variant,
            .apply_index = apply.apply_index,
            .parameters = apply.next.parameters,
            .state_tensorpack = apply.next.state_tensorpack,
        };
      });
}

} // namespace kamerton::hip::runner::detail

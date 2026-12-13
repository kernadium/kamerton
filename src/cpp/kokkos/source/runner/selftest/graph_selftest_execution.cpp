#include "graph_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <algorithm>

#include "kamerton/kokkos/engine/activation_cache.hpp"
#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/runner/selftest_execution.hpp"

namespace kamerton::kokkos::runner::detail {

PrivateGraphStep execute_private_graph(
    const configuration::AdmittedConfiguration &configuration,
    engine::InitializedEngine &owner, const artifacts::ArtifactPayload &input,
    const artifacts::ArtifactPayload &target, bool observe_cache) {
  const auto sources = read_training_sources(configuration, input, target);
  const auto &batch = input.reference().sha256();
  const auto forward = engine::forward(owner, sources.input_view(), batch);
  // Capture this original one-use forward before backward consumes it.
  auto cache = observe_cache ? engine::dump_activation_cache(owner, forward)
                             : std::vector<tensorpack::TensorRecord>{};
  auto backward =
      engine::backward(owner, forward, sources.target_view(), batch);
  return {
      .backward = std::move(backward),
      .activation_cache = std::move(cache),
  };
}

GraphSelftestObservations execute_graph_selftest(
    std::span<const std::byte> fixture_bytes,
    const contracts::protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution) {
  const auto admitted = ::kamerton::runner::admit_graph_selftest(
      fixture_bytes, selected, dependencies, execution,
      private_selftest_admission());
  auto owner = engine::load_parameters(
      admitted.configuration, admitted.parameters->bytes(),
      admitted.parameters->reference().sha256());
  auto graph = execute_private_graph(admitted.configuration, owner,
                                     *admitted.input, *admitted.target, true);
  std::vector<tensorpack::TensorRecord> backward{
      tensor_record("loss", graph.backward.loss()),
      tensor_record("input_gradient", graph.backward.input_gradient()),
  };
  return {
      .activation_cache = std::move(graph.activation_cache),
      .backward = std::move(backward),
      .gradients = engine::dump_gradients(graph.backward.gradient_registry()),
  };
}

} // namespace kamerton::kokkos::runner::detail

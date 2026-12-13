#include "optimizer_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <algorithm>
#include <tuple>

#include "../../optimizer/persistence/persistence_internal.hpp"
#include "common_selftest_execution.hpp"
#include "graph_selftest_execution.hpp"
#include "kamerton/hip/engine/state.hpp"

namespace kamerton::hip::runner::detail {
namespace {
namespace protocol = ::kamerton::contracts::protocol;
namespace artifacts = ::kamerton::artifacts;

const artifacts::ArtifactPayload &
dependency(std::span<const artifacts::ArtifactPayload> dependencies,
           const protocol::ArtifactReference &reference) {
  return private_selftest_admission().require_dependency(
      dependencies, reference, "selected optimizer fixture source is absent");
}

using ::kamerton::runner::copy_bytes;

OptimizerApplyObservation
execute_apply(const configuration::AdmittedConfiguration &configuration,
              const protocol::OptimizerSelftestSources &sources,
              const protocol::OptimizerApplyInputs &apply,
              std::span<const artifacts::ArtifactPayload> dependencies,
              std::uint64_t apply_index) {
  const auto reloaded = ::kamerton::runner::reload_optimizer_selftest_owner<
      optimizer::PayloadIdentity, engine::ParameterGenerationIdentity,
      engine::EngineStateArtifact>(
      configuration, apply, dependencies, private_selftest_admission(),
      optimizer::detail::decode_descriptor, engine::load_parameters,
      engine::load_state, [](const engine::InitializedEngine &owner) {
        return std::forward_as_tuple(
            owner.parameter_registry().fingerprint_sha256());
      });
  const auto &owner = reloaded.owner;
  const auto source_state = optimizer::load_state(
      configuration, owner.parameter_registry(),
      optimizer::OptimizerStateArtifactPayloads(
          configuration, copy_bytes(reloaded.descriptor->bytes()),
          copy_bytes(dependency(dependencies, apply.state_tensorpack).bytes()),
          copy_bytes(dependency(dependencies, apply.ledger).bytes())),
      reloaded.descriptor_identity);
  const auto &input = dependency(dependencies, sources.input);
  const auto &target = dependency(dependencies, sources.target);
  auto graph =
      observe_private_graph(configuration, owner, input, target, false);
  std::ranges::sort(graph.gradients,
                    ::kamerton::tensorpack::serialization::unsigned_utf8_less,
                    &tensorpack::TensorRecord::name);
  const AdmittedGradientSnapshot snapshot{
      .gradients = engine::load_gradient_state(
          owner.parameter_registry(),
          tensorpack::TensorPack(std::move(graph.gradients))),
      .content =
          {
              .input_sha256 = input.reference().sha256(),
              .target_sha256 = target.reference().sha256(),
              .freeze_selection_sha256 = apply.freeze_selection.sha256(),
          },
  };
  const auto freeze = admit_freeze_selection(
      dependency(dependencies, apply.freeze_selection),
      optimizer::update_cohort_count(configuration.model_configuration()));
  const auto candidate = apply_optimizer_snapshot(
      configuration, owner.parameter_registry(), snapshot,
      source_state.optimizer_state(), freeze);
  return {
      .optimizer_variant = sources.optimizer_variant,
      .apply_index = apply_index,
      .update_count = candidate.optimizer_state().cohort_ages().update_count(),
      .next = serialize_next_state(
          configuration, candidate.parameter_registry(),
          optimizer::OptimizerStateAndLedger(
              candidate.optimizer_state(),
              source_state.neuron_reset_generation_ledger())),
  };
}
} // namespace

std::vector<OptimizerApplyObservation> execute_optimizer_selftest(
    std::span<const std::byte> fixture_bytes,
    const protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const JsonValue &execution) {
  return ::kamerton::runner::execute_optimizer_selftest<
      OptimizerApplyObservation, execute_apply>(fixture_bytes, selected,
                                                dependencies, execution,
                                                private_selftest_admission());
}

} // namespace kamerton::hip::runner::detail

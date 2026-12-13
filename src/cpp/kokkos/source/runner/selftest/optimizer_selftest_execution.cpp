#include "optimizer_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <algorithm>
#include <tuple>

#include "../../optimizer/persistence/persistence_internal.hpp"
#include "graph_selftest_execution.hpp"
#include "kamerton/kokkos/engine/state.hpp"

namespace kamerton::kokkos::runner::detail {
namespace {
namespace protocol = contracts::protocol;

const artifacts::ArtifactPayload &
dependency(std::span<const artifacts::ArtifactPayload> dependencies,
           const protocol::ArtifactReference &reference) {
  return private_selftest_admission().require_dependency(
      dependencies, reference, "selected optimizer fixture source is absent");
}

OptimizerApplyObservation
execute_apply(const configuration::AdmittedConfiguration &configuration,
              const protocol::OptimizerSelftestSources &sources,
              const protocol::OptimizerApplyInputs &apply,
              std::span<const artifacts::ArtifactPayload> dependencies,
              std::uint64_t apply_index) {
  auto reloaded = ::kamerton::runner::reload_optimizer_selftest_owner<
      ::kamerton::configuration::PayloadIdentity,
      engine::ParameterGenerationIdentity, engine::EngineStateArtifact>(
      configuration, apply, dependencies, private_selftest_admission(),
      ::kamerton::configuration::decode_optimizer_state_descriptor,
      [](const configuration::AdmittedConfiguration &admitted,
         std::span<const std::byte> bytes, std::string_view sha256) {
        return engine::load_parameters(admitted, bytes, sha256);
      },
      engine::load_state,
      [&](const engine::InitializedEngine &owner) {
        return std::forward_as_tuple(
            owner.parameter_generation_identity().value(),
            configuration.model_configuration());
      });
  auto &owner = reloaded.owner;
  auto checkpoint = optimizer::load_checkpoint(
      configuration, owner.parameter_registry(), reloaded.descriptor->bytes(),
      dependency(dependencies, apply.state_tensorpack).bytes(),
      dependency(dependencies, apply.ledger).bytes(),
      reloaded.descriptor_identity);
  const auto &input = dependency(dependencies, sources.input);
  const auto &target = dependency(dependencies, sources.target);
  const auto &freeze_source = dependency(dependencies, apply.freeze_selection);
  const auto freeze =
      admit_freeze(freeze_source, configuration.model_configuration());
  const auto identity = transaction_identity(
      configuration, protocol::content_identity(input.reference()),
      protocol::content_identity(target.reference()),
      protocol::content_identity(freeze_source.reference()));
  const auto graph = execute_private_graph(configuration, owner, input, target);
  auto candidate = optimizer::apply_step(
      configuration.model_configuration(),
      optimizer::require_optimizer(configuration), owner.parameter_registry(),
      graph.backward.gradient_registry(), checkpoint.optimizer_state, freeze,
      identity);
  static_cast<void>(adopt_optimizer_candidate(owner, checkpoint.optimizer_state,
                                              std::move(candidate)));
  const auto observed_parameters = engine::dump_state(owner);
  return {
      .optimizer_variant = sources.optimizer_variant,
      .apply_index = apply_index,
      .update_count = checkpoint.optimizer_state.cohort_ages().update_count(),
      .parameters =
          {
              observed_parameters.bytes().begin(),
              observed_parameters.bytes().end(),
          },
      .checkpoint = optimizer::dump_checkpoint(
          configuration, owner.parameter_registry(), checkpoint.optimizer_state,
          checkpoint.ledger_state),
  };
}
} // namespace

std::vector<OptimizerApplyObservation> execute_optimizer_selftest(
    std::span<const std::byte> fixture_bytes,
    const protocol::ArtifactReference &selected,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::detail::JsonValue &execution) {
  return ::kamerton::runner::execute_optimizer_selftest<
      OptimizerApplyObservation, execute_apply>(fixture_bytes, selected,
                                                dependencies, execution,
                                                private_selftest_admission());
}

} // namespace kamerton::kokkos::runner::detail

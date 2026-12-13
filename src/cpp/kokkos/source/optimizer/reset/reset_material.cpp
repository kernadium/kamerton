#include "kamerton/kokkos/optimizer/reset.hpp"

#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/neuron_reset_ledger.hpp"

#include "reset_execution_internal.hpp"

namespace kamerton::kokkos::optimizer::inline reset_execution_internal {
namespace artifact = ::kamerton::optimizer::representation;
namespace {
[[nodiscard]] ProjectionIndices
projection_indices(const engine::ParameterRegistry &parameters,
                   std::uint64_t block) {
  std::optional<std::size_t> up;
  std::optional<std::size_t> gate;
  std::optional<std::size_t> down;
  for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
    const configuration::ParameterShapeDescriptor &descriptor =
        parameters.entries()[index].descriptor();
    if (!descriptor.block_ordinal().has_value() ||
        *descriptor.block_ordinal() != block) {
      continue;
    }
    using enum configuration::GraphParameterRole;
    switch (descriptor.graph_role()) {
    case block_up_projection_weight:
      up = index;
      break;
    case block_gate_projection_weight:
      gate = index;
      break;
    case block_down_projection_weight:
      down = index;
      break;
    default:
      break;
    }
  }
  if (!up.has_value() || !gate.has_value() || !down.has_value()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "reset block lacks its projection triple");
  }
  return {.up = *up, .gate = *gate, .down = *down};
}

} // namespace
[[nodiscard]] std::vector<AuthenticatedSlice>
authenticate_material(const configuration::ModelConfiguration &model,
                      const engine::ParameterRegistry &parameters,
                      const OptimizerResetMaterialRequest &expected,
                      const OptimizerResetMaterialResult &result) {
  std::vector<reset_contract::AuthenticatedSlice> authenticated;
  try {
    authenticated =
        artifact::authenticate_reset_material(model, expected, result);
  } catch (const artifact::ArtifactError &error) {
    throw OptimizerError(
        error.code() == artifact::ArtifactErrorCode::extent_unrepresentable
            ? OptimizerErrorCode::extent_unrepresentable
            : OptimizerErrorCode::invalid_reset_request,
        error.what());
  }
  std::vector<AuthenticatedSlice> decoded;
  decoded.reserve(authenticated.size());
  for (auto &slice : authenticated) {
    const ProjectionIndices indices =
        projection_indices(parameters, slice.selection.coordinate.block_number);
    decoded.push_back({
        .selection = slice.selection,
        .indices = indices,
        .up_name = parameters.entries()[indices.up].canonical_name(),
        .gate_name = parameters.entries()[indices.gate].canonical_name(),
        .down_name = parameters.entries()[indices.down].canonical_name(),
        .up = std::move(slice.up_projection_row),
        .gate = std::move(slice.gate_projection_row),
        .down = std::move(slice.down_projection_column),
    });
  }
  return decoded;
}

[[nodiscard]] reset_contract::LedgerAdvance
advance_ledger(const configuration::ModelConfiguration &model,
               const NeuronResetLedgerState &current,
               std::span<const OptimizerResetCoordinate> coordinates) {
  return artifact::advance_neuron_reset_ledger_or_throw<
      OptimizerError, OptimizerErrorCode::invalid_reset_request,
      OptimizerErrorCode::extent_unrepresentable>(model, current.ledger(),
                                                  coordinates);
}

[[nodiscard]] OptimizerResetMaterialRequest material_request(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameters,
    const NeuronResetLedgerState &ledger,
    std::vector<OptimizerResetSelection> selections) {
  std::string seed;
  try {
    seed = artifact::parameter_seed_identity(initialization.parameter_seed());
  } catch (const artifact::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         error.what());
  }
  return {
      .configuration_identity =
          std::string(reset_contract::configuration_identity),
      .configuration_sha256 = configuration.configuration_sha256(),
      .current_parameter_generation_id =
          parameters.generation_identity().value(),
      .parameter_seed_identity = std::move(seed),
      .initialization_lineage_identity_sha256 =
          ledger.ledger().initialization_event_identity_sha256,
      .selections = std::move(selections),
      .prng_semantics_id =
          ::kamerton::configuration::optimizer_reset_prng_semantics_id(),
  };
}
} // namespace kamerton::kokkos::optimizer::inline reset_execution_internal

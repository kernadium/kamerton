#include "kamerton/kokkos/optimizer/reset.hpp"

#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"

#include "reset_execution_internal.hpp"

namespace kamerton::kokkos::optimizer {
namespace {
[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration().has_value()) {
    throw OptimizerError(OptimizerErrorCode::invalid_configuration,
                         "optimizer reset requires training configuration");
  }
  return *configuration.optimizer_configuration();
}
PreparedResetMaterial prepare_reset_material(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    const NeuronResetLedgerState &ledger, const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &provider,
    const configuration::OptimizerConfiguration &optimizer) {
  const auto &model = configuration.model_configuration();
  detail::validate_state_structure(model, optimizer, parameters, state);
  const std::string source_generation =
      parameters.generation_identity().value();
  // Rule: performance-unnecessary-copy-initialization
  // Reason: Value snapshots must outlive a provider callback that can mutate
  // authorities.
  // Owner: CPP Kokkos
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  const contracts::training::OptimizerStateIdentity source_state_identity =
      state.state_identity();
  // Rule: performance-unnecessary-copy-initialization
  // Reason: Same mutation guard requires independent ledger bytes, not a
  // member alias.
  // Owner: CPP Kokkos
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  const std::string source_ledger_sha256 = ledger.sha256();

  reset_contract::LedgerAdvance advanced =
      advance_ledger(model, ledger, request.selected_coordinates());
  NeuronResetLedgerState next_ledger =
      detail::OptimizerResetCandidateBuilder::ledger(
          std::move(advanced.ledger));
  OptimizerResetMaterialRequest const expected_material =
      material_request(configuration, initialization, parameters, ledger,
                       std::move(advanced.selections));
  const OptimizerResetMaterialRequest &provider_request = expected_material;
  std::vector<AuthenticatedSlice> slices =
      authenticate_material(model, parameters, expected_material,
                            provider.materialize(provider_request));

  detail::validate_state_structure(model, optimizer, parameters, state);
  if (parameters.generation_identity().value() != source_generation ||
      state.state_identity() != source_state_identity ||
      ledger.sha256() != source_ledger_sha256) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_reset_request,
        "reset source authority changed during materialization");
  }
  return {
      .source_generation = source_generation,
      .source_state_identity = source_state_identity,
      .source_ledger_sha256 = source_ledger_sha256,
      .next_ledger = std::move(next_ledger),
      .slices = std::move(slices),
  };
}

} // namespace
OptimizerResetCandidate reset_state(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state,
    const NeuronResetLedgerState &ledger_state,
    const OptimizerResetRequest &request,
    const OptimizerResetMaterialProvider &material_provider) {
  return detail::optimizer_runtime_boundary(
      {
          .allocation_failed = "optimizer reset allocation failed",
          .extent_unrepresentable = "optimizer reset extent is unrepresentable",
      },
      [&] {
        const configuration::OptimizerConfiguration &optimizer =
            require_optimizer(configuration);
        const configuration::ModelConfiguration &model =
            configuration.model_configuration();
        auto material = prepare_reset_material(
            configuration, initialization, parameter_registry, optimizer_state,
            ledger_state, request, material_provider, optimizer);
        const auto &slices = material.slices;
        std::vector<detail::ResetSliceProgramInput> program_slices;
        program_slices.reserve(slices.size());
        for (const AuthenticatedSlice &slice : slices) {
          program_slices.push_back({
              .up_parameter_index = slice.indices.up,
              .gate_parameter_index = slice.indices.gate,
              .down_parameter_index = slice.indices.down,
              .intermediate_index =
                  slice.selection.coordinate.intermediate_index,
              .update_cohort_ordinal = slice.selection.update_cohort_ordinal,
              .up_projection_row = slice.up,
              .gate_projection_row = slice.gate,
              .down_projection_column = slice.down,
          });
        }
        detail::ResetProgramReceipt program = detail::execute_reset_program({
            .parameters = parameter_registry.entries(),
            .parameter_states = optimizer_state.parameter_states(),
            .first_beta_product =
                &optimizer_state.cohort_ages().first_beta_product(),
            .second_beta_product =
                &optimizer_state.cohort_ages().second_beta_product(),
            .cohort_count = detail::cohort_count(model),
            .slices = program_slices,
        });
        if (program.parameter_states.size() !=
            parameter_registry.entries().size()) {
          throw OptimizerError(
              OptimizerErrorCode::invalid_state,
              "reset adapter returned an incomplete candidate");
        }
        return publish_reset_candidate(
            configuration, initialization, parameter_registry, optimizer_state,
            ledger_state, request, std::move(material), std::move(program));
      });
}
} // namespace kamerton::kokkos::optimizer

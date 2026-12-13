#include "kamerton/kokkos/optimizer/reset.hpp"

#include <cstddef>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/serialization.hpp"

#include "reset_execution_internal.hpp"

namespace kamerton::kokkos::optimizer::inline reset_execution_internal {
namespace artifact = ::kamerton::optimizer::representation;
namespace wire = ::kamerton::tensorpack::serialization;
namespace {
detail::PublishedProgramState publish_program_receipt(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    detail::ResetProgramReceipt program, const std::string &post_generation) {
  const auto &model = configuration.model_configuration();
  const auto &optimizer_configuration = configuration.optimizer_configuration();
  if (!optimizer_configuration.has_value()) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_reset_request,
        "reset publication requires an admitted optimizer configuration");
  }
  return detail::publish_adamw32_program_receipt(
      {
          .model = &model,
          .optimizer = &optimizer_configuration.value(),
          .parameters = &parameters,
          .update_count = state.cohort_ages().update_count(),
          .generation_id = post_generation,
          .inventory_error_message = "reset adapter output inventory changed",
      },
      std::move(program));
}
} // namespace
OptimizerResetCandidate publish_reset_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationInput &initialization,
    const engine::ParameterRegistry &parameters, const OptimizerState &state,
    const NeuronResetLedgerState &ledger, const OptimizerResetRequest &request,
    PreparedResetMaterial material, detail::ResetProgramReceipt program) {
  const auto &model = configuration.model_configuration();
  const auto &source_generation = material.source_generation;
  const auto &source_state_identity = material.source_state_identity;
  const auto &source_ledger_sha256 = material.source_ledger_sha256;
  auto &next_ledger = material.next_ledger;
  const auto &slices = material.slices;
  const std::string post_generation =
      derive_generation(configuration, parameters, state, ledger.sha256(),
                        next_ledger.sha256(), request, slices);
  if (wire::sha256_equal(post_generation, source_generation)) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_reset_request,
        "optimizer reset did not advance parameter generation");
  }
  auto receipt = publish_program_receipt(configuration, parameters, state,
                                         std::move(program), post_generation);
  reset_contract::Event event =
      build_event(initialization, state, ledger, next_ledger, request,
                  source_generation, post_generation, slices);
  std::vector<std::byte> event_payload = artifact::encode_event(event);
  const std::string event_sha256 = wire::sha256_hex(event_payload);
  return detail::OptimizerResetCandidateBuilder::candidate(
      engine::ParameterGenerationIdentity(source_generation),
      state.cohort_ages().update_count(), source_state_identity,
      source_ledger_sha256, model, std::move(receipt.registry),
      std::move(receipt.state), std::move(next_ledger), std::move(event),
      std::move(event_payload), event_sha256);
}
} // namespace kamerton::kokkos::optimizer::inline reset_execution_internal

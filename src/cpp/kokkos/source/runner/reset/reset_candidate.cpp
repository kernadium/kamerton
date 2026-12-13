#include "reset_candidate.hpp"

#include "../../engine/neuron_reset/neuron_reset_material.hpp"

namespace kamerton::kokkos::runner::detail {
namespace {
namespace reset_contract = ::kamerton::contracts::optimizer_reset;

class EngineResetMaterialProvider final
    : public optimizer::OptimizerResetMaterialProvider {
public:
  explicit EngineResetMaterialProvider(
      const configuration::ModelConfiguration &model,
      const configuration::AuthenticatedInitializationInput
          &initialization) noexcept
      : model_(&model), initialization_(&initialization) {}

  [[nodiscard]] optimizer::OptimizerResetMaterialResult materialize(
      const optimizer::OptimizerResetMaterialRequest &request) const override {
    if (request.prng_semantics_id !=
        ::kamerton::configuration::optimizer_reset_prng_semantics_id()) {
      throw optimizer::OptimizerError(
          optimizer::OptimizerErrorCode::invalid_reset_request,
          "reset material PRNG semantics differ from the admitted law");
    }
    return {
        .request = request,
        .provider_identity =
            std::string(reset_contract::material_provider_identity),
        .seed_identity = request.parameter_seed_identity,
        .route_identity = std::string(reset_contract::material_route_identity),
        .initialization_lineage_identity_sha256 =
            request.initialization_lineage_identity_sha256,
        .slices = engine::detail::materialize_neuron_reset_slices(
            *model_, *initialization_, request.selections),
    };
  }

private:
  const configuration::ModelConfiguration *model_;
  const configuration::AuthenticatedInitializationInput *initialization_;
};

} // namespace

optimizer::OptimizerResetCandidate prepare_reset_candidate(
    const configuration::AdmittedConfiguration &configuration,
    const engine::InitializedEngine &owner,
    const optimizer::OptimizerState &state,
    const optimizer::NeuronResetLedgerState &ledger,
    const optimizer::OptimizerResetRequest &request) {
  if (configuration.model_configuration() != owner.model_configuration()) {
    throw TrainingError(TrainingErrorCode::invalid_optimizer_candidate,
                        "reset configuration model differs from live engine");
  }
  EngineResetMaterialProvider const provider(
      configuration.model_configuration(), owner.initialization_input());
  return optimizer::reset_state(configuration, owner.initialization_input(),
                                owner.parameter_registry(), state, ledger,
                                request, provider);
}

} // namespace kamerton::kokkos::runner::detail

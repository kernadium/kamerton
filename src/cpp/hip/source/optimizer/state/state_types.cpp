#include "kamerton/hip/optimizer/optimizer.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer {

OptimizerState detail::OptimizerStateAccess::adopt_generation(
    OptimizerState state, engine::ParameterGenerationIdentity generation) {
  state.parameter_generation_identity_ = std::move(generation);
  return state;
}

Q8MomentStorage::Q8MomentStorage(std::vector<std::uint8_t> moment_code,
                                 std::vector<float> moment_scale,
                                 configuration::TensorShape shape)
    : moment_code_(std::move(moment_code)),
      moment_scale_(std::move(moment_scale)), shape_(shape) {}

OptimizerParameterState::OptimizerParameterState(
    std::string canonical_name, OptimizerMomentStorage first_moment,
    OptimizerMomentStorage second_moment)
    : canonical_name_(std::move(canonical_name)),
      first_moment_(std::move(first_moment)),
      second_moment_(std::move(second_moment)) {}

UpdateCohortAgeState::UpdateCohortAgeState(
    std::vector<float> first_beta_product,
    std::vector<float> second_beta_product, std::uint64_t update_count)
    : first_beta_product_(std::move(first_beta_product)),
      second_beta_product_(std::move(second_beta_product)),
      update_count_(update_count) {}

OptimizerState::OptimizerState(
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerParameterState> parameter_states,
    UpdateCohortAgeState cohort_ages,
    engine::ParameterGenerationIdentity parameter_generation_identity,
    std::string configuration_sha256,
    configuration::OptimizerStateCompatibility compatibility)
    : optimizer_variant_(optimizer_variant),
      parameter_states_(std::move(parameter_states)),
      cohort_ages_(std::move(cohort_ages)),
      parameter_generation_identity_(std::move(parameter_generation_identity)),
      configuration_sha256_(std::move(configuration_sha256)),
      compatibility_(std::move(compatibility)) {}

namespace detail {

Q8MomentStorage OptimizerStateAccess::q8(std::vector<std::uint8_t> moment_code,
                                         std::vector<float> moment_scale,
                                         configuration::TensorShape shape) {
  return Q8MomentStorage(std::move(moment_code), std::move(moment_scale),
                         shape);
}

OptimizerParameterState
OptimizerStateAccess::parameter(std::string canonical_name,
                                OptimizerMomentStorage first_moment,
                                OptimizerMomentStorage second_moment) {
  return OptimizerParameterState(std::move(canonical_name),
                                 std::move(first_moment),
                                 std::move(second_moment));
}

UpdateCohortAgeState
OptimizerStateAccess::ages(std::vector<float> first_beta_product,
                           std::vector<float> second_beta_product,
                           std::uint64_t update_count) {
  return UpdateCohortAgeState(std::move(first_beta_product),
                              std::move(second_beta_product), update_count);
}

OptimizerState OptimizerStateAccess::state(
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerParameterState> parameter_states,
    UpdateCohortAgeState cohort_ages,
    engine::ParameterGenerationIdentity parameter_generation_identity,
    std::string configuration_sha256,
    configuration::OptimizerStateCompatibility compatibility) {
  return OptimizerState(
      optimizer_variant, std::move(parameter_states), std::move(cohort_ages),
      std::move(parameter_generation_identity), std::move(configuration_sha256),
      std::move(compatibility));
}

OptimizerStepCandidate
OptimizerStateAccess::step(engine::ParameterRegistry parameters,
                           OptimizerState state) {
  return OptimizerStepCandidate(std::move(parameters), std::move(state));
}

OptimizerState OptimizerStateAccess::bound_state(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameters,
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerParameterState> parameter_states,
    UpdateCohortAgeState cohort_ages) {
  return state(optimizer_variant, std::move(parameter_states),
               std::move(cohort_ages),
               engine::ParameterGenerationIdentity(
                   parameters.generation_identity().value()),
               configuration.configuration_sha256(),
               configuration::optimizer_state_compatibility(configuration));
}

} // namespace detail
} // namespace kamerton::hip::optimizer

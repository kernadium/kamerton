#include "device_step_internal.hpp"

#include <limits>

namespace kamerton::hip::optimizer {

inline namespace device_step_internal {

PublishedTransition publish_transition(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &source_parameters,
    const DeviceOptimizerStepCandidate &candidate,
    const std::optional<engine::ParameterGenerationIdentity> &next_generation,
    port::OptimizerDevicePort &port) {
  std::vector<std::vector<float>> parameter_values;
  std::vector<OptimizerParameterState> parameter_states;
  parameter_values.reserve(candidate.parameters.size());
  parameter_states.reserve(candidate.parameters.size());
  for (std::size_t index = 0U; index < candidate.parameters.size(); ++index) {
    parameter_values.push_back(
        download_elements<float>(port, candidate.parameters[index]));
    parameter_states.push_back(
        published_moments(port, source_parameters.entries()[index],
                          candidate.state.moments[index]));
  }
  auto next_parameters = detail::build_parameter_registry(
      source_parameters, std::move(parameter_values));
  if (next_generation.has_value()) {
    const auto fingerprint = next_parameters.fingerprint_sha256();
    next_parameters =
        engine::detail::ParameterRegistryBuilder::adopt_generation(
            std::move(next_parameters), *next_generation, fingerprint);
  }
  auto next_state = detail::OptimizerStateAccess::bound_state(
      configuration, next_parameters, candidate.state.optimizer_variant,
      std::move(parameter_states),
      detail::OptimizerStateAccess::ages(
          download_elements<float>(port, candidate.state.first_beta_product),
          download_elements<float>(port, candidate.state.second_beta_product),
          candidate.state.update_count));
  static_cast<void>(detail::validate_state(
      configuration.model_configuration(),
      detail::require_optimizer(configuration), next_parameters, next_state));
  return {
      .parameter_registry = std::move(next_parameters),
      .optimizer_state = std::move(next_state),
  };
}

} // namespace device_step_internal

OptimizerStepCandidate publish_device_sequence(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &source_parameters,
    const OptimizerState &source_state,
    const DeviceOptimizerStepCandidate &candidate,
    const engine::ParameterGenerationIdentity &next_generation,
    std::uint64_t step_count, device_port::OptimizerDevicePort &port) {
  const auto &model = configuration.model_configuration();
  const auto &optimizer = detail::require_optimizer(configuration);
  detail::validate_compatibility(configuration, source_state);
  static_cast<void>(detail::validate_state(model, optimizer, source_parameters,
                                           source_state));
  const auto before_count = source_state.cohort_ages().update_count();
  if (step_count == 0U ||
      step_count > std::numeric_limits<std::uint64_t>::max() - before_count ||
      next_generation == source_parameters.generation_identity() ||
      candidate.parameters.size() != source_parameters.entries().size() ||
      candidate.state.moments.size() != source_parameters.entries().size() ||
      candidate.state.update_count != before_count + step_count) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "device candidate does not follow its source state");
  }
  auto published = publish_transition(configuration, source_parameters,
                                      candidate, next_generation, port);
  return detail::OptimizerStateAccess::step(
      std::move(published.parameter_registry),
      std::move(published.optimizer_state));
}

OptimizerStepCandidate
publish_device_step(const configuration::AdmittedConfiguration &configuration,
                    const OptimizerStepContentIdentities &content,
                    const engine::ParameterRegistry &source_parameters,
                    const OptimizerState &source_state,
                    const OptimizerFreezeSelection &selection,
                    const DeviceOptimizerStepCandidate &candidate,
                    device_port::OptimizerDevicePort &port) {
  const auto generation = detail::derive_update_generation(
      configuration, content, source_parameters, source_state, selection);
  return publish_device_sequence(configuration, source_parameters, source_state,
                                 candidate, generation, 1U, port);
}

engine::ParameterGenerationIdentity device_update_generation(
    const configuration::AdmittedConfiguration &configuration,
    const OptimizerStepContentIdentities &content,
    const engine::ParameterGenerationIdentity &source_generation,
    std::uint64_t source_update_count,
    const OptimizerFreezeSelection &selection) {
  detail::require_incrementable_update_count(source_update_count);
  return detail::derive_update_generation(configuration, content,
                                          source_generation,
                                          source_update_count, selection);
}

} // namespace kamerton::hip::optimizer

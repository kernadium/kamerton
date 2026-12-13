#include "kamerton/hip/optimizer/state.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"

namespace kamerton::hip::optimizer {
namespace {

[[nodiscard]] OptimizerMomentStorage
fresh_moment(OptimizerMomentKind kind,
             const configuration::ParameterShapeDescriptor &descriptor,
             bool use_q8) {
  const std::size_t element_count =
      detail::native_extent(descriptor.shape().checked_element_count());
  std::vector<float> zero(element_count, 0.0F);
  if (use_q8) {
    return detail::encode_q8(kind, zero, descriptor.shape());
  }
  return dtypes::OwnedTensor<float>(std::move(zero), descriptor.shape());
}

} // namespace

OptimizerState
create_state(const configuration::AdmittedConfiguration &configuration,
             const engine::ParameterRegistry &parameter_registry) {
  return detail::run_allocation_guarded("optimizer-state creation", [&] {
    const auto &model_configuration = configuration.model_configuration();
    const auto &optimizer_configuration =
        detail::require_optimizer(configuration);
    detail::validate_registry(model_configuration, parameter_registry);
    if (optimizer_configuration.optimizer_variant() ==
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
      detail::authenticate_q8_codebooks();
    }
    std::vector<OptimizerParameterState> states;
    states.reserve(parameter_registry.entries().size());
    for (const engine::ParameterRegistryEntry &parameter :
         parameter_registry.entries()) {
      const bool use_q8 = detail::q8_eligible(
          optimizer_configuration.optimizer_variant(), parameter.descriptor());
      states.push_back(detail::OptimizerStateAccess::parameter(
          parameter.canonical_name(),
          fresh_moment(OptimizerMomentKind::first, parameter.descriptor(),
                       use_q8),
          fresh_moment(OptimizerMomentKind::second, parameter.descriptor(),
                       use_q8)));
    }
    const std::size_t count = detail::cohort_count(model_configuration);
    auto ages = detail::OptimizerStateAccess::ages(
        std::vector<float>(count, 1.0F), std::vector<float>(count, 1.0F), 0U);
    OptimizerState state = detail::OptimizerStateAccess::state(
        optimizer_configuration.optimizer_variant(), std::move(states),
        std::move(ages),
        engine::ParameterGenerationIdentity(
            parameter_registry.generation_identity().value()),
        configuration.configuration_sha256(),
        configuration::optimizer_state_compatibility(configuration));
    static_cast<void>(detail::validate_state(model_configuration,
                                             optimizer_configuration,
                                             parameter_registry, state));
    return state;
  });
}

} // namespace kamerton::hip::optimizer

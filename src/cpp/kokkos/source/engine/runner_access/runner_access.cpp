#include "runner_access.hpp"

#include <type_traits>
#include <utility>

namespace kamerton::kokkos::engine::detail {

InitializedEngine RunnerEngineAccess::retain_source(
    const configuration::AdmittedConfiguration &configuration,
    const InitializedEngine &source) {
  const auto entries = source.parameter_registry().entries();
  return InitializedEngine(
      ParameterRegistryBuilder::registry(
          std::vector<ParameterRegistryEntry>(entries.begin(), entries.end()),
          ParameterGenerationIdentity(
              source.parameter_generation_identity().value())),
      configuration, source.initialization_input_);
}

void RunnerEngineAccess::adopt(InitializedEngine &engine,
                               ParameterRegistry parameter_registry) noexcept {
  static_assert(std::is_nothrow_move_assignable_v<ParameterRegistry>);
  engine.parameter_registry_ = std::move(parameter_registry);
  engine.forward_authority_.reset();
}

void RunnerEngineAccess::discard_forward(InitializedEngine &engine) noexcept {
  engine.forward_authority_.reset();
}

} // namespace kamerton::kokkos::engine::detail

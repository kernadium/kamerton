#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/graph.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"

namespace kamerton::kokkos::optimizer {
namespace detail {
class OptimizerStepCandidateBuilder;
}

/** Engine-owned digest of authenticated phase-stable transaction inputs.
 * This semantic value contains no protocol DTO or device payload and must be
 * derived before execution rounding. It is required even by private applies.
 */
class OptimizerTransactionIdentity final {
public:
  explicit OptimizerTransactionIdentity(std::string sha256);
  [[nodiscard]] const std::string &value() const noexcept { return sha256_; }

private:
  std::string sha256_;
};

/** Validated ordered OPT-AGE-001 cohort selection.
 * Model-relative bounds are checked before the backend uploads control bytes;
 * parameter, gradient, moment and cohort-product payloads remain resident.
 */
using OptimizerFreezeSelection =
    ::kamerton::configuration::BasicFreezeSelection<
        OptimizerError, OptimizerErrorCode::invalid_freeze_selection>;

/** Complete private device-resident parameter/state candidate for one apply. */
class OptimizerStepCandidate final
    : public ::kamerton::configuration::BasicOptimizerStepCandidateBase<
          engine::ParameterRegistry, OptimizerState> {
public:
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  source_parameter_generation_identity() const & noexcept {
    return source_generation_;
  }
  [[nodiscard]] const engine::ParameterGenerationIdentity &
  source_parameter_generation_identity() const && = delete;
  [[nodiscard]] std::uint64_t source_update_count() const noexcept {
    return source_update_count_;
  }
  [[nodiscard]] const contracts::training::OptimizerStateIdentity &
  source_optimizer_state_identity() const & noexcept {
    return source_optimizer_state_identity_;
  }
  [[nodiscard]] const contracts::training::OptimizerStateIdentity &
  source_optimizer_state_identity() const && = delete;

  [[nodiscard]] std::tuple<engine::ParameterRegistry, OptimizerState>
  release() && noexcept {
    return {std::move(*this).take_parameter_registry(),
            std::move(*this).take_optimizer_state()};
  }

private:
  friend class detail::OptimizerStepCandidateBuilder;
  OptimizerStepCandidate(engine::ParameterGenerationIdentity source_generation,
                         std::uint64_t source_update_count,
                         contracts::training::OptimizerStateIdentity
                             source_optimizer_state_identity,
                         engine::ParameterRegistry parameter_registry,
                         OptimizerState optimizer_state);

  engine::ParameterGenerationIdentity source_generation_;
  std::uint64_t source_update_count_;
  contracts::training::OptimizerStateIdentity source_optimizer_state_identity_;
};

/** Builds and validates one complete private resident candidate. */
[[nodiscard]] OptimizerStepCandidate
apply_step(const configuration::ModelConfiguration &model_configuration,
           const configuration::OptimizerConfiguration &optimizer_configuration,
           const engine::ParameterRegistry &parameter_registry,
           const engine::GradientRegistry &gradient_registry,
           const OptimizerState &optimizer_state,
           const OptimizerFreezeSelection &freeze_selection,
           const OptimizerTransactionIdentity &transaction_identity);

} // namespace kamerton::kokkos::optimizer

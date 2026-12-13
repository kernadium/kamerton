#include "kamerton/contracts/training_transaction.hpp"

#include <limits>
#include <memory>
#include <utility>

namespace kamerton::contracts::training {

struct OptimizerStateIdentity::Authority final {};

OptimizerStateIdentity::OptimizerStateIdentity(
    std::shared_ptr<const Authority> authority)
    : authority_(std::move(authority)) {}

OptimizerStateIdentity OptimizerStateIdentity::fresh() {
  return OptimizerStateIdentity(std::make_shared<const Authority>());
}

ValidationResult validate_live_state(const LiveStateReceipt &live) noexcept {
  return live.optimizer_generation == live.parameter_generation
             ? ValidationResult::valid
             : ValidationResult::live_optimizer_generation_mismatch;
}

ValidationResult
validate_gradient_source(const LiveStateReceipt &live,
                         const GradientReceipt &gradient) noexcept {
  const ValidationResult live_validation = validate_live_state(live);
  if (live_validation != ValidationResult::valid) {
    return live_validation;
  }
  if (gradient.parameter_generation != live.parameter_generation) {
    return ValidationResult::stale_source_receipt;
  }
  return ValidationResult::valid;
}

ValidationResult validate_optimizer_candidate(
    const LiveStateReceipt &live,
    const OptimizerCandidateReceipt &candidate) noexcept {
  const ValidationResult live_validation = validate_live_state(live);
  if (live_validation != ValidationResult::valid) {
    return live_validation;
  }
  if (candidate.source_parameter_generation != live.parameter_generation ||
      candidate.source_update_count != live.optimizer_update_count ||
      candidate.source_optimizer_state_identity !=
          live.optimizer_state_identity) {
    return ValidationResult::stale_source_receipt;
  }
  if (candidate.result_parameter_generation !=
          candidate.result_optimizer_generation ||
      candidate.optimizer_variant != live.optimizer_variant ||
      candidate.result_optimizer_state_identity ==
          candidate.source_optimizer_state_identity ||
      candidate.source_update_count ==
          std::numeric_limits<std::uint64_t>::max() ||
      candidate.result_update_count != candidate.source_update_count + 1U) {
    return ValidationResult::invalid_transition_receipt;
  }
  return ValidationResult::valid;
}

} // namespace kamerton::contracts::training

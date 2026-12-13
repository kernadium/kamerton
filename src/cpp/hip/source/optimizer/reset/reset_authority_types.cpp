#include "kamerton/hip/optimizer/reset.hpp"

#include <optional>
#include <string>
#include <utility>

#include "reset_internal.hpp"
namespace kamerton::hip::optimizer {

OptimizerResetAuthorityValues::OptimizerResetAuthorityValues(
    std::string configuration_identity, std::string configuration_sha256,
    std::string current_parameter_generation_id,
    std::string parameter_seed_identity, std::string generation_ledger_sha256,
    std::string initialization_event_identity_sha256,
    std::string action_identity_sha256,
    std::optional<std::string> policy_identity_sha256,
    std::string prng_semantics_id)
    : configuration_identity_(std::move(configuration_identity)),
      configuration_sha256_(std::move(configuration_sha256)),
      current_parameter_generation_id_(
          std::move(current_parameter_generation_id)),
      parameter_seed_identity_(std::move(parameter_seed_identity)),
      generation_ledger_sha256_(std::move(generation_ledger_sha256)),
      initialization_event_identity_sha256_(
          std::move(initialization_event_identity_sha256)),
      action_identity_sha256_(std::move(action_identity_sha256)),
      policy_identity_sha256_(std::move(policy_identity_sha256)),
      prng_semantics_id_(std::move(prng_semantics_id)) {}

const std::string &
OptimizerResetAuthorityValues::configuration_identity() const noexcept {
  return configuration_identity_;
}
const std::string &
OptimizerResetAuthorityValues::configuration_sha256() const noexcept {
  return configuration_sha256_;
}
const std::string &
OptimizerResetAuthorityValues::current_parameter_generation_id()
    const noexcept {
  return current_parameter_generation_id_;
}
const std::string &
OptimizerResetAuthorityValues::parameter_seed_identity() const noexcept {
  return parameter_seed_identity_;
}
const std::string &
OptimizerResetAuthorityValues::generation_ledger_sha256() const noexcept {
  return generation_ledger_sha256_;
}
const std::string &
OptimizerResetAuthorityValues::initialization_event_identity_sha256()
    const noexcept {
  return initialization_event_identity_sha256_;
}
const std::string &
OptimizerResetAuthorityValues::action_identity_sha256() const noexcept {
  return action_identity_sha256_;
}
const std::optional<std::string> &
OptimizerResetAuthorityValues::policy_identity_sha256() const noexcept {
  return policy_identity_sha256_;
}
const std::string &
OptimizerResetAuthorityValues::prng_semantics_id() const noexcept {
  return prng_semantics_id_;
}

} // namespace kamerton::hip::optimizer

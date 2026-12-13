#include "kamerton/hip/optimizer/reset.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "reset_internal.hpp"
namespace kamerton::hip::optimizer {

OptimizerResetRequest::OptimizerResetRequest(
    std::vector<OptimizerResetCoordinate> selected_coordinates,
    std::vector<std::byte> generation_ledger_payload,
    OptimizerResetAuthorityValues authorities)
    : selected_coordinates_(std::move(selected_coordinates)),
      generation_ledger_payload_(std::move(generation_ledger_payload)),
      authorities_(std::move(authorities)) {}

OptimizerResetEventSlice::OptimizerResetEventSlice(
    OptimizerResetSelection selection, std::string up_projection_row_sha256,
    std::string gate_projection_row_sha256,
    std::string down_projection_column_sha256)
    : selection_(selection),
      up_projection_row_sha256_(std::move(up_projection_row_sha256)),
      gate_projection_row_sha256_(std::move(gate_projection_row_sha256)),
      down_projection_column_sha256_(std::move(down_projection_column_sha256)) {
}

const OptimizerResetSelection &
OptimizerResetEventSlice::selection() const noexcept {
  return selection_;
}
const std::string &
OptimizerResetEventSlice::up_projection_row_sha256() const noexcept {
  return up_projection_row_sha256_;
}
const std::string &
OptimizerResetEventSlice::gate_projection_row_sha256() const noexcept {
  return gate_projection_row_sha256_;
}
const std::string &
OptimizerResetEventSlice::down_projection_column_sha256() const noexcept {
  return down_projection_column_sha256_;
}

OptimizerResetEvent::OptimizerResetEvent(
    std::string action_identity_sha256,
    std::string initialization_event_identity_sha256,
    std::optional<std::string> policy_identity_sha256,
    std::string parameter_seed,
    configuration::OptimizerVariant optimizer_variant,
    std::vector<OptimizerResetEventSlice> selected_slices,
    engine::ParameterGenerationIdentity pre_parameter_generation,
    engine::ParameterGenerationIdentity post_parameter_generation,
    std::string pre_generation_ledger_sha256,
    std::string post_generation_ledger_sha256)
    : action_identity_sha256_(std::move(action_identity_sha256)),
      initialization_event_identity_sha256_(
          std::move(initialization_event_identity_sha256)),
      policy_identity_sha256_(std::move(policy_identity_sha256)),
      parameter_seed_(std::move(parameter_seed)),
      optimizer_variant_(optimizer_variant),
      selected_slices_(std::move(selected_slices)),
      pre_parameter_generation_(std::move(pre_parameter_generation)),
      post_parameter_generation_(std::move(post_parameter_generation)),
      pre_generation_ledger_sha256_(std::move(pre_generation_ledger_sha256)),
      post_generation_ledger_sha256_(std::move(post_generation_ledger_sha256)) {
}

const std::string &
OptimizerResetEvent::action_identity_sha256() const noexcept {
  return action_identity_sha256_;
}
const std::string &
OptimizerResetEvent::initialization_event_identity_sha256() const noexcept {
  return initialization_event_identity_sha256_;
}
const std::optional<std::string> &
OptimizerResetEvent::policy_identity_sha256() const noexcept {
  return policy_identity_sha256_;
}
const std::string &OptimizerResetEvent::parameter_seed() const noexcept {
  return parameter_seed_;
}
configuration::OptimizerVariant
OptimizerResetEvent::optimizer_variant() const noexcept {
  return optimizer_variant_;
}
std::span<const OptimizerResetEventSlice>
OptimizerResetEvent::selected_slices() const noexcept {
  return selected_slices_;
}
const engine::ParameterGenerationIdentity &
OptimizerResetEvent::pre_parameter_generation() const noexcept {
  return pre_parameter_generation_;
}
const engine::ParameterGenerationIdentity &
OptimizerResetEvent::post_parameter_generation() const noexcept {
  return post_parameter_generation_;
}
const std::string &
OptimizerResetEvent::pre_generation_ledger_sha256() const noexcept {
  return pre_generation_ledger_sha256_;
}
const std::string &
OptimizerResetEvent::post_generation_ledger_sha256() const noexcept {
  return post_generation_ledger_sha256_;
}

OptimizerResetCandidate::OptimizerResetCandidate(
    engine::ParameterRegistry parameter_registry,
    OptimizerStateAndLedger state_and_ledger,
    std::vector<std::byte> generation_ledger_payload,
    std::string generation_ledger_sha256, OptimizerResetEvent event,
    std::vector<std::byte> event_payload, std::string event_sha256)
    : parameter_registry_(std::move(parameter_registry)),
      state_and_ledger_(std::move(state_and_ledger)),
      generation_ledger_payload_(std::move(generation_ledger_payload)),
      generation_ledger_sha256_(std::move(generation_ledger_sha256)),
      event_(std::move(event)), event_payload_(std::move(event_payload)),
      event_sha256_(std::move(event_sha256)) {}

const engine::ParameterRegistry &
OptimizerResetCandidate::parameter_registry() const noexcept {
  return parameter_registry_;
}
const OptimizerStateAndLedger &
OptimizerResetCandidate::state_and_ledger() const noexcept {
  return state_and_ledger_;
}
const OptimizerState &
OptimizerResetCandidate::optimizer_state() const noexcept {
  return state_and_ledger_.optimizer_state();
}
std::span<const std::byte>
OptimizerResetCandidate::generation_ledger_payload() const noexcept {
  return generation_ledger_payload_;
}
const std::string &
OptimizerResetCandidate::generation_ledger_sha256() const noexcept {
  return generation_ledger_sha256_;
}
const OptimizerResetEvent &OptimizerResetCandidate::event() const noexcept {
  return event_;
}
std::span<const std::byte>
OptimizerResetCandidate::event_payload() const noexcept {
  return event_payload_;
}
const std::string &OptimizerResetCandidate::event_sha256() const noexcept {
  return event_sha256_;
}

namespace detail {

OptimizerResetEventSlice
OptimizerResetAccess::event_slice(OptimizerResetSelection selection,
                                  std::string up_projection_row_sha256,
                                  std::string gate_projection_row_sha256,
                                  std::string down_projection_column_sha256) {
  return OptimizerResetEventSlice(selection,
                                  std::move(up_projection_row_sha256),
                                  std::move(gate_projection_row_sha256),
                                  std::move(down_projection_column_sha256));
}

OptimizerResetEvent OptimizerResetAccess::event(
    ResetEventAuthorities authorities,
    std::vector<OptimizerResetEventSlice> selected_slices) {
  return OptimizerResetEvent(
      std::move(authorities.action_identity_sha256),
      std::move(authorities.initialization_event_identity_sha256),
      std::move(authorities.policy_identity_sha256),
      std::move(authorities.parameter_seed), authorities.optimizer_variant,
      std::move(selected_slices),
      std::move(authorities.pre_parameter_generation),
      std::move(authorities.post_parameter_generation),
      std::move(authorities.pre_generation_ledger_sha256),
      std::move(authorities.post_generation_ledger_sha256));
}

OptimizerResetCandidate OptimizerResetAccess::candidate(
    engine::ParameterRegistry parameter_registry,
    OptimizerStateAndLedger state_and_ledger,
    std::vector<std::byte> generation_ledger_payload,
    std::string generation_ledger_sha256, OptimizerResetEvent event,
    std::vector<std::byte> event_payload, std::string event_sha256) {
  return OptimizerResetCandidate(
      std::move(parameter_registry), std::move(state_and_ledger),
      std::move(generation_ledger_payload), std::move(generation_ledger_sha256),
      std::move(event), std::move(event_payload), std::move(event_sha256));
}

} // namespace detail
} // namespace kamerton::hip::optimizer

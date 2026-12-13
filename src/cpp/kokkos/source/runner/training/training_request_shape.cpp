#include "training_request.hpp"

#include <algorithm>
#include <array>

#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace {

[[noreturn]] void usage(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_operation_shape, message);
}

template <typename Reference>
void require_type(const Reference &reference, std::string_view contract) {
  if (reference.contract_id() != contract ||
      reference.media_type() !=
          (contract == tensor_contract ? tensor_media : "application/json")) {
    usage("training artifact format differs from its configured role");
  }
}

std::string_view input_contract(std::string_view verb, std::string_view name,
                                ::kamerton::runner::TrainInvocationMode mode) {
  const std::string_view selection_role =
      verb == "reset-neurons" ? "reset_selection" : "freeze_selection";
  if (const auto contract =
          shared_training_input_contract(name, selection_role)) {
    return *contract;
  }
  if (verb == "train" && name == protocol::train_sequence_control_role) {
    ::kamerton::runner::require_train_sequence_control_session(mode);
    return protocol::engine_protocol_contract_id;
  }
  if (verb == "train" && train_source_role(name)) {
    return tensor_contract;
  }
  if (verb == "train-step" && (name == "input" || name == "target")) {
    return tensor_contract;
  }
  if (verb == "apply-optimizer" && name == "gradient_snapshot") {
    return tensor_contract;
  }
  if (verb == "apply-optimizer" && name == "gradient_snapshot_report") {
    return protocol::engine_protocol_contract_id;
  }
  usage("training input inventory contains an unexpected role");
}

std::string_view output_contract(std::string_view verb, std::string_view name) {
  if (const auto contract = next_state_output_contract(name)) {
    return *contract;
  }
  if (verb == "reset-neurons" && name == "neuron_reset_event") {
    return protocol::engine_protocol_contract_id;
  }
  if (verb == "train-step" && (name == "output" || name == "backward_output" ||
                               name == "gradient_snapshot")) {
    return tensor_contract;
  }
  usage("training output inventory contains an unexpected role");
}

void require_base_inputs(const protocol::RunnerRequest &request) {
  constexpr std::array<std::string_view, 5U> roles{
      "parameters",
      "optimizer_state",
      "optimizer_state_tensorpack",
      "neuron_reset_ledger",
      "initialization_record",
  };
  for (const auto role : roles) {
    if (!has_input(request, role)) {
      usage("training requires every state and initialization member");
    }
  }
  if (!has_input(request, request.verb() == "reset-neurons"
                              ? "reset_selection"
                              : "freeze_selection")) {
    usage("training requires its request-local selection");
  }
  if (has_input(request, "last_reset_event") &&
      request.verb() != "apply-optimizer" &&
      !has_input(request, "parameter_state_report")) {
    usage("reset history cannot replace parameter producer authority");
  }
  if (request.verb() == "apply-optimizer" &&
      has_input(request, "parameter_state_report")) {
    usage("apply-optimizer obtains parameter authority from its gradient "
          "producer");
  }
}

void require_optimizer_workload(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration()) {
    usage("training requires an optimizer");
  }
  if (request.verb() == "reset-neurons") {
    if (configuration.workload_configuration()) {
      usage("reset-neurons requires null workload");
    }
  } else if (!configuration.workload_configuration() ||
             !workload(configuration).loss_identity()) {
    usage("training requires a workload with its selected loss");
  }
}

void require_training_outputs(const protocol::RunnerRequest &request) {
  constexpr std::array<std::string_view, 4U> outputs{
      "next_parameters",
      "next_optimizer_state",
      "next_optimizer_state_tensorpack",
      "next_neuron_reset_ledger",
  };
  for (const auto role : outputs) {
    if (!has_output(request, role)) {
      usage("training requires every next-state output");
    }
  }
  auto count = 4U;
  if (request.verb() == "train-step") {
    count = 7U;
  } else if (request.verb() == "reset-neurons") {
    count = 5U;
  }
  if (request.expected_outputs().size() != count) {
    usage("training output count differs from the selected verb");
  }
}

void require_training_verb_inputs(const protocol::RunnerRequest &request) {
  if (request.verb() == "train-step" &&
      (!has_input(request, "input") || !has_input(request, "target"))) {
    usage("train-step requires input and target");
  }
  if (request.verb() == "apply-optimizer" &&
      (!has_input(request, "gradient_snapshot") ||
       !has_input(request, "gradient_snapshot_report"))) {
    usage("apply-optimizer requires gradients and their producer");
  }
}

} // namespace
void validate_training_shape(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    ::kamerton::runner::TrainInvocationMode mode) {
  require_optimizer_workload(request, configuration);
  require_base_inputs(request);
  for (const auto &reference : request.inputs()) {
    require_type(reference,
                 input_contract(request.verb(), reference.name(), mode));
  }
  for (const auto &reference : request.expected_outputs()) {
    require_type(reference, output_contract(request.verb(), reference.name()));
  }
  require_training_outputs(request);
  require_training_verb_inputs(request);
  if (request.verb() == "train") {
    static_cast<void>(ordered_train_steps(request));
  }
}

void validate_training_request(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  validate_training_shape(request, configuration,
                          ::kamerton::runner::TrainInvocationMode::one_shot);
}

} // namespace kamerton::kokkos::runner::detail

#include "graph_request.hpp"

#include <algorithm>
#include <set>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace {

[[noreturn]] void usage(std::string_view message) {
  throw RunnerError(RunnerErrorCode::invalid_operation_shape, message);
}

void require_roles(const protocol::RunnerRequest &request,
                   const std::set<std::string_view> &inputs,
                   const std::set<std::string_view> &outputs) {
  if (request.inputs().size() != inputs.size() ||
      request.expected_outputs().size() != outputs.size()) {
    usage("graph operation has a missing or extra artifact role");
  }
  for (const auto &reference : request.inputs()) {
    if (!inputs.contains(reference.name())) {
      usage("graph input has an unexpected role");
    }
    const bool control = reference.name() == "activation_cache_report" ||
                         reference.name() == "parameter_state_report" ||
                         reference.name() == "last_reset_event";
    if (reference.contract_id() != (control
                                        ? protocol::engine_protocol_contract_id
                                        : tensor_contract) ||
        reference.media_type() !=
            (control ? "application/json" : tensor_media)) {
      usage("graph input role has the wrong contract or media type");
    }
  }
  for (const auto &declaration : request.expected_outputs()) {
    if (!outputs.contains(declaration.name()) ||
        declaration.contract_id() != tensor_contract ||
        declaration.media_type() != tensor_media) {
      usage("graph output role has the wrong name or contract");
    }
  }
}

} // namespace

const configuration::WorkloadConfiguration &
workload(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.workload_configuration()) {
    usage("graph operation requires a nonnull workload");
  }
  return *configuration.workload_configuration();
}

::kamerton::configuration::TensorShape
source_shape(const configuration::AdmittedConfiguration &configuration,
             std::string_view name) {
  return ::kamerton::artifacts::graph_source_tensor_shape(
      workload(configuration), configuration.model_configuration(), name);
}

void validate_graph_request(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration) {
  if (protocol::has_forward_sequence_inputs(request)) {
    validate_forward_sequence(request, configuration);
    return;
  }
  const bool backward =
      request.verb() == "backward" || request.verb() == "backward-from-cache";
  const bool cached = request.verb() == "backward-from-cache";
  const bool loss = has_output(request, "loss");
  if ((backward || loss) && !workload(configuration).loss_identity()) {
    usage("loss output or backward requires a configured loss");
  }
  std::set<std::string_view> inputs{"parameters"};
  std::set<std::string_view> outputs;
  if (cached) {
    inputs.insert({"activation_cache", "activation_cache_report", "target"});
  } else {
    inputs.insert("input");
    for (const auto *const role :
         {"parameter_state_report", "last_reset_event"}) {
      if (has_input(request, role)) {
        inputs.insert(role);
      }
    }
    if (backward || loss) {
      inputs.insert("target");
    }
  }
  if (backward) {
    outputs.insert({"backward_output", "gradient_snapshot"});
  } else {
    outputs.insert("output");
    if (loss) {
      outputs.insert("loss");
    }
    if (has_output(request, "activation_cache")) {
      outputs.insert("activation_cache");
    } else if (request.verb() == "dump-activations") {
      usage("dump-activations requires its explicit retained cache output");
    }
  }
  require_roles(request, inputs, outputs);
}

} // namespace kamerton::kokkos::runner::detail

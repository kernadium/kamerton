#include "training_request.hpp"

namespace kamerton::kokkos::runner::detail {

ExecutionResult
training_request(const contracts::protocol::RunnerRequest &request,
                 const configuration::AdmittedConfiguration &configuration,
                 std::span<const artifacts::ArtifactPayload> inputs) {
  validate_training_request(request, configuration);
  require_input_binding(request, inputs);
  if (request.verb() == "apply-optimizer") {
    return apply_request(request, configuration, inputs);
  }
  if (request.verb() == "train-step") {
    return train_step_request(request, configuration, inputs);
  }
  if (request.verb() == "train") {
    return train_request(request, configuration, inputs);
  }
  return reset_request(request, configuration, inputs);
}

} // namespace kamerton::kokkos::runner::detail

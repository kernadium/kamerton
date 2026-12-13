#include "kamerton/kokkos/runner/runner_error.hpp"
#include "training/training_request.hpp"

#include <utility>

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;

ExecutionResult
apply_request(const protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs) {
  const auto freeze =
      admit_freeze_with_identity(inputs, configuration.model_configuration());
  auto source = admit_training_state(configuration, inputs, &request);
  const auto &optimizer = configuration.optimizer_configuration();
  if (!source.gradients.has_value() || !optimizer.has_value()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "apply-optimizer requires admitted gradients and "
                      "optimizer configuration");
  }
  const auto before_generation = source.owner.parameter_generation_identity();
  const auto before_count =
      source.checkpoint.optimizer_state.cohort_ages().update_count();
  auto outputs = apply_and_collect_state_payloads({
      .request = &request,
      .configuration = &configuration,
      .optimizer = &optimizer.value(),
      .source = &source,
      .gradients = &source.gradients.value().registry,
      .freeze = &freeze.selection,
      .input = source.gradients.value().input,
      .target = source.gradients.value().target,
      .freeze_identity = freeze.identity,
  });
  return complete_optimizer_update_result({
      .request = &request,
      .source = &source,
      .before_generation = before_generation,
      .before_count = before_count,
      .outputs = std::move(outputs),
      .provenance = ReportProvenance(),
  });
}

} // namespace kamerton::kokkos::runner::detail

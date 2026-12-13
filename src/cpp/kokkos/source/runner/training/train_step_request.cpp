#include "kamerton/kokkos/runner/runner_error.hpp"
#include "training_request.hpp"

#include <algorithm>
#include <iterator>
#include <utility>

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;

ExecutionResult
train_step_request(const protocol::RunnerRequest &request,
                   const configuration::AdmittedConfiguration &configuration,
                   std::span<const artifacts::ArtifactPayload> inputs) {
  const auto freeze =
      admit_freeze_with_identity(inputs, configuration.model_configuration());
  auto source = admit_training_state(configuration, inputs);
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value()) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "train-step requires an admitted optimizer configuration");
  }
  const auto before_generation = source.owner.parameter_generation_identity();
  const auto before_count =
      source.checkpoint.optimizer_state.cohort_ages().update_count();
  const auto &input =
      input_payload(inputs, "input", tensor_contract, tensor_media);
  const auto &target =
      input_payload(inputs, "target", tensor_contract, tensor_media);
  const auto input_identity = protocol::content_identity(input.reference());
  const auto target_identity = protocol::content_identity(target.reference());
  const auto sources = read_training_sources(configuration, input, target);
  const auto forward = engine::forward(source.owner, sources.input_view(),
                                       input.reference().sha256());
  const auto backward = engine::backward(
      source.owner, forward, sources.target_view(), input.reference().sha256());
  auto graph_outputs = backward_payloads(request, backward);
  graph_outputs.emplace_back(
      output_declaration(request, "output", tensor_contract, tensor_media),
      tensor_bytes("output", forward.output()));
  const auto &gradient = input_payload(graph_outputs, "gradient_snapshot",
                                       tensor_contract, tensor_media);
  ReportProvenance provenance;
  append_backward_gradient_snapshot(provenance,
                                    {
                                        .request = &request,
                                        .owner = &source.owner,
                                        .payload = &gradient,
                                        .input = input_identity,
                                        .target = target_identity,
                                        .generation = before_generation,
                                        .producer = producer_identity(),
                                    });
  auto state_outputs = apply_and_collect_state_payloads({
      .request = &request,
      .configuration = &configuration,
      .optimizer = &optimizer.value(),
      .source = &source,
      .gradients = &backward.gradient_registry(),
      .freeze = &freeze.selection,
      .input = input_identity,
      .target = target_identity,
      .freeze_identity = freeze.identity,
  });
  std::ranges::move(state_outputs, std::back_inserter(graph_outputs));
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    const auto found =
        std::ranges::find_if(graph_outputs, [&](const auto &payload) {
          return payload.reference().name() == declaration.name();
        });
    outputs.push_back(std::move(*found));
  }
  return complete_optimizer_update_result({
      .request = &request,
      .source = &source,
      .before_generation = before_generation,
      .before_count = before_count,
      .outputs = std::move(outputs),
      .provenance = std::move(provenance),
  });
}

} // namespace kamerton::kokkos::runner::detail

#include "graph_request.hpp"

#include <type_traits>
#include <utility>

#include "../../engine/compute/compute_tensor.hpp"
#include "kamerton/contracts/protocol/forward_sequence.hpp"
#include "kamerton/kokkos/backend/mean_squared_error_forward.hpp"
#include "kamerton/kokkos/engine/activation_cache.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace {

template <backend::DeviceComputeElement Element>
std::vector<std::byte>
typed_forward_loss(const backend::BasicDeviceTensorView<Element> &prediction,
                   const engine::GraphTarget &target) {
  return std::visit(
      [&](const auto &view) {
        using View = std::remove_cvref_t<decltype(view)>;
        if constexpr (std::is_same_v<View, backend::DeviceTensorView>) {
          const auto storage = engine::detail::compute_storage<Element>(view);
          const auto compute = engine::detail::compute_view(view, storage);
          const auto result =
              backend::device_mean_squared_error_forward(prediction, compute);
          return tensor_bytes(
              "loss", engine::detail::canonical_view(
                          result.outputs().loss, result.outputs().loss_shape));
        } else {
          const auto result =
              backend::device_softmax_cross_entropy_forward(prediction, view);
          return tensor_bytes(
              "loss", engine::detail::canonical_view(
                          result.outputs().loss, result.outputs().loss_shape));
        }
      },
      target);
}

std::vector<std::byte>
forward_loss_bytes(const engine::GraphOutputView &prediction,
                   const engine::GraphTarget &target) {
  return std::visit(
      [&](const auto &view) { return typed_forward_loss(view, target); },
      prediction);
}

engine::InitializedEngine load_admitted_graph_owner(
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs) {
  const auto &parameters =
      input_payload(inputs, "parameters", tensor_contract, tensor_media);
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  static_cast<void>(admit_parameter_producer(inputs, owner));
  return owner;
}

ExecutionResult
forward_request(const protocol::RunnerRequest &request,
                const configuration::AdmittedConfiguration &configuration,
                std::span<const artifacts::ArtifactPayload> inputs) {
  const bool cache = has_output(request, "activation_cache");
  const bool loss = has_output(request, "loss");
  auto producer = cache ? producer_identity() : JsonValue{.storage = nullptr};
  const auto sources = read_graph_sources(configuration, inputs, true, loss);
  auto owner = load_admitted_graph_owner(configuration, inputs);
  const auto &input =
      input_payload(inputs, "input", tensor_contract, tensor_media);
  const auto computed =
      engine::forward(owner, sources.input_view(), input.reference().sha256());
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "output") {
      outputs.emplace_back(declaration,
                           tensor_bytes("output", computed.output()));
    } else if (declaration.name() == "loss") {
      outputs.emplace_back(
          declaration,
          forward_loss_bytes(computed.output(), sources.target_view()));
    } else {
      const auto records = engine::dump_activation_cache(owner, computed);
      outputs.emplace_back(
          declaration,
          tensorpack::write_tensor_pack(
              records,
              ::kamerton::tensorpack::record_resource_budget(records)));
    }
  }
  ReportProvenance provenance;
  if (cache) {
    const auto &payload = input_payload(outputs, "activation_cache",
                                        tensor_contract, tensor_media);
    provenance.snapshots.push_back(phase_snapshot(
        request, owner, payload,
        {
            .input = protocol::content_identity(input.reference()),
            .target = std::nullopt,
            .generation = owner.parameter_generation_identity(),
            .producer_verb = request.verb(),
            .producer = std::move(producer),
        },
        SnapshotPhase::forward_cache));
  }
  return completed_result(request, std::move(outputs), std::move(provenance));
}

ExecutionResult
backward_request(const protocol::RunnerRequest &request,
                 const configuration::AdmittedConfiguration &configuration,
                 std::span<const artifacts::ArtifactPayload> inputs) {
  auto producer = producer_identity();
  const auto sources = read_graph_sources(configuration, inputs, true, true);
  auto owner = load_admitted_graph_owner(configuration, inputs);
  const auto &input =
      input_payload(inputs, "input", tensor_contract, tensor_media);
  const auto &target =
      input_payload(inputs, "target", tensor_contract, tensor_media);
  const auto forward =
      engine::forward(owner, sources.input_view(), input.reference().sha256());
  return finish_backward_request({
      .request = &request,
      .owner = &owner,
      .forward = &forward,
      .sources = &sources,
      .input = protocol::content_identity(input.reference()),
      .target = protocol::content_identity(target.reference()),
      .producer = std::move(producer),
  });
}

} // namespace

ExecutionResult finish_backward_request(BackwardCompletionContext context) {
  const auto computed =
      engine::backward(*context.owner, *context.forward,
                       context.sources->target_view(), context.input.sha256);
  auto outputs = backward_payloads(*context.request, computed);
  const auto &payload = input_payload(outputs, "gradient_snapshot",
                                      tensor_contract, tensor_media);
  ReportProvenance provenance;
  append_backward_gradient_snapshot(
      provenance,
      {
          .request = context.request,
          .owner = context.owner,
          .payload = &payload,
          .input = std::move(context.input),
          .target = std::move(context.target),
          .generation = context.owner->parameter_generation_identity(),
          .producer = std::move(context.producer),
      });
  return completed_result(*context.request, std::move(outputs),
                          std::move(provenance));
}

ExecutionResult
graph_request(const protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs) {
  if (protocol::has_forward_sequence_inputs(request)) {
    return forward_sequence_request(request, configuration, inputs);
  }
  validate_graph_request(request, configuration);
  require_input_binding(request, inputs);
  if (request.verb() == "backward-from-cache") {
    return cached_backward_request(request, configuration, inputs);
  }
  if (request.verb() == "backward") {
    return backward_request(request, configuration, inputs);
  }
  return forward_request(request, configuration, inputs);
}

} // namespace kamerton::kokkos::runner::detail

#include "graph_request.hpp"

#include <array>
#include <utility>

#include "kamerton/kokkos/engine/activation_cache.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;
namespace {

engine::GraphForwardResult
restore_report_cache(const protocol::RunnerRequest &request,
                     const configuration::AdmittedConfiguration &configuration,
                     std::span<const artifacts::ArtifactPayload> inputs,
                     engine::InitializedEngine &owner,
                     protocol::ContentIdentity &input_identity) {
  // Preserve refusal order: verify activation_cache presence and format before
  // reading activation_cache_report.
  static_cast<void>(
      input_payload(inputs, "activation_cache", tensor_contract, tensor_media));
  const auto &report_payload =
      input_payload(inputs, "activation_cache_report",
                    protocol::engine_protocol_contract_id, "application/json");
  constexpr std::array verbs{
      std::string_view{"forward"},
      std::string_view{"dump-activations"},
  };
  const auto document = read_successful_report(report_payload, verbs);
  const auto &report = wire::require_object(document, "cache producer");
  const auto [parameters, verified_payload] =
      require_phase_snapshot_inputs(inputs, report, "activation_cache");
  const auto pack = tensorpack::read_tensor_pack(
      verified_payload->bytes(), verified_payload->reference().sha256(),
      engine::activation_cache_resource_budget(
          configuration.model_configuration(), workload(configuration)));
  const auto &snapshot = report_snapshot(report, "activation_cache");
  input_identity = original_cache_input_identity(report, snapshot);
  const auto generation = admit_phase_snapshot_and_reload_parameters(
      owner,
      {
          .request = &request,
          .payload = verified_payload,
          .parameters = parameters,
          .snapshot = &snapshot,
          .report = &report,
          .input = input_identity,
          .target = std::nullopt,
          .phase = SnapshotPhase::forward_cache,
          .mismatch_message = "cache snapshot verb differs from its report",
      });
  return engine::load_activation_cache(owner, pack, generation,
                                       input_identity.sha256);
}

} // namespace

ExecutionResult cached_backward_request(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const artifacts::ArtifactPayload> inputs) {
  auto producer = producer_identity();
  const auto sources = read_graph_sources(configuration, inputs, false, true);
  const auto &parameters =
      input_payload(inputs, "parameters", tensor_contract, tensor_media);
  auto owner = engine::load_parameters(configuration, parameters.bytes(),
                                       parameters.reference().sha256());
  protocol::ContentIdentity input_identity;
  const auto forward = restore_report_cache(request, configuration, inputs,
                                            owner, input_identity);
  const auto &target =
      input_payload(inputs, "target", tensor_contract, tensor_media);
  return finish_backward_request({
      .request = &request,
      .owner = &owner,
      .forward = &forward,
      .sources = &sources,
      .input = std::move(input_identity),
      .target = protocol::content_identity(target.reference()),
      .producer = std::move(producer),
  });
}

} // namespace kamerton::kokkos::runner::detail

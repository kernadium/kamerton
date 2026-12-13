#include "../training/training_request.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "kamerton/kokkos/runner/runner_error.hpp"
#include "reset_candidate.hpp"

namespace kamerton::kokkos::runner::detail {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;
namespace {

optimizer::OptimizerResetRequest
reset_selection(const artifacts::ArtifactPayload &payload,
                const configuration::ModelConfiguration &model) {
  const auto document = canonical_control(payload);
  const auto &object = wire::require_object(document, "reset_selection");
  constexpr std::array fields{std::string_view{"selected_coordinates"}};
  wire::require_exact_fields(object, fields, "reset_selection");
  constexpr std::array coordinate_fields{
      std::string_view{"block_number"},
      std::string_view{"intermediate_index"},
  };
  std::vector<optimizer::OptimizerResetCoordinate> coordinates;
  for (const auto &value : wire::require_array(
           wire::required(object, fields.front(), "reset_selection"),
           "coordinates")) {
    const auto &entry = wire::require_object(value, "reset coordinate");
    wire::require_exact_fields(entry, coordinate_fields, "reset coordinate");
    const optimizer::OptimizerResetCoordinate coordinate{
        .block_number = report_count(
            wire::required(entry, coordinate_fields[0U], "coordinate")),
        .intermediate_index = report_count(
            wire::required(entry, coordinate_fields[1U], "coordinate")),
    };
    if (std::cmp_greater_equal(coordinate.block_number, model.block_count()) ||
        std::cmp_greater_equal(coordinate.intermediate_index,
                               model.intermediate_width()) ||
        (!coordinates.empty() && !(coordinates.back() < coordinate))) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "reset coordinates must be bounded sorted unique");
    }
    coordinates.push_back(coordinate);
  }
  if (coordinates.empty()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "reset selection must be nonempty");
  }
  return optimizer::OptimizerResetRequest(std::move(coordinates),
                                          payload.reference().sha256());
}

} // namespace

ExecutionResult
reset_request(const protocol::RunnerRequest &request,
              const configuration::AdmittedConfiguration &configuration,
              std::span<const artifacts::ArtifactPayload> inputs) {
  const auto selection = reset_selection(
      input_payload(inputs, "reset_selection",
                    protocol::engine_protocol_contract_id, "application/json"),
      configuration.model_configuration());
  auto source = admit_training_state(configuration, inputs);
  auto candidate = prepare_reset_candidate(
      configuration, source.owner, source.checkpoint.optimizer_state,
      source.checkpoint.ledger_state, selection);
  std::vector<std::byte> event(candidate.event_payload().begin(),
                               candidate.event_payload().end());
  static_cast<void>(adopt_optimizer_reset_candidate(
      source.owner, source.checkpoint.optimizer_state,
      source.checkpoint.ledger_state, std::move(candidate)));
  auto state = next_state_payloads(request, configuration, source.owner,
                                   source.checkpoint.optimizer_state,
                                   source.checkpoint.ledger_state);
  std::vector<artifacts::ArtifactPayload> outputs;
  for (const auto &declaration : request.expected_outputs()) {
    if (declaration.name() == "neuron_reset_event") {
      outputs.emplace_back(declaration, std::exchange(event, {}));
    } else {
      const auto found = std::ranges::find_if(state, [&](const auto &payload) {
        return payload.reference().name() == declaration.name();
      });
      outputs.push_back(std::move(*found));
    }
  }
  ReportProvenance provenance;
  provenance.source_state_configuration_sha256.storage =
      source.checkpoint.source_configuration_sha256;
  return completed_result(request, std::move(outputs), std::move(provenance));
}

} // namespace kamerton::kokkos::runner::detail

#include "private_capabilities.hpp"

#include <algorithm>
#include <array>

#include "../../engine/graph/resident_prediction_access.hpp"
#include "../graph/graph_request.hpp"
#include "../training/training_residency.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/engine/resident_prediction.hpp"
#include "resident_probe_control.hpp"

namespace kamerton::kokkos::runner::detail {
namespace wire = contracts::protocol::detail;
namespace protocol = contracts::protocol;
namespace {

void execute_probe(const JsonValue &execution) {
  // Derived tiny support probe, not a numerical golden or benchmark workload.
  constexpr std::string_view source =
      R"({"contract_id":"kamerton:configuration:1.0","execution_configuration":{},"model_configuration":{"block_count":1,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":1,"rms_epsilon":0.25},"optimizer_configuration":null,"workload_configuration":{"batch_size":1,"loss_identity":null}})";
  auto document = wire::parse_protocol_json(std::as_bytes(std::span(source)));
  auto &object = std::get<JsonObject>(document.storage);
  const auto field = std::ranges::find(object.names, "execution_configuration");
  object.values.at(static_cast<std::size_t>(field - object.names.begin())) =
      wire::parse_protocol_json(wire::canonicalize_protocol_json(execution));
  const auto bytes = wire::canonicalize_protocol_json(document);
  const auto admitted =
      configuration::validate_configuration(configuration::parse_configuration(
          bytes, bytes.size(), cryptography::sha256_hex(bytes)));
  constexpr std::string_view seed =
      R"({"parameter_seed":"0x0000000000000123"})";
  const auto seed_bytes = std::as_bytes(std::span(seed));
  const auto weights =
      engine::initialize(admitted, configuration::parse_initialization_input(
                                       seed_bytes, seed_bytes.size(),
                                       cryptography::sha256_hex(seed_bytes)));
  const backend::DeviceFloatStorage first("resident_capability.first", 2U);
  const backend::DeviceFloatStorage second("resident_capability.second", 2U);
  const auto host = Kokkos::create_mirror_view(first);
  host(0U) = 0.25F;
  host(1U) = -0.5F;
  Kokkos::deep_copy(first, host);
  host(0U) = -0.75F;
  host(1U) = 0.125F;
  Kokkos::deep_copy(second, host);
  const auto shape = source_shape(admitted, "input");
  const std::array inputs{float_view(first, shape), float_view(second, shape)};
  engine::ResidentPredictionOwner owner(weights, inputs.front());
  if (ResidentProbeCachedReturnControl::consume()) {
    const auto cached = owner.predict(inputs.front());
    engine::detail::ResidentPredictionAccess::inject_cached_return_once(owner,
                                                                        cached);
  }
  owner.observe_resident_forward_sequence(inputs);
}

enum class RouteAvailability : std::uint8_t {
  available,
  dtype_unavailable,
  target_unavailable,
};

RouteAvailability
availability(const JsonValue &route,
             const engine::detail::CapabilityAssessment &assessment) {
  const auto execution = wire::parse_requested_execution(route);
  if (execution.target().device_id != assessment.runtime.runtime_architecture) {
    return RouteAvailability::target_unavailable;
  }
  const bool present = execution.data_types().compute == "bf16"
                           ? assessment.runtime.bfloat16_type_present()
                           : assessment.runtime.binary32_type_present();
  return present ? RouteAvailability::available
                 : RouteAvailability::dtype_unavailable;
}

} // namespace

JsonValue observe_resident_prediction(
    const engine::detail::CapabilityAssessment &assessment,
    const ResidentSequenceProbe &probe) {
  require_capability_observation(assessment);
  const auto proposal = proposed_training_state_residency();
  JsonValue::Array admitted;
  std::vector<protocol::TrainingStateResidencyRow> rows;
  for (const auto &entry : std::get<JsonValue::Array>(proposal.storage)) {
    const auto &route =
        wire::required(wire::require_object(entry, "resident route"),
                       "resolved_execution", "resident route");
    auto status = protocol::TrainingStateResidencyStatus::not_started;
    if (availability(route, assessment) == RouteAvailability::available) {
      probe(
          route); // Any execution failure propagates; it is never not_started.
      status = protocol::TrainingStateResidencyStatus::implemented;
    }
    admitted.push_back(
        wire::parse_protocol_json(wire::canonicalize_protocol_json(route)));
    rows.push_back({
        .resolved_execution =
            wire::parse_protocol_json(wire::canonicalize_protocol_json(route)),
        .status = status,
    });
  }
  return protocol::training_state_residency_json(rows, admitted);
}

JsonValue observe_resident_prediction(
    const engine::detail::CapabilityAssessment &assessment) {
  return observe_resident_prediction(assessment, execute_probe);
}

} // namespace kamerton::kokkos::runner::detail

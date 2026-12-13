#include "kamerton/kokkos/runner/dispatch.hpp"

#include <array>
#include <string_view>

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/request_validation.hpp"
#include "registration_proposal.hpp"
#include "training/training_residency.hpp"

namespace kamerton::kokkos::runner {
namespace {
namespace protocol = ::kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace proposal = detail::registration_proposal;

[[noreturn]] void fail(RunnerErrorCode code, std::string_view message) {
  throw RunnerError(code, message);
}

void require_execution(const protocol::RequestedExecution &execution) {
  if (execution.data_types().master == "fp16" ||
      execution.data_types().compute == "fp16" ||
      execution.data_types().accumulation == "fp16" ||
      execution.data_types().storage == "fp16") {
    throw ::kamerton::configuration::TrainingRecipeDataTypeError(
        "fp16_not_in_training_recipe");
  }
  const std::array actual{
      std::string_view(execution.target().engine_id),
      std::string_view(execution.target().backend_id),
      std::string_view(execution.target().provider_id),
      std::string_view(execution.target().configuration_id),
      std::string_view(execution.target().target_id),
      std::string_view(execution.target().device_id),
      std::string_view(execution.data_types().master),
      std::string_view(execution.data_types().compute),
      std::string_view(execution.data_types().accumulation),
      std::string_view(execution.data_types().storage),
      std::string_view(execution.materialization_permission()),
  };
  if (actual != proposal::fp32_execution &&
      actual != proposal::bf16_execution) {
    fail(RunnerErrorCode::invalid_execution,
         "execution does not match the explicit inactive Kokkos proposal");
  }
}

} // namespace

protocol::detail::JsonValue detail::proposed_training_state_residency() {
  constexpr std::array fields{
      "engine_id",
      "backend_id",
      "provider_id",
      "configuration_id",
      "target_id",
      "device_id",
      "master_dtype",
      "compute_dtype",
      "accumulation_dtype",
      "storage_dtype",
      "materialization_permission",
  };
  wire::JsonValue::Array admitted_routes;
  std::vector<protocol::TrainingStateResidencyRow> rows;
  for (const auto &proposal_route :
       {proposal::fp32_execution, proposal::bf16_execution}) {
    wire::JsonObject execution;
    for (std::size_t index = 0U; index < fields.size(); ++index) {
      execution.names.emplace_back(fields[index]);
      execution.values.push_back(
          {.storage = std::string(proposal_route[index])});
    }
    wire::JsonValue route{.storage = std::move(execution)};
    require_execution(wire::parse_requested_execution(route));
    rows.push_back({
        .resolved_execution =
            wire::parse_protocol_json(wire::canonicalize_protocol_json(route)),
        .status = protocol::TrainingStateResidencyStatus::implemented,
    });
    admitted_routes.push_back(std::move(route));
  }
  return protocol::training_state_residency_json(rows, admitted_routes);
}

ProtocolCommand dispatch(const protocol::RunnerRequest &request) {
  const ProtocolCommand command =
      ::kamerton::runner::validate_request_envelope_and_artifacts(request);
  require_execution(request.requested_execution());
  ::kamerton::runner::validate_request_verb_shape(request, command);
  return command;
}

::kamerton::configuration::AdmittedConfiguration
admit_configuration(const protocol::RunnerRequest &request) {
  static_cast<void>(dispatch(request));
  const auto text = request.configuration_json();
  const auto bytes = std::as_bytes(std::span(text.data(), text.size()));
  auto admitted = ::kamerton::configuration::validate_configuration(
      ::kamerton::configuration::parse_configuration(
          bytes, bytes.size(), cryptography::sha256_hex(bytes)));
  const auto document = wire::parse_protocol_json(request.canonical_json());
  const auto &envelope = wire::require_object(document, "request");
  const auto &configuration = wire::require_object(
      wire::required(envelope, "configuration", "request"), "configuration");
  if (wire::canonicalize_protocol_json(
          wire::required(envelope, "requested_execution", "request")) !=
      wire::canonicalize_protocol_json(wire::required(
          configuration, "execution_configuration", "configuration"))) {
    fail(RunnerErrorCode::invalid_execution,
         "configuration execution differs from exact request routing");
  }
  return admitted;
}

} // namespace kamerton::kokkos::runner

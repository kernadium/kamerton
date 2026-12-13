#include "kamerton/kokkos/runner/application.hpp"

#include <optional>
#include <utility>

#include "application/application_internal.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner {
namespace protocol = contracts::protocol;
namespace wire = protocol::detail;

ExecutionResult::ExecutionResult(
    std::uint8_t exit_code, std::vector<std::byte> report,
    std::vector<artifacts::ArtifactPayload> outputs)
    : exit_code_(exit_code), report_(std::move(report)),
      outputs_(std::move(outputs)) {
  if (exit_code > 5U || report_.empty() ||
      (exit_code != 0U && !outputs_.empty())) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "engine result violates the closed outcome shape");
  }
}

void detail::append(JsonObject &object, std::string_view name,
                    JsonValue value) {
  object.names.emplace_back(name);
  object.values.push_back(std::move(value));
}

namespace {

void require_provenance_verb(const protocol::RunnerRequest &request,
                             const detail::ReportProvenance &provenance) {
  if (!wire::is_null(provenance.selftest) && request.verb() != "selftest") {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "selftest provenance cannot describe another operation");
  }
  if (request.verb() != "capabilities" &&
      (!wire::is_null(provenance.capabilities) ||
       !wire::is_null(provenance.refusal))) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "capability fields cannot describe another operation");
  }
}

void require_report_outcome(const protocol::RunnerRequest &request,
                            std::uint8_t exit, bool failed,
                            const detail::ReportProvenance &provenance) {
  if (exit > 5U || (failed && exit == 0U) ||
      (exit == 5U) != !wire::is_null(provenance.refusal)) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "failure cannot stand in for success or a capability fact");
  }
  if (!wire::is_null(provenance.capabilities) && exit != 0U) {
    throw RunnerError(
        RunnerErrorCode::invalid_operation_shape,
        "capability facts require a successful capability outcome");
  }
  if (request.verb() == "capabilities" && exit == 0U &&
      wire::is_null(provenance.capabilities)) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "capability success requires its closed facts");
  }
}

} // namespace

ExecutionResult
detail::report_result(const protocol::RunnerRequest &request,
                      std::vector<artifacts::ArtifactPayload> outputs,
                      const std::optional<ProtocolFailure> &failure,
                      ReportProvenance provenance) {
  const std::uint8_t exit = failure ? failure->exit_code : 0U;
  require_provenance_verb(request, provenance);
  require_report_outcome(request, exit, failure.has_value(), provenance);
  JsonValue error_value{.storage = nullptr};
  if (failure.has_value() && exit != 5U) {
    error_value = ::kamerton::runner::protocol_failure_error_json({
        .exit_code = exit,
        .reason_code = failure->reason_code,
        .message = failure->message,
        .reached_route = &failure->reached_route,
    });
  }
  auto report_bytes = ::kamerton::runner::serialize_engine_report({
      .request = &request,
      .outputs = outputs,
      .exit_code = exit,
      .refusal = std::move(provenance.refusal),
      .error = std::move(error_value),
      .capabilities = std::move(provenance.capabilities),
      .snapshots = std::move(provenance.snapshots),
      .train_steps = std::move(provenance.train_steps),
      .selftest = std::move(provenance.selftest),
      .update_evidence = std::move(provenance.update_evidence),
      .source_state_configuration_sha256 =
          std::move(provenance.source_state_configuration_sha256),
  });
  return ExecutionResult(exit, std::move(report_bytes), std::move(outputs));
}

} // namespace kamerton::kokkos::runner

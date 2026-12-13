#pragma once

#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/runner/application.hpp"

namespace kamerton::kokkos::runner::detail {

using contracts::protocol::detail::JsonObject;
using contracts::protocol::detail::JsonValue;

/** Declaration-only function type for ordinary configured artifact handlers. */
using ConfiguredRequestHandler =
    ExecutionResult(const contracts::protocol::RunnerRequest &request,
                    const configuration::AdmittedConfiguration &configuration,
                    std::span<const artifacts::ArtifactPayload> inputs);

void append(JsonObject &object, std::string_view name, JsonValue value);
[[nodiscard]] JsonValue producer_identity();

struct ReportProvenance final {
  JsonValue::Array snapshots;
  JsonValue::Array train_steps;
  JsonValue update_evidence{.storage = nullptr};
  JsonValue source_state_configuration_sha256{.storage = nullptr};
  JsonValue selftest{.storage = nullptr};
  JsonValue capabilities{.storage = nullptr};
  JsonValue refusal{.storage = nullptr};
};

[[nodiscard]] ExecutionResult
report_result(const contracts::protocol::RunnerRequest &request,
              std::vector<artifacts::ArtifactPayload> outputs,
              const std::optional<ProtocolFailure> &failure,
              ReportProvenance provenance);

[[nodiscard]] ExecutionResult completed_private_selftest_result(
    const contracts::protocol::RunnerRequest &request, JsonValue selftest,
    bool passed);

[[nodiscard]] ExecutionResult
completed_result(const contracts::protocol::RunnerRequest &request,
                 std::vector<artifacts::ArtifactPayload> outputs,
                 ReportProvenance provenance = {});

[[nodiscard]] ConfiguredRequestHandler initialize_request;

} // namespace kamerton::kokkos::runner::detail

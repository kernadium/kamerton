#pragma once

#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "../runner_internal.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/publication.hpp"

// Helpers shared by application.cpp, application_initialization.cpp and
// application_capabilities.cpp. The inline namespace gives them external
// linkage under names distinct from the same-named helpers of other runner
// sources, while unqualified lookup inside runner still finds them.

namespace kamerton::hip::runner::inline application_internal {

using detail::JsonObject;
using detail::JsonValue;

[[nodiscard]] std::string status(std::uint8_t exit_code);

/** Optimizer-update provenance: update_evidence plus the consumed source
 * state's producing configuration digest, both JSON null otherwise, and the
 * inline records of a successful train (empty for every other report).
 * Private selftest provenance enters only through its completed adapter and
 * stays JSON null for the ordinary, still-inactive public selftest path. */
struct StateProvenance final {
  JsonValue update_evidence{.storage = nullptr};
  JsonValue source_state_configuration_sha256{.storage = nullptr};
  JsonValue::Array train_steps;
  JsonValue selftest{.storage = nullptr};
};

/** The report members that distinguish one outcome class from another:
 * exactly one of error (exits 1-4) and refusal (exit 5) is nonnull, and
 * capabilities only on a successful capabilities report. */
struct ReportOutcome final {
  std::uint8_t exit_code = 0U;
  JsonValue error{.storage = nullptr};
  JsonValue refusal{.storage = nullptr};
  JsonValue capabilities{.storage = nullptr};
};

using ::kamerton::configuration::json_fields::append;
[[nodiscard]] ExecutionResult
report_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
              std::vector<::kamerton::artifacts::ArtifactPayload> outputs,
              ReportOutcome outcome, JsonValue::Array snapshots = {},
              StateProvenance state = {});
[[nodiscard]] ExecutionResult
result(const ::kamerton::contracts::protocol::RunnerRequest &request,
       std::vector<::kamerton::artifacts::ArtifactPayload> outputs,
       const std::optional<ProtocolFailure> &failure,
       JsonValue::Array snapshots = {}, StateProvenance state = {});
/** Compose completed private lifecycle artifacts with the ordinary writer.
 * These functions neither execute a route nor bypass its activation guard. */
[[nodiscard]] ExecutionResult completed_train_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::TrainArtifacts trained);
[[nodiscard]] ExecutionResult completed_reset_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::ResetArtifacts reset);
[[nodiscard]] ExecutionResult completed_forward_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::ForwardArtifacts computed);
[[nodiscard]] ExecutionResult completed_backward_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::BackwardArtifacts computed);
/** Private selftest projection only; never executes or activates public
 * selftest. */
[[nodiscard]] ExecutionResult completed_private_selftest_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    JsonValue selftest, bool passed);
[[nodiscard]] ExecutionResult initialize_request(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);
[[nodiscard]] ExecutionResult capabilities_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::ExecutionConfiguration &execution,
    const ProducerInvocation &invocation);

} // namespace kamerton::hip::runner::inline application_internal

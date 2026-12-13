#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

#include "kamerton/hip/runner/publication.hpp"

namespace kamerton::hip::runner {

struct ProtocolFailure final {
  std::uint8_t exit_code;
  std::string reason_code;
  std::string message;
  std::optional<std::string> reached_route;
};

/** Produces a current failure report without an artifact publication. Exits
 * above 4 are refused: an honest capability refusal is never a failure. */
[[nodiscard]] ExecutionResult
failure_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
               ProtocolFailure failure);

/** One honest capability refusal (PROTOCOL-001 capability_refusal, exit 5):
 * the registered predicate that evaluated false, its registration-owned
 * reason code, and a human explanation. */
struct CapabilityRefusal final {
  std::string reason_code;
  std::string explanation;
  std::string capability_predicate_id;
};

/** Produces the exit-5 report (status capability_refused, error null) without
 * an artifact publication. Refuses an unregistered predicate, a reason other
 * than the predicate's registration-owned reason, or an empty explanation. */
[[nodiscard]] ExecutionResult
refusal_result(const ::kamerton::contracts::protocol::RunnerRequest &request,
               const CapabilityRefusal &refusal);

/** The invocation that capability evidence names in producer_argv: the
 * request and report paths relative to the request directory. */
struct ProducerInvocation final {
  std::string request_path;
  std::string report_path;
};

/** One HIP-owned typed exception/refusal boundary for ordinary and prepared
 * operations. Success produces no report; failure returns the ordinary result
 * for the caller's existing report-last publisher. */
[[nodiscard]] std::optional<ExecutionResult> guard_request_operation(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const std::function<void()> &operation);

/** Executes the ordinary native request path on exactly authenticated inputs.
 * Publication is a separate create-once transaction over the complete result.
 * Capability evidence names the canonical in-process invocation: request.json
 * beside the request and report.json in its declared output directory.
 */
[[nodiscard]] ExecutionResult
execute_request(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);

/** The same path, naming the exact producing invocation. */
[[nodiscard]] ExecutionResult
execute_request(const ::kamerton::contracts::protocol::RunnerRequest &request,
                std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
                const ProducerInvocation &invocation);

} // namespace kamerton::hip::runner

#pragma once

#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::runner {

/** Validate request verb, protocol contract, canonical request/path fields,
 * object configuration, substitution refusal, and canonical unique input and
 * expected-output artifact declarations. Returns the matched command or throws
 * `RunnerError`. */
[[nodiscard]] ProtocolCommand validate_request_envelope_and_artifacts(
    const contracts::protocol::RunnerRequest &request);

/** Validate the closed wire operation shape for `capabilities` and `selftest`
 * commands. Throws `RunnerError(invalid_operation_shape)` on mismatch. */
void validate_request_verb_shape(
    const contracts::protocol::RunnerRequest &request, ProtocolCommand command);

} // namespace kamerton::runner

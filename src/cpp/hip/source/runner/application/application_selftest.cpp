#include "application_internal.hpp"

#include <utility>

#include "kamerton/runner/selftest.hpp"

namespace kamerton::hip::runner::inline application_internal {

ExecutionResult completed_private_selftest_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    JsonValue selftest, bool passed) {
  const auto failure = ::kamerton::runner::validate_completed_private_selftest(
      request, selftest, passed);
  StateProvenance provenance;
  provenance.selftest = std::move(selftest);
  if (!failure.has_value()) {
    return result(request, {}, std::nullopt, {}, std::move(provenance));
  }
  return result(request, {},
                ProtocolFailure{
                    .exit_code = failure->exit_code,
                    .reason_code = std::string(failure->reason_code),
                    .message = std::string(failure->message),
                    .reached_route = std::nullopt,
                },
                {}, std::move(provenance));
}

} // namespace kamerton::hip::runner::inline application_internal

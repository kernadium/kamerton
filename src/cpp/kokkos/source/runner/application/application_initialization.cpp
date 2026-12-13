#include "application_internal.hpp"

#include <span>

#include "kamerton/kokkos/runner/initialization.hpp"
#include "kamerton/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {

[[nodiscard]] ExecutionResult
initialize_request(const contracts::protocol::RunnerRequest &request,
                   const configuration::AdmittedConfiguration &configuration,
                   std::span<const artifacts::ArtifactPayload> inputs) {
  return completed_result(
      request,
      ::kamerton::runner::initialization::execute_initialization<
          configuration::parse_initialization_input>(
          request, configuration, inputs, &create_initialization_artifacts));
}

} // namespace kamerton::kokkos::runner::detail

#include "../producer/producer_report.hpp"

#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {

void validate_train_producer_steps(
    const JsonObject &provenance,
    std::span<const contracts::protocol::ArtifactReference> inputs) {
  try {
    ::kamerton::runner::validate_train_step_records(
        provenance, inputs,
        {
            .role = "report count",
            .invalid_count =
                "report count must be a canonical unsigned decimal",
        });
  } catch (const RunnerError &error) {
    throw RunnerError(RunnerErrorCode::invalid_artifact, error.what());
  }
}

} // namespace kamerton::kokkos::runner::detail

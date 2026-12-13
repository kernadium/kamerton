#include "application_internal.hpp"

#include <utility>

namespace kamerton::hip::runner::inline application_internal {

ExecutionResult completed_forward_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::ForwardArtifacts computed) {
  JsonValue::Array snapshots;
  if (computed.snapshot.has_value()) {
    snapshots.push_back(std::move(*computed.snapshot));
  }
  return result(request, std::move(computed.outputs), std::nullopt,
                std::move(snapshots));
}

ExecutionResult completed_backward_result(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    detail::BackwardArtifacts computed) {
  JsonValue::Array snapshots;
  snapshots.push_back(std::move(computed.snapshot));
  return result(request, std::move(computed.outputs), std::nullopt,
                std::move(snapshots));
}

} // namespace kamerton::hip::runner::inline application_internal

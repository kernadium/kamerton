#include "kamerton/hip/runner/publication.hpp"

#include <utility>

#include "kamerton/artifacts/error.hpp"
#include "runner_internal.hpp"

namespace kamerton::hip::runner {

ExecutionResult::ExecutionResult(
    std::uint8_t exit_code, std::vector<std::byte> report_bytes,
    std::vector<::kamerton::artifacts::ArtifactPayload> outputs)
    : exit_code_(exit_code), report_bytes_(std::move(report_bytes)),
      outputs_(std::move(outputs)) {
  if (!detail::protocol_exit_status(exit_code_).has_value() ||
      report_bytes_.empty() || (exit_code_ != 0U && !outputs_.empty())) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "execution result violates the closed outcome shape");
  }
}

::kamerton::artifacts::PublicationReceipt
publish_artifacts(const ::kamerton::artifacts::PublicationPlan &plan,
                  const ExecutionResult &result,
                  ::kamerton::artifacts::ArtifactWriter &writer) {
  if (result.exit_code() == 0U &&
      result.outputs().size() != plan.output_destinations().size()) {
    throw RunnerError(RunnerErrorCode::output_set_mismatch,
                      "successful output set is incomplete");
  }
  detail::authenticate_report(plan.request(), result);
  try {
    return ::kamerton::artifacts::publish_artifacts(
        plan, result.outputs(), result.report_bytes(), writer);
  } catch (const ::kamerton::artifacts::ArtifactError &error) {
    auto code = RunnerErrorCode::output_commit_failed;
    if (error.code() ==
        ::kamerton::artifacts::ArtifactErrorCode::invalid_artifact) {
      code = RunnerErrorCode::invalid_artifact;
    } else if (error.code() ==
               ::kamerton::artifacts::ArtifactErrorCode::output_set_mismatch) {
      code = RunnerErrorCode::output_set_mismatch;
    }
    throw RunnerError(code, error.what());
  }
}

} // namespace kamerton::hip::runner

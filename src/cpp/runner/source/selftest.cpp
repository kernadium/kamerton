#include "kamerton/runner/selftest.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace kamerton::runner {

void invalid_selftest_artifact(std::string_view reason) {
  throw RunnerError(RunnerErrorCode::invalid_artifact, reason);
}

std::optional<ProtocolFailureFields> validate_completed_private_selftest(
    const contracts::protocol::RunnerRequest &request,
    const contracts::protocol::detail::JsonValue &selftest, bool passed) {
  if (request.verb() != "selftest" ||
      contracts::protocol::detail::is_null(selftest) ||
      !request.inputs().empty() || !request.expected_outputs().empty() ||
      request.configuration_json() != "{}") {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "completed private selftest requires its closed request");
  }
  if (passed) {
    return std::nullopt;
  }
  return ProtocolFailureFields{
      .exit_code = 1U,
      .reason_code = "selftest_failed",
      .message = "At least one applicable selftest row failed "
                 "or lacks numerical evidence.",
  };
}

const artifacts::ArtifactPayload &SelftestAdmission::require_dependency(
    std::span<const artifacts::ArtifactPayload> dependencies,
    const contracts::protocol::ArtifactReference &reference,
    std::string_view missing_reason) const {
  const auto found = std::ranges::find(dependencies, reference,
                                       &artifacts::ArtifactPayload::reference);
  if (found == dependencies.end()) {
    refuse(missing_reason);
  }
  return *found;
}

void SelftestAdmission::refuse(std::string_view reason) const {
  if (invalid_artifact != nullptr) {
    invalid_artifact(reason);
  }
  throw artifacts::ArtifactError(artifacts::ArtifactErrorCode::invalid_artifact,
                                 reason);
}

std::vector<contracts::protocol::OptimizerSelftestSources>
admitted_optimizer_sources(
    const contracts::protocol::OptimizerSelftestTemplate &fixture,
    std::span<const artifacts::ArtifactPayload> dependencies,
    const SelftestAdmission &admission) {
  const auto dependency =
      [&](const contracts::protocol::ArtifactReference &reference)
      -> const artifacts::ArtifactPayload & {
    return admission.require_dependency(
        dependencies, reference, "selected optimizer fixture source is absent");
  };
  std::vector<contracts::protocol::OptimizerSelftestSources> sources;
  for (std::size_t variant = 0U; variant < 2U; ++variant) {
    const auto &manifest = dependency(fixture.case_manifests[variant]);
    auto selected = contracts::protocol::decode_optimizer_selftest_sources(
        manifest.bytes(), fixture, variant);
    for (const auto &reference :
         {selected.configuration, selected.input, selected.target}) {
      static_cast<void>(dependency(reference));
    }
    for (const auto &apply : selected.applies) {
      for (const auto &reference : {
               apply.parameters,
               apply.descriptor,
               apply.state_tensorpack,
               apply.ledger,
               apply.freeze_selection,
           }) {
        static_cast<void>(dependency(reference));
      }
    }
    sources.push_back(std::move(selected));
  }
  return sources;
}

AdmittedSelftestRows
admit_selftest_rows(const artifacts::SelftestRosterInputs &declarations,
                    const contracts::protocol::detail::JsonValue &execution,
                    const SelftestAdmission &admission) {
  if (admission.authenticate == nullptr ||
      admission.require_execution == nullptr) {
    throw artifacts::ArtifactError(
        artifacts::ArtifactErrorCode::invalid_artifact,
        "private selftest admission callback is missing");
  }
  auto digest = admission.authenticate(declarations);
  admission.require_execution(execution);
  auto rows = artifacts::selected_selftest_rows(declarations.roster, execution);
  return {
      .rows = std::move(rows),
      .roster = {declarations.roster.begin(), declarations.roster.end()},
      .roster_sha256 = std::move(digest),
  };
}

} // namespace kamerton::runner

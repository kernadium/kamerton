#include "diagnostics_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::diagnostics {
namespace {

[[nodiscard]] std::vector<DiagnosticNeuronCoordinate>
inspected_neurons(const DiagnosticInspection &inspection) {
  std::vector<DiagnosticNeuronCoordinate> available;
  for (const DiagnosticMetric &metric : inspection.metrics()) {
    const DiagnosticSubjectId &subject = metric.subject_id();
    const auto member_ordinal = subject.member_ordinal();
    if (subject.level() != DiagnosticLevel::per_neuron ||
        !member_ordinal.has_value()) {
      continue;
    }
    const DiagnosticNeuronCoordinate coordinate(subject.primary_ordinal(),
                                                *member_ordinal);
    if (available.empty() || available.back() != coordinate) {
      available.push_back(coordinate);
    }
  }
  std::ranges::sort(available);
  const auto duplicate = std::ranges::unique(available);
  available.erase(duplicate.begin(), duplicate.end());
  return available;
}

void validate_selections(
    std::span<const DiagnosticNeuronCoordinate> proposed,
    std::span<const DiagnosticNeuronCoordinate> available) {
  for (std::size_t index = 0U; index < proposed.size(); ++index) {
    const bool duplicate =
        index != 0U && proposed[index - 1U] == proposed[index];
    if (duplicate || !std::ranges::binary_search(available, proposed[index])) {
      throw DiagnosticError(
          DiagnosticErrorCode::invalid_reset_selection,
          "diagnostic reset selections must be unique inspected coordinates");
    }
  }
}

} // namespace

DiagnosticResetPlan propose_reset_plan(const DiagnosticInspection &inspection,
                                       const DiagnosticResetPolicy &policy) {
  try {
    const std::string_view policy_identity_view =
        policy.policy_identity_sha256();
    detail::require_identity(policy_identity_view, "diagnostic reset policy");
    const std::string policy_identity(policy_identity_view);
    std::vector<DiagnosticNeuronCoordinate> proposed =
        policy.select(inspection);
    const std::vector<DiagnosticNeuronCoordinate> available =
        inspected_neurons(inspection);
    if (proposed.size() > available.size()) {
      throw DiagnosticError(
          DiagnosticErrorCode::reset_selection_count_exceeded,
          "diagnostic reset policy selected more members than were inspected");
    }
    std::ranges::sort(proposed);
    validate_selections(proposed, available);
    detail::require_identity(inspection.configuration_sha256(),
                             "diagnostic reset-plan configuration");
    detail::require_identity(inspection.inspection_identity_sha256(),
                             "diagnostic reset-plan inspection");
    return detail::DiagnosticsAccess::plan(
        inspection.configuration_sha256(),
        inspection.inspection_identity_sha256(), policy_identity,
        std::move(proposed));
  } catch (const std::bad_alloc &) {
    throw DiagnosticError(DiagnosticErrorCode::allocation_failed,
                          "diagnostic allocation could not be reserved");
  }
}

} // namespace kamerton::diagnostics

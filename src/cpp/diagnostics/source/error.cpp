#include "kamerton/diagnostics/error.hpp"

#include <array>
#include <utility>

namespace kamerton::diagnostics {
namespace {

constexpr std::array<std::string_view, 22U> rule_ids{
    "diagnostics.completed_reset.input_authentication",
    "diagnostics.completed_reset.snapshot_authority",
    "diagnostics.completed_reset.snapshot_inventory",
    "diagnostics.completed_reset.snapshot_representation",
    "diagnostics.completed_reset.snapshot_payload",
    "diagnostics.completed_reset.snapshot_finite_domain",
    "diagnostics.completed_reset.ledger_domain",
    "diagnostics.completed_reset.event_action_identity",
    "diagnostics.completed_reset.event_plan_binding",
    "diagnostics.completed_reset.event_generation_binding",
    "diagnostics.completed_reset.event_slice_inventory",
    "diagnostics.completed_reset.event_slice_digest",
    "diagnostics.completed_reset.ledger_advance",
    "diagnostics.completed_reset.event_cohort_binding",
    "diagnostics.completed_reset.material_replay",
    "diagnostics.completed_reset.untouched_parameter",
    "diagnostics.completed_reset.selected_parameter_material",
    "diagnostics.completed_reset.binary32_moment_image",
    "diagnostics.completed_reset.q8_moment_replay",
    "diagnostics.completed_reset.q8_moment_image",
    "diagnostics.completed_reset.cohort_inventory",
    "diagnostics.completed_reset.cohort_values",
};

} // namespace

std::string_view identifier(CompletedResetValidationRule rule) {
  return rule_ids.at(std::to_underlying(rule));
}

DiagnosticError::DiagnosticError(CompletedResetValidationRule rule)
    : std::runtime_error(std::string(identifier(rule))),
      code_(DiagnosticErrorCode::completed_reset_validation),
      completed_reset_rule_(rule) {}

} // namespace kamerton::diagnostics

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/configuration/parameter_shape_plan.hpp"

namespace kamerton::diagnostics {

/** First failed proof obligation for completed-reset validation. */
enum class CompletedResetValidationRule : std::uint8_t {
  input_authentication,
  snapshot_authority,
  snapshot_inventory,
  snapshot_representation,
  snapshot_payload,
  snapshot_finite_domain,
  ledger_domain,
  event_action_identity,
  event_plan_binding,
  event_generation_binding,
  event_slice_inventory,
  event_slice_digest,
  ledger_advance,
  event_cohort_binding,
  material_replay,
  untouched_parameter,
  selected_parameter_material,
  binary32_moment_image,
  q8_moment_replay,
  q8_moment_image,
  cohort_inventory,
  cohort_values,
};

[[nodiscard]] std::string_view identifier(CompletedResetValidationRule rule);

enum class DiagnosticErrorCode : std::uint8_t {
  invalid_identity,
  invalid_numeric_series,
  invalid_numeric_matrix,
  invalid_optimizer_parameter_snapshot,
  engine_configuration_mismatch,
  optimizer_evidence_requires_training,
  snapshot_binding_mismatch,
  subject_roster_overflow,
  snapshot_shape_mismatch,
  parameter_extent_mismatch,
  invalid_q8_codebook,
  invalid_bias_correction,
  allocation_failed,
  reset_selection_count_exceeded,
  invalid_reset_selection,
  completed_reset_validation,
  internal_contract,
};

/** Typed refusal from a diagnostics facade operation. */
class DiagnosticError final : public std::runtime_error {
public:
  DiagnosticError(DiagnosticErrorCode code, const std::string &message)
      : std::runtime_error(message),
        code_(code == DiagnosticErrorCode::completed_reset_validation
                  ? DiagnosticErrorCode::internal_contract
                  : code) {}
  explicit DiagnosticError(CompletedResetValidationRule rule);

  [[nodiscard]] DiagnosticErrorCode code() const noexcept { return code_; }
  [[nodiscard]] std::optional<CompletedResetValidationRule>
  completed_reset_rule() const noexcept {
    return completed_reset_rule_;
  }

private:
  DiagnosticErrorCode code_;
  std::optional<CompletedResetValidationRule> completed_reset_rule_;
};

/** Non-copyable, non-movable polymorphic consumer port base. */
using DiagnosticPolymorphicPort =
    ::kamerton::configuration::PolymorphicPortBase;

} // namespace kamerton::diagnostics

#include "completed_reset_internal.hpp"

#include <new>
#include <optional>
#include <string>

namespace kamerton::diagnostics {

CompletedResetValidation validate_completed_reset(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const DiagnosticResetPlan &reset_plan,
    std::string_view expected_action_identity_sha256,
    const CompletedResetSnapshotSource &before,
    const CompletedResetSnapshotSource &after,
    const CompletedResetMaterialReplay &material_replay,
    const CompletedResetQ8Replay &q8_replay) {
  try {
    const auto parameter_plan = configuration::plan_parameter_shapes(
        configuration.model_configuration());
    std::optional<CompletedResetStateSnapshot> before_snapshot =
        before.capture_authenticated();
    if (!before_snapshot.has_value()) {
      detail::fail(CompletedResetValidationRule::snapshot_authority);
    }
    std::optional<CompletedResetStateSnapshot> after_snapshot =
        after.capture_authenticated();
    if (!after_snapshot.has_value()) {
      detail::fail(CompletedResetValidationRule::snapshot_authority);
    }
    if (!after_snapshot->last_reset_event().has_value()) {
      detail::fail(CompletedResetValidationRule::event_generation_binding);
    }
    detail::authenticate_snapshot(configuration, parameter_plan,
                                  *before_snapshot);
    detail::authenticate_snapshot(configuration, parameter_plan,
                                  *after_snapshot);
    const auto &event = *after_snapshot->last_reset_event();
    const detail::CompletedResetContext context{
        .configuration = configuration,
        .initialization = initialization,
        .reset_plan = reset_plan,
        .before = *before_snapshot,
        .after = *after_snapshot,
        .reset_event = event,
        .expected_action_identity_sha256 = expected_action_identity_sha256,
        .material_replay = material_replay,
        .q8_replay = q8_replay,
    };
    detail::authenticate_event(context);
    const auto material = detail::authenticate_material(context);
    detail::require_parameter_postconditions(context, parameter_plan, material);
    detail::require_optimizer_postconditions(context, parameter_plan);
    detail::require_cohort_postconditions(context);
    return detail::CompletedResetAccess::receipt(
        before_snapshot->fields().parameter_generation_id,
        after_snapshot->fields().parameter_generation_id,
        event.canonical_payload().sha256(), reset_plan.selections().size());
  } catch (const DiagnosticError &error) {
    if (error.completed_reset_rule().has_value()) {
      throw;
    }
    throw DiagnosticError(CompletedResetValidationRule::input_authentication);
  } catch (const configuration::ConfigurationError &) {
    throw DiagnosticError(CompletedResetValidationRule::input_authentication);
  } catch (const std::bad_alloc &) {
    throw DiagnosticError(CompletedResetValidationRule::input_authentication);
  }
}

} // namespace kamerton::diagnostics

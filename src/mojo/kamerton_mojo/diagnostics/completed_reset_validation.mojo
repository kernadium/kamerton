"""Public exact validation of one externally completed reset transaction."""

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.diagnostics.completed_reset_event import (
    _require_event_bindings,
)
from kamerton_mojo.diagnostics.completed_reset_postconditions import (
    _authenticate_material,
    _require_cohort_postconditions,
    _require_optimizer_postconditions,
    _require_parameter_postconditions,
)
from kamerton_mojo.diagnostics.completed_reset_primitives import (
    _failure,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_authentication import (
    _authenticate_snapshot,
)
from kamerton_mojo.diagnostics.completed_reset_replay_types import (
    CompletedResetMaterialReplay,
    CompletedResetQ8Replay,
    ReadOnlyCompletedResetSnapshotSource,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_types import (
    CompletedResetStateSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_types import (
    CompletedResetValidation,
    CompletedResetValidationError,
    CompletedResetValidationRule,
)
from kamerton_mojo.diagnostics.reset_plan import DiagnosticResetPlan
from kamerton_mojo.cryptography import _is_lowercase_sha256


def validate_completed_reset[
    BeforeSource: ReadOnlyCompletedResetSnapshotSource,
    AfterSource: ReadOnlyCompletedResetSnapshotSource,
    MaterialReplay: CompletedResetMaterialReplay,
    Q8Replay: CompletedResetQ8Replay,
](
    configuration: ConfigurationRecord,
    initialization_input: AuthenticatedInitializationInput,
    configuration_sha256: String,
    reset_plan: DiagnosticResetPlan,
    expected_action_identity_sha256: String,
    before_source: BeforeSource,
    after_source: AfterSource,
    material_replay: MaterialReplay,
    q8_replay: Q8Replay,
) raises CompletedResetValidationError -> CompletedResetValidation:
    """Authenticate PRE/POST/event/replay evidence before publishing a receipt."""

    if (
        not _is_lowercase_sha256(configuration_sha256)
        or not configuration.has_optimizer_configuration()
    ):
        raise _failure(CompletedResetValidationRule.input_authentication)
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(configuration.model_configuration())
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    var before: CompletedResetStateSnapshot
    var after: CompletedResetStateSnapshot
    try:
        before = before_source.capture_authenticated()
    except _:
        raise _failure(CompletedResetValidationRule.snapshot_authority)
    try:
        after = after_source.capture_authenticated()
    except _:
        raise _failure(CompletedResetValidationRule.snapshot_authority)
    if not after.has_last_reset_event():
        raise _failure(CompletedResetValidationRule.event_generation_binding)
    var event = after.last_reset_event()
    _authenticate_snapshot(configuration, configuration_sha256, plan, before)
    _authenticate_snapshot(configuration, configuration_sha256, plan, after)
    _require_event_bindings(
        configuration,
        initialization_input,
        configuration_sha256,
        reset_plan,
        before,
        after,
        event,
        expected_action_identity_sha256,
    )
    var material = _authenticate_material(
        configuration_sha256, before, event, plan, material_replay
    )
    _require_parameter_postconditions(before, after, event, plan, material)
    _require_optimizer_postconditions(before, after, event, plan, q8_replay)
    _require_cohort_postconditions(before, after, event)
    return CompletedResetValidation(
        before.parameter_generation_id(),
        after.parameter_generation_id(),
        event.payload_sha256(),
        reset_plan.selection_count(),
    )

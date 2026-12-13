"""Exact event, plan, ledger, and cohort binding checks."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
)
from kamerton_mojo.configuration.canonical_json import _insertion_sort
from kamerton_mojo.diagnostics.completed_reset_primitives import (
    _MAXIMUM_RESET_GENERATION,
    _failure,
    _intermediate_cohort_ordinal,
)
from kamerton_mojo.diagnostics.completed_reset_snapshot_types import (
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetStateSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_payload_types import (
    CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot,
)
from kamerton_mojo.diagnostics.completed_reset_types import (
    CompletedResetValidationError,
    CompletedResetValidationRule,
)
from kamerton_mojo.diagnostics.reset_plan import DiagnosticResetPlan
from kamerton_mojo.cryptography import (
    _is_lowercase_sha256,
    _u64_hex_identity,
)


def _event_slices(
    event: CompletedResetEventSnapshot,
) -> List[CompletedResetEventSliceSnapshot]:
    var result = List[CompletedResetEventSliceSnapshot](
        capacity=Int(event.selected_slice_count())
    )
    for index in range(Int(event.selected_slice_count())):
        result.append(event.selected_slice_at(UInt64(index)))
    return result^


def _entry_before(
    left: CompletedResetLedgerEntrySnapshot,
    right: CompletedResetLedgerEntrySnapshot,
) -> Bool:
    return left.block_number() < right.block_number() or (
        left.block_number() == right.block_number()
        and left.intermediate_index() < right.intermediate_index()
    )


def _sort_entries(mut entries: List[CompletedResetLedgerEntrySnapshot]):
    _insertion_sort[CompletedResetLedgerEntrySnapshot, _entry_before](entries)


def _require_plan_and_scalar_bindings(
    configuration: ConfigurationRecord,
    initialization_input: AuthenticatedInitializationInput,
    configuration_sha256: String,
    reset_plan: DiagnosticResetPlan,
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
    expected_action_identity_sha256: String,
) raises CompletedResetValidationError:
    if (
        event.pre_parameter_generation_id()
        == event.post_parameter_generation_id()
    ):
        raise _failure(CompletedResetValidationRule.event_generation_binding)
    if (
        not _is_lowercase_sha256(expected_action_identity_sha256)
        or event.action_identity_sha256() != expected_action_identity_sha256
    ):
        raise _failure(CompletedResetValidationRule.event_action_identity)
    var optimizer_variant_id: String
    try:
        optimizer_variant_id = (
            configuration.optimizer_configuration()
            .optimizer_variant()
            .identifier()
        )
    except _:
        raise _failure(CompletedResetValidationRule.input_authentication)
    if (
        not _is_lowercase_sha256(reset_plan.configuration_sha256())
        or not _is_lowercase_sha256(reset_plan.inspection_identity_sha256())
        or not _is_lowercase_sha256(reset_plan.policy_identity_sha256())
        or event.selected_slice_count() != reset_plan.selection_count()
        or event.policy_identity_sha256() != reset_plan.policy_identity_sha256()
        or event.parameter_seed()
        != _u64_hex_identity(initialization_input.parameter_seed())
        or reset_plan.configuration_sha256() != configuration_sha256
        or event.optimizer_variant_id() != optimizer_variant_id
        or event.optimizer_variant_id() != before.optimizer_variant_id()
        or event.optimizer_variant_id() != after.optimizer_variant_id()
    ):
        raise _failure(CompletedResetValidationRule.event_plan_binding)
    var before_ledger = before.ledger()
    var after_ledger = after.ledger()
    if (
        event.pre_parameter_generation_id() != before.parameter_generation_id()
        or event.post_parameter_generation_id()
        != after.parameter_generation_id()
        or event.pre_ledger_sha256() != before_ledger.payload_sha256()
        or event.post_ledger_sha256() != after_ledger.payload_sha256()
        or event.initialization_identity_sha256()
        != before_ledger.initialization_identity_sha256()
        or event.initialization_identity_sha256()
        != after_ledger.initialization_identity_sha256()
    ):
        raise _failure(CompletedResetValidationRule.event_generation_binding)


def _require_event_selections(
    configuration: ConfigurationRecord,
    reset_plan: DiagnosticResetPlan,
    event: CompletedResetEventSnapshot,
) raises CompletedResetValidationError:
    var model = configuration.model_configuration()
    var prior_block = Int32(-1)
    var prior_intermediate = Int32(-1)
    for index in range(Int(reset_plan.selection_count())):
        var coordinate_block: Int32
        var coordinate_intermediate: Int32
        try:
            var coordinate = reset_plan.selection_at(UInt64(index))
            coordinate_block = coordinate.block_number()
            coordinate_intermediate = coordinate.intermediate_index()
        except _:
            raise _failure(CompletedResetValidationRule.event_slice_inventory)
        var slice = event.selected_slice_at(UInt64(index))
        var ordered = coordinate_block > prior_block or (
            coordinate_block == prior_block
            and coordinate_intermediate > prior_intermediate
        )
        if (
            not ordered
            or slice.block_number() != coordinate_block
            or slice.intermediate_index() != coordinate_intermediate
            or slice.block_number() < 0
            or slice.block_number() >= model.block_count()
            or slice.intermediate_index() < 0
            or slice.intermediate_index() >= model.intermediate_width()
            or slice.reset_generation() < UInt32(1)
            or slice.reset_generation() > _MAXIMUM_RESET_GENERATION
        ):
            raise _failure(CompletedResetValidationRule.event_slice_inventory)
        if (
            not _is_lowercase_sha256(slice.up_projection_row_sha256())
            or not _is_lowercase_sha256(slice.gate_projection_row_sha256())
            or not _is_lowercase_sha256(slice.down_projection_column_sha256())
        ):
            raise _failure(CompletedResetValidationRule.event_slice_digest)
        prior_block = coordinate_block
        prior_intermediate = coordinate_intermediate


def _find_expected_entry(
    entries: List[CompletedResetLedgerEntrySnapshot],
    block_number: Int32,
    intermediate_index: Int32,
) -> Int:
    for index in range(len(entries)):
        if (
            entries[index].block_number() == block_number
            and entries[index].intermediate_index() == intermediate_index
        ):
            return index
    return -1


def _require_ledger_advance(
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
) raises CompletedResetValidationError:
    var before_ledger = before.ledger()
    var expected = List[CompletedResetLedgerEntrySnapshot](
        capacity=Int(before_ledger.entry_count() + event.selected_slice_count())
    )
    for index in range(Int(before_ledger.entry_count())):
        expected.append(before_ledger.entry_at(UInt64(index)))
    for slice_index in range(Int(event.selected_slice_count())):
        var slice = event.selected_slice_at(UInt64(slice_index))
        var found = _find_expected_entry(
            expected, slice.block_number(), slice.intermediate_index()
        )
        var prior_generation = UInt32(0)
        if found >= 0:
            prior_generation = expected[found].reset_generation()
        if prior_generation == _MAXIMUM_RESET_GENERATION:
            raise _failure(CompletedResetValidationRule.ledger_advance)
        var advanced = CompletedResetLedgerEntrySnapshot(
            _block_number=slice.block_number(),
            _intermediate_index=slice.intermediate_index(),
            _reset_generation=prior_generation + UInt32(1),
        )
        if found >= 0:
            expected[found] = advanced
        else:
            expected.append(advanced)
    _sort_entries(expected)
    var after_ledger = after.ledger()
    if after_ledger.entry_count() != UInt64(len(expected)):
        raise _failure(CompletedResetValidationRule.ledger_advance)
    for index in range(len(expected)):
        if after_ledger.entry_at(UInt64(index)) != expected[index]:
            raise _failure(CompletedResetValidationRule.ledger_advance)


def _require_event_cohort_bindings(
    configuration: ConfigurationRecord,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
) raises CompletedResetValidationError:
    var model = configuration.model_configuration()
    var ledger = after.ledger()
    var entries = _ledger_entries(ledger)
    for slice_index in range(Int(event.selected_slice_count())):
        var slice = event.selected_slice_at(UInt64(slice_index))
        var entry_index = _find_expected_entry(
            entries,
            slice.block_number(),
            slice.intermediate_index(),
        )
        if (
            slice.update_cohort_ordinal()
            != _intermediate_cohort_ordinal(
                model, slice.block_number(), slice.intermediate_index()
            )
            or entry_index < 0
            or entries[entry_index].reset_generation()
            != slice.reset_generation()
        ):
            raise _failure(CompletedResetValidationRule.event_cohort_binding)


def _ledger_entries(
    ledger: CompletedResetLedgerSnapshot,
) -> List[CompletedResetLedgerEntrySnapshot]:
    var result = List[CompletedResetLedgerEntrySnapshot](
        capacity=Int(ledger.entry_count())
    )
    for index in range(Int(ledger.entry_count())):
        result.append(ledger.entry_at(UInt64(index)))
    return result^


def _require_event_bindings(
    configuration: ConfigurationRecord,
    initialization_input: AuthenticatedInitializationInput,
    configuration_sha256: String,
    reset_plan: DiagnosticResetPlan,
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
    event: CompletedResetEventSnapshot,
    expected_action_identity_sha256: String,
) raises CompletedResetValidationError:
    _require_plan_and_scalar_bindings(
        configuration,
        initialization_input,
        configuration_sha256,
        reset_plan,
        before,
        after,
        event,
        expected_action_identity_sha256,
    )
    _require_event_selections(configuration, reset_plan, event)
    _require_ledger_advance(before, after, event)
    _require_event_cohort_bindings(configuration, after, event)

"""Retained reset events: exact current codec, historical lineage, and direct material joins."""

from std.collections import List
from kamerton_mojo.configuration import ModelConfiguration, OptimizerVariant
from kamerton_mojo.configuration.initialization_input import (
    _parse_parameter_seed,
)
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.errors import ParameterInitializationError
from kamerton_mojo.optimizer import OptimizerStateAndLedger
from kamerton_mojo.optimizer.reset.reset_event_encoding import (
    _encode_event,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _intermediate_cohort_ordinal,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_evidence import (
    _slice_hash,
)
from kamerton_mojo.optimizer.reset.reset_contract_values import (
    _RESET_EVENT_SCHEMA,
    _MAXIMUM_NEURON_RESET_GENERATION,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetCoordinate,
    OptimizerResetSelection,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEventSlice,
    OptimizerResetEvent,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _count,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.report.report_parsing import _is_null
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    digest,
    field,
    parse_unsigned_json_string,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.runner.snapshot.record_version_context import (
    reset_record_versions,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
    require_snapshot_versions,
)


def _decimal(value: RunnerJsonValue) raises OperationFailure -> UInt64:
    return parse_unsigned_json_string(
        value, "retained_reset_decimal_is_not_canonical_uint64"
    )


def _generation(value: RunnerJsonValue) raises OperationFailure -> UInt32:
    var spelling: String
    var complete: Bool
    try:
        var cursor = _TokenCursor(value.tokens())
        spelling = cursor.take_number()
        complete = cursor.at_end()
    except _:
        raise _io("retained_reset_generation_requires_json_integer")
    var number: UInt64
    try:
        number = _positive_byte_count(spelling)
    except _:
        raise _io("invalid_retained_reset_generation")
    if not complete or number > UInt64(_MAXIMUM_NEURON_RESET_GENERATION):
        raise _io("retained_reset_generation_outside_prng_domain")
    return UInt32(number)


def _retained_reset_slices(
    root: RunnerJsonValue,
) raises OperationFailure -> List[OptimizerResetEventSlice]:
    var values = array(field(root, "selected_slices"))
    if len(values) == 0:
        raise _io("retained_reset_event_requires_nonempty_slices")
    var slices = List[OptimizerResetEventSlice]()
    var previous_block = UInt64(0)
    var previous_intermediate = UInt64(0)
    for index in range(len(values)):
        closed(
            values[index],
            [
                "block_number",
                "intermediate_index",
                "neuron_reset_generation",
                "reset_slice_sha256",
                "update_cohort_ordinal",
            ],
        )
        var block = _decimal(field(values[index], "block_number"))
        var intermediate = _decimal(field(values[index], "intermediate_index"))
        if (
            block > UInt64(Int32.MAX)
            or intermediate > UInt64(Int32.MAX)
            or index > 0
            and (
                block < previous_block
                or block == previous_block
                and intermediate <= previous_intermediate
            )
        ):
            raise _io(
                "retained_reset_coordinates_outside_integer_domain_or_not_ascending_unique"
            )
        var generation = _generation(
            field(values[index], "neuron_reset_generation")
        )
        var cohort = _decimal(field(values[index], "update_cohort_ordinal"))
        var hashes = field(values[index], "reset_slice_sha256")
        closed(
            hashes,
            [
                "down_projection_column",
                "gate_projection_row",
                "up_projection_row",
            ],
        )
        slices.append(
            OptimizerResetEventSlice(
                OptimizerResetSelection(
                    OptimizerResetCoordinate(block, intermediate),
                    cohort,
                    generation,
                ),
                digest(field(hashes, "up_projection_row")),
                digest(field(hashes, "gate_projection_row")),
                digest(field(hashes, "down_projection_column")),
            )
        )
        previous_block = block
        previous_intermediate = intermediate
    return slices^


def _reset_meanings(
    root: RunnerJsonValue, versions: Optional[RecordConsumedVersions]
) raises OperationFailure -> RecordConsumedVersions:
    var meanings: RecordConsumedVersions
    if versions:
        meanings = versions.value()
    else:
        meanings = reset_record_versions()
    try:
        meanings.require_exact(meanings.neuron_reset())
    except _:
        raise _io("invalid_reset_semantic_context")
    try:
        require_snapshot_versions(
            root,
            SnapshotConsumedVersions(
                meanings.spec_versions,
                meanings.file_format_versions,
                meanings.protocol_versions,
            ),
        )
    except _:
        raise _io("retained_reset_semantic_versions_mismatch")
    if text(field(root, "schema")) != _RESET_EVENT_SCHEMA:
        raise _io("unsupported_retained_reset_schema")
    return meanings


def admit_reset_event(
    payload: RunnerInputPayload,
    versions: Optional[RecordConsumedVersions] = None,
) raises OperationFailure -> OptimizerResetEvent:
    var reference = payload.reference()
    if (
        reference.name() != "last_reset_event"
        or reference.contract_id() != "kamerton:engine_protocol:1.0"
        or reference.media_type() != "application/json"
    ):
        raise _usage("invalid_retained_reset_event_input_role")
    var bytes = payload.bytes()
    var sha: String
    try:
        sha = _hash(bytes)
    except _:
        raise _io("retained_reset_event_digest_failed")
    if UInt64(len(bytes)) != _count(reference) or sha != reference.sha256():
        raise _io("invalid_retained_reset_event_input_snapshot")
    var root = _json_value(bytes)
    if canonical(root) != bytes:
        raise _io("retained_reset_event_requires_exact_canonical_json")
    closed(
        root,
        [
            "action_identity_sha256",
            "file_format_versions",
            "initialization_event_identity_sha256",
            "optimizer_variant",
            "parameter_seed",
            "policy_identity_sha256",
            "post_neuron_reset_generation_ledger_sha256",
            "post_parameter_generation_id",
            "pre_neuron_reset_generation_ledger_sha256",
            "pre_parameter_generation_id",
            "protocol_versions",
            "schema",
            "selected_slices",
            "spec_versions",
        ],
    )
    var meanings = _reset_meanings(root, versions)
    var seed = text(field(root, "parameter_seed"))
    var variant_text = text(field(root, "optimizer_variant"))
    var variant: OptimizerVariant
    try:
        _ = _parse_parameter_seed(seed)
        variant = OptimizerVariant.from_identifier(variant_text)
    except _:
        raise _io("invalid_retained_reset_seed_or_optimizer_variant")
    var policy = String("")
    var policy_value = field(root, "policy_identity_sha256")
    if not _is_null(policy_value):
        policy = digest(policy_value)
    var slices = _retained_reset_slices(root)
    var event = OptimizerResetEvent(
        digest(field(root, "action_identity_sha256")),
        digest(field(root, "initialization_event_identity_sha256")),
        policy,
        seed,
        variant,
        slices,
        digest(field(root, "pre_parameter_generation_id")),
        digest(field(root, "post_parameter_generation_id")),
        digest(field(root, "pre_neuron_reset_generation_ledger_sha256")),
        digest(field(root, "post_neuron_reset_generation_ledger_sha256")),
        meanings,
    )
    var encoded: List[UInt8]
    try:
        encoded = _encode_event(event)
    except _:
        raise _io("retained_reset_event_encoding_failed")
    if encoded != bytes:
        raise _io("retained_reset_event_differs_from_typed_canonical_value")
    return event^


def require_reset_coordinates(
    model: ModelConfiguration, event: OptimizerResetEvent
) raises OperationFailure:
    for index in range(Int(event.selected_slice_count())):
        var selection: OptimizerResetSelection
        var expected_cohort: UInt64
        try:
            selection = event.selected_slice_at(UInt64(index)).selection()
            expected_cohort = _intermediate_cohort_ordinal(
                model, selection.coordinate()
            )
        except _:
            raise _usage("retained_reset_coordinate_outside_model_plan")
        if (
            selection.coordinate().block_number() >= UInt64(model.block_count())
            or selection.coordinate().intermediate_index()
            >= UInt64(model.intermediate_width())
            or selection.update_cohort_ordinal() != expected_cohort
        ):
            raise _usage(
                "retained_reset_coordinate_or_cohort_differs_from_model_plan"
            )


def require_reset_lineage(
    model: ModelConfiguration,
    state: OptimizerStateAndLedger,
    parameter_seed: UInt64,
    initialization_sha: String,
    ledger_sha: String,
    event: OptimizerResetEvent,
) raises OperationFailure:
    require_reset_coordinates(model, event)
    if (
        event.initialization_event_identity_sha256() != initialization_sha
        or event.parameter_seed() != _parameter_seed_identity(parameter_seed)
        or event.optimizer_variant().identifier()
        != state.optimizer_variant().identifier()
        or event.post_generation_ledger_sha256() != ledger_sha
    ):
        raise _usage(
            "retained_reset_event_does_not_bind_saved_lineage_and_ledger"
        )
    for index in range(Int(event.selected_slice_count())):
        var found = False
        try:
            var selection = event.selected_slice_at(UInt64(index)).selection()
            for entry_index in range(Int(state.ledger_entry_count())):
                var entry = state.ledger_entry_at(UInt64(entry_index))
                if (
                    entry.block_number()
                    == selection.coordinate().block_number()
                    and entry.intermediate_index()
                    == selection.coordinate().intermediate_index()
                ):
                    found = (
                        entry.neuron_reset_generation()
                        == selection.neuron_reset_generation()
                    )
                    break
        except _:
            raise _io("retained_reset_ledger_entry_read_failed")
        if not found:
            raise _usage(
                "retained_reset_slice_generation_differs_from_saved_ledger"
            )
    # A later optimizer update changes current generation/material but retains this
    # historical event. Never replay it or compare its post generation to current.


def require_direct_reset_material(
    model: ModelConfiguration,
    event: OptimizerResetEvent,
    engine: InitializedEngine,
) raises OperationFailure:
    require_reset_coordinates(model, event)
    for index in range(Int(event.selected_slice_count())):
        var expected = List[String]()
        var actual = List[String]()
        var slice_value: OptimizerResetEventSlice
        try:
            slice_value = event.selected_slice_at(UInt64(index))
        except _:
            raise _io("retained_reset_slice_read_failed")
        var coordinate = slice_value.selection().coordinate()
        expected.append(slice_value.up_projection_row_sha256())
        expected.append(slice_value.gate_projection_row_sha256())
        expected.append(slice_value.down_projection_column_sha256())
        var start = UInt64(1) + UInt64(4) * coordinate.block_number()
        for offset in range(3):
            var parameter_index = start + UInt64(1 + offset)
            var words = List[UInt32]()
            var name: String
            try:
                name = engine.parameter_name_at(parameter_index)
                for model_index in range(Int(model.model_width())):
                    var element = coordinate.intermediate_index() * UInt64(
                        model.model_width()
                    ) + UInt64(model_index)
                    if offset == 2:
                        element = (
                            UInt64(model_index)
                            * UInt64(model.intermediate_width())
                            + coordinate.intermediate_index()
                        )
                    var bits = engine.parameter_logical_bits_at(
                        parameter_index, element
                    )
                    if bits > UInt64(UInt32.MAX):
                        raise ParameterInitializationError.plan_mismatch
                    words.append(UInt32(bits))
            except _:
                raise _io("direct_reset_parameter_slice_read_failed")
            var sha: String
            try:
                sha = _slice_hash(name, words)
            except _:
                raise _io("direct_reset_parameter_slice_digest_failed")
            actual.append(sha)
        if actual != expected:
            raise _usage(
                "direct_reset_event_material_differs_from_current_parameter_slices"
            )

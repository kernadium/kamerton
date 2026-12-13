"""Hybrid-q8 completed-reset fixture proving the replay boundary is consumed."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_python_shared.diagnostics.raw import (
    COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
    CompletedResetBinary32Payload,
    CompletedResetBytePayload,
    CompletedResetCohortSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetMomentKind,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetQ8ReplayRequest,
    CompletedResetStateSnapshot,
    CompletedResetValidationRequest,
    DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
)
from kamerton_python_shared.diagnostics.raw.reset_primitives import expected_cohort_count

from diagnostics.completed_reset_test_support import (
    ACTION_IDENTITY,
    POLICY_IDENTITY,
    POST_GENERATION,
    PRE_GENERATION,
    CompletedResetFixture,
    FixedMaterialReplay,
    FixedSnapshotSource,
    _completed_event,
    _ledger,
    _replace_slice,
    _reset_cohort_products,
    _reset_material,
    binary32,
    payload_from_bits,
)
from diagnostics.diagnostic_test_support import configuration_sha256, diagnostic_configuration
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes

_Q8_THRESHOLD = 4096
_Q8_BLOCK_SIZE = 256  # contract: OPT-STATE-001 256-value q8 block; not a hardware value.


def _byte_payload(value: bytes) -> CompletedResetBytePayload:
    return CompletedResetBytePayload(value, hashlib.sha256(value).hexdigest())


@dataclass(slots=True)
class MatchingQ8Replay:
    """Return independently prepared post-reset q8 images by parameter and moment."""

    expected: dict[tuple[str, CompletedResetMomentKind], CompletedResetMomentSnapshot]
    calls: list[tuple[str, CompletedResetMomentKind]]

    def replay(self, request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot:
        key = (request.parameter.name.canonical_name, request.moment_kind)
        self.calls.append(key)
        return self.expected[key]


def _selected_mask(
    role: str,
    dimensions: tuple[int, ...],
    selected_index: int,
) -> tuple[bool, ...]:
    count = dimensions[0] * dimensions[1]
    selected = [False] * count
    row_count, column_count = dimensions
    if role in ("block_up_projection_weight", "block_gate_projection_weight"):
        start = selected_index * column_count
        selected[start : start + column_count] = [True] * column_count
    elif role == "block_down_projection_weight":
        for row_number in range(row_count):
            selected[row_number * column_count + selected_index] = True
    return tuple(selected)


def _q8_moments(
    name: str,
    count: int,
    selected: tuple[bool, ...],
    expected: dict[tuple[str, CompletedResetMomentKind], CompletedResetMomentSnapshot],
) -> tuple[
    tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
    tuple[CompletedResetMomentSnapshot, CompletedResetMomentSnapshot],
]:
    scale_count = (count + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
    scales = binary32((0.5,) * scale_count)
    before_first = _byte_payload(bytes([129]) * count)
    before_second = _byte_payload(bytes([1]) * count)
    after_first = _byte_payload(
        bytes(
            127 if chosen else value
            for chosen, value in zip(selected, before_first.payload, strict=True)
        )
    )
    after_second = _byte_payload(
        bytes(
            0 if chosen else value
            for chosen, value in zip(selected, before_second.payload, strict=True)
        )
    )
    before = (
        CompletedResetMomentSnapshot("blockwise_q8", codes=before_first, scales=scales),
        CompletedResetMomentSnapshot("blockwise_q8", codes=before_second, scales=scales),
    )
    after = (
        CompletedResetMomentSnapshot("blockwise_q8", codes=after_first, scales=scales),
        CompletedResetMomentSnapshot("blockwise_q8", codes=after_second, scales=scales),
    )
    expected[(name, CompletedResetMomentKind.FIRST)] = after[0]
    expected[(name, CompletedResetMomentKind.SECOND)] = after[1]
    return before, after


def _q8_parameter_snapshots(
    configuration: ConfigurationRecord,
    selected_index: int,
    material_by_role: dict[str, CompletedResetBinary32Payload],
) -> tuple[
    tuple[CompletedResetParameterSnapshot, ...],
    tuple[CompletedResetParameterSnapshot, ...],
    dict[tuple[str, CompletedResetMomentKind], CompletedResetMomentSnapshot],
]:
    before_parameters: list[CompletedResetParameterSnapshot] = []
    after_parameters: list[CompletedResetParameterSnapshot] = []
    expected_q8: dict[tuple[str, CompletedResetMomentKind], CompletedResetMomentSnapshot] = {}
    for descriptor in plan_parameter_shapes(configuration.model_configuration):
        count = descriptor.shape.checked_element_count
        parameter = binary32((0.125,) * count)
        parameter_bits = parameter.bits
        if descriptor.graph_role in material_by_role:
            parameter_bits = _replace_slice(
                parameter.bits,
                descriptor.shape.dimensions,
                selected_index,
                material_by_role[descriptor.graph_role].bits,
                row=descriptor.graph_role != "block_down_projection_weight",
            )
        uses_q8 = descriptor.kind == "matrix_weight" and count >= _Q8_THRESHOLD
        if uses_q8:
            selected = _selected_mask(
                descriptor.graph_role,
                descriptor.shape.dimensions,
                selected_index,
            )
            before_moments, after_moments = _q8_moments(
                descriptor.name.canonical_name,
                count,
                selected,
                expected_q8,
            )
        else:
            first = binary32((0.25,) * count)
            second = binary32((0.5,) * count)
            before_moments = (
                CompletedResetMomentSnapshot("binary32", binary32=first),
                CompletedResetMomentSnapshot("binary32", binary32=second),
            )
            after_moments = before_moments
        before_parameters.append(
            CompletedResetParameterSnapshot(
                descriptor.name.canonical_name,
                descriptor.shape.dimensions,
                parameter,
                before_moments[0],
                before_moments[1],
            )
        )
        after_parameters.append(
            CompletedResetParameterSnapshot(
                descriptor.name.canonical_name,
                descriptor.shape.dimensions,
                payload_from_bits(parameter_bits),
                after_moments[0],
                after_moments[1],
            )
        )
    return tuple(before_parameters), tuple(after_parameters), expected_q8


def hybrid_completed_reset_fixture() -> tuple[CompletedResetFixture, MatchingQ8Replay]:
    """Build a 4096-element boundary case with three q8-backed reset matrices."""

    base = diagnostic_configuration(optimizer_variant="hybrid_blockwise_adamw8bit")
    configuration = replace(
        base,
        model_configuration=replace(base.model_configuration, intermediate_width=2048),
    )
    configuration_identity = configuration_sha256(configuration)
    selected_index = 1
    up = binary32((9.0, 10.0))
    gate = binary32((11.0, 12.0))
    down = binary32((13.0, 14.0))
    material_by_role = {
        "block_up_projection_weight": up,
        "block_gate_projection_weight": gate,
        "block_down_projection_weight": down,
    }
    before_parameters, after_parameters, expected_q8 = _q8_parameter_snapshots(
        configuration, selected_index, material_by_role
    )
    cohort_count = expected_cohort_count(configuration.model_configuration)
    selected_ordinal = 5
    before_products, after_products = _reset_cohort_products(cohort_count, selected_ordinal)
    before_ledger = _ledger(configuration, b"authenticated-q8-before-ledger", ())
    after_ledger = _ledger(
        configuration,
        b"authenticated-q8-after-ledger",
        (CompletedResetLedgerEntrySnapshot(0, selected_index, 1),),
    )
    replayed = _reset_material(selected_index, selected_ordinal, up, gate, down)
    event_slice = replayed.selection
    event = _completed_event(
        configuration,
        event_slice,
        (before_ledger, after_ledger),
        "hybrid_blockwise_adamw8bit",
        b"authenticated-q8-completed-reset-event",
    )
    before = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
        configuration_identity,
        PRE_GENERATION,
        "hybrid_blockwise_adamw8bit",
        tuple(before_parameters),
        CompletedResetCohortSnapshot(before_products, before_products, 9),
        before_ledger,
        None,
    )
    after = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
        configuration_identity,
        POST_GENERATION,
        "hybrid_blockwise_adamw8bit",
        tuple(after_parameters),
        CompletedResetCohortSnapshot(after_products, after_products, 9),
        after_ledger,
        event,
    )
    q8_replay = MatchingQ8Replay(expected_q8, [])
    request = CompletedResetValidationRequest(
        configuration,
        initialization_record_for(configuration, parameter_seed=0x0123456789ABCDEF),
        DiagnosticResetPlan(
            configuration_identity,
            "4" * 64,
            POLICY_IDENTITY,
            (DiagnosticNeuronCoordinate(0, selected_index),),
        ),
        ACTION_IDENTITY,
        FixedSnapshotSource(before),
        FixedSnapshotSource(after),
        FixedMaterialReplay((replayed,)),
        q8_replay,
    )
    return CompletedResetFixture(request, before, after), q8_replay

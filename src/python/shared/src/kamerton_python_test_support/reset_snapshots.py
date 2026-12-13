"""Original completed-reset snapshot fixtures; test-owned, never engine-producing code."""

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import Field, dataclass, replace
from typing import ClassVar, Protocol

from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_python_shared.configuration.metadata import ParameterDescriptor
from kamerton_python_shared.diagnostics.raw import (
    COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
    CompletedResetBinary32Payload,
    CompletedResetCohortSnapshot,
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot,
    CompletedResetLedgerSnapshot,
    CompletedResetMaterialReplayRequest,
    CompletedResetMaterialSlice,
    CompletedResetMomentSnapshot,
    CompletedResetParameterSnapshot,
    CompletedResetQ8Replay,
    CompletedResetStateSnapshot,
    CompletedResetValidationRequest,
    DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
)
from kamerton_python_shared.diagnostics.raw.reset_primitives import (
    expected_cohort_count,
    hash_binary32,
)

_MATRIX_RANK = 2  # Fixture: selected up/gate rows and down columns are matrix slices.
COMPLETED_RESET_ACTION_IDENTITY = "6" * 64
COMPLETED_RESET_POLICY_IDENTITY = "5" * 64
COMPLETED_RESET_PRE_GENERATION = "1" * 64
COMPLETED_RESET_POST_GENERATION = "2" * 64


@dataclass(frozen=True, slots=True)
class FixedSnapshotSource:
    snapshot: CompletedResetStateSnapshot

    def capture_authenticated(self) -> CompletedResetStateSnapshot:
        return self.snapshot


@dataclass(frozen=True, slots=True)
class FixedMaterialReplay:
    material: tuple[CompletedResetMaterialSlice, ...]

    def replay(
        self, _request: CompletedResetMaterialReplayRequest
    ) -> tuple[CompletedResetMaterialSlice, ...]:
        return self.material


class DataclassResetRequest(Protocol):
    """The native fixture request must be a dataclass before replacing its AFTER source."""

    __dataclass_fields__: ClassVar[dict[str, Field[object]]]


@dataclass(frozen=True, slots=True)
class CompletedResetFixture[Request: DataclassResetRequest = CompletedResetValidationRequest]:
    request: Request
    before: CompletedResetStateSnapshot
    after: CompletedResetStateSnapshot

    def with_after(self, after: CompletedResetStateSnapshot) -> CompletedResetFixture[Request]:
        return CompletedResetFixture(
            replace(self.request, after=FixedSnapshotSource(after)), self.before, after
        )


def ledger_snapshot(
    initialization_identity: str,
    payload: bytes,
    entries: tuple[CompletedResetLedgerEntrySnapshot, ...],
) -> CompletedResetLedgerSnapshot:
    return CompletedResetLedgerSnapshot(
        initialization_identity, entries, payload, hashlib.sha256(payload).hexdigest()
    )


def fp32_bits(value: float) -> int:
    """Return the signed int32 carrier for exact little-endian fp32 bits."""

    return int(struct.unpack("<i", struct.pack("<f", value))[0])


def binary32(values: tuple[float, ...]) -> CompletedResetBinary32Payload:
    bits = tuple(fp32_bits(value) for value in values)
    return CompletedResetBinary32Payload(bits, hash_binary32(bits))


def payload_from_bits(bits: tuple[int, ...]) -> CompletedResetBinary32Payload:
    return CompletedResetBinary32Payload(bits, hash_binary32(bits))


def replace_slice(
    source: tuple[int, ...],
    dimensions: tuple[int, ...],
    intermediate_index: int,
    replacement: tuple[int, ...],
    *,
    row: bool,
) -> tuple[int, ...]:
    result = list(source)
    if len(dimensions) != _MATRIX_RANK:
        raise AssertionError("reset fixture selected parameter must be a matrix")
    row_count, column_count = dimensions
    if row:
        start = intermediate_index * column_count
        result[start : start + column_count] = replacement
    else:
        for row_number in range(row_count):
            result[row_number * column_count + intermediate_index] = replacement[row_number]
    return tuple(result)


def parameter_snapshots(
    plan: Sequence[ParameterDescriptor],
    selected_index: int,
    material: tuple[CompletedResetBinary32Payload, ...],
) -> tuple[
    tuple[CompletedResetParameterSnapshot, ...],
    tuple[CompletedResetParameterSnapshot, ...],
]:
    before: list[CompletedResetParameterSnapshot] = []
    after: list[CompletedResetParameterSnapshot] = []
    for descriptor in plan:
        count = descriptor.shape.checked_element_count
        parameter = binary32(tuple(0.125 * (index + 1) for index in range(count)))
        first = binary32((0.25,) * count)
        second = binary32((0.5,) * count)
        parameter_bits = parameter.bits
        selected = [False] * count
        if descriptor.block_ordinal == 0 and descriptor.graph_role in (
            "block_up_projection_weight",
            "block_gate_projection_weight",
            "block_down_projection_weight",
        ):
            material_index = {
                "block_up_projection_weight": 0,
                "block_gate_projection_weight": 1,
                "block_down_projection_weight": 2,
            }[descriptor.graph_role]
            row = descriptor.graph_role != "block_down_projection_weight"
            parameter_bits = replace_slice(
                parameter.bits,
                descriptor.shape.dimensions,
                selected_index,
                material[material_index].bits,
                row=row,
            )
            row_count, column_count = descriptor.shape.dimensions
            if row:
                start = selected_index * column_count
                selected[start : start + column_count] = [True] * column_count
            else:
                for row_number in range(row_count):
                    selected[row_number * column_count + selected_index] = True
        new_first = tuple(
            0 if chosen else value for chosen, value in zip(selected, first.bits, strict=True)
        )
        new_second = tuple(
            0 if chosen else value for chosen, value in zip(selected, second.bits, strict=True)
        )
        before.append(
            CompletedResetParameterSnapshot(
                descriptor.name.canonical_name,
                descriptor.shape.dimensions,
                parameter,
                CompletedResetMomentSnapshot("binary32", binary32=first),
                CompletedResetMomentSnapshot("binary32", binary32=second),
            )
        )
        after.append(
            CompletedResetParameterSnapshot(
                descriptor.name.canonical_name,
                descriptor.shape.dimensions,
                payload_from_bits(parameter_bits),
                CompletedResetMomentSnapshot("binary32", binary32=payload_from_bits(new_first)),
                CompletedResetMomentSnapshot("binary32", binary32=payload_from_bits(new_second)),
            )
        )
    return tuple(before), tuple(after)


def reset_cohort_products(
    cohort_count: int, selected_ordinal: int
) -> tuple[CompletedResetBinary32Payload, CompletedResetBinary32Payload]:
    before_products = binary32((0.5,) * cohort_count)
    after_values = [0.5] * cohort_count
    after_values[selected_ordinal] = 1.0
    return before_products, binary32(tuple(after_values))


def reset_material_slice(
    selected_index: int,
    selected_ordinal: int,
    up: CompletedResetBinary32Payload,
    gate: CompletedResetBinary32Payload,
    down: CompletedResetBinary32Payload,
) -> CompletedResetMaterialSlice:
    event_slice = CompletedResetEventSliceSnapshot(
        0,
        selected_index,
        selected_ordinal,
        1,
        up.sha256,
        gate.sha256,
        down.sha256,
    )
    return CompletedResetMaterialSlice(
        event_slice,
        up,
        gate,
        down,
        up.sha256,
        gate.sha256,
        down.sha256,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CompletedResetEventSpec:
    """Named inputs for building one authenticated completed-reset event snapshot."""

    initialization_identity: str
    parameter_seed: str
    event_slice: CompletedResetEventSliceSnapshot
    ledgers: tuple[CompletedResetLedgerSnapshot, CompletedResetLedgerSnapshot]
    optimizer_variant: str
    event_payload: bytes


def completed_reset_event(spec: CompletedResetEventSpec) -> CompletedResetEventSnapshot:
    before_ledger, after_ledger = spec.ledgers
    return CompletedResetEventSnapshot(
        COMPLETED_RESET_ACTION_IDENTITY,
        spec.initialization_identity,
        COMPLETED_RESET_POLICY_IDENTITY,
        spec.parameter_seed,
        spec.optimizer_variant,
        (spec.event_slice,),
        COMPLETED_RESET_PRE_GENERATION,
        COMPLETED_RESET_POST_GENERATION,
        before_ledger.payload_sha256,
        after_ledger.payload_sha256,
        spec.event_payload,
        hashlib.sha256(spec.event_payload).hexdigest(),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CompletedResetFixtureSpec:
    """Engine-owned fixture configuration and identities for one AdamW32 completed reset."""

    configuration: ConfigurationRecord
    configuration_sha256: str
    parameter_plan: Sequence[ParameterDescriptor]
    initialization_record: InitializationRecord
    initialization_identity: str
    parameter_seed: str
    before_ledger_payload: bytes
    after_ledger_payload: bytes
    event_payload: bytes
    q8_replay: CompletedResetQ8Replay


def build_completed_reset_fixture(spec: CompletedResetFixtureSpec) -> CompletedResetFixture:
    """Create one exact asymmetric block-intermediate AdamW32 reset transaction fixture."""

    selected_index = 1
    up = binary32((9.0, 10.0))
    gate = binary32((11.0, 12.0))
    down = binary32((13.0, 14.0))
    before_parameters, after_parameters = parameter_snapshots(
        spec.parameter_plan, selected_index, (up, gate, down)
    )
    cohort_count = expected_cohort_count(spec.configuration.model_configuration)
    selected_ordinal = 5
    before_products, after_products = reset_cohort_products(cohort_count, selected_ordinal)
    before_ledger = ledger_snapshot(spec.initialization_identity, spec.before_ledger_payload, ())
    after_ledger = ledger_snapshot(
        spec.initialization_identity,
        spec.after_ledger_payload,
        (CompletedResetLedgerEntrySnapshot(0, selected_index, 1),),
    )
    replayed = reset_material_slice(selected_index, selected_ordinal, up, gate, down)
    event = completed_reset_event(
        CompletedResetEventSpec(
            initialization_identity=spec.initialization_identity,
            parameter_seed=spec.parameter_seed,
            event_slice=replayed.selection,
            ledgers=(before_ledger, after_ledger),
            optimizer_variant="adamw32",
            event_payload=spec.event_payload,
        )
    )
    before = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
        spec.configuration_sha256,
        COMPLETED_RESET_PRE_GENERATION,
        "adamw32",
        before_parameters,
        CompletedResetCohortSnapshot(before_products, before_products, 9),
        before_ledger,
        None,
    )
    after = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA_ID,
        spec.configuration_sha256,
        COMPLETED_RESET_POST_GENERATION,
        "adamw32",
        after_parameters,
        CompletedResetCohortSnapshot(after_products, after_products, 9),
        after_ledger,
        event,
    )
    reset_plan = DiagnosticResetPlan(
        spec.configuration_sha256,
        "4" * 64,
        COMPLETED_RESET_POLICY_IDENTITY,
        (DiagnosticNeuronCoordinate(0, selected_index),),
    )
    request = CompletedResetValidationRequest(
        spec.configuration,
        spec.initialization_record,
        reset_plan,
        COMPLETED_RESET_ACTION_IDENTITY,
        FixedSnapshotSource(before),
        FixedSnapshotSource(after),
        FixedMaterialReplay((replayed,)),
        spec.q8_replay,
    )
    return CompletedResetFixture(request, before, after)

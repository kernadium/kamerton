"""Immutable read-only records for completed-reset validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from kamerton_canonical.configuration import ConfigurationRecord, ParameterShapeDescriptor
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord

from .reset_plan import DiagnosticResetPlan


@dataclass(frozen=True, slots=True)
class CompletedResetBinary32Payload:
    """Signed-int carriers for exact little-endian binary32 bits and their digest."""

    bits: tuple[int, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class CompletedResetBytePayload:
    """One exact byte image and its SHA-256 identity."""

    payload: bytes
    sha256: str


@dataclass(frozen=True, slots=True)
class CompletedResetMomentSnapshot:
    """One closed binary32 or blockwise-q8 optimizer moment image."""

    representation_id: str
    binary32: CompletedResetBinary32Payload | None = None
    codes: CompletedResetBytePayload | None = None
    scales: CompletedResetBinary32Payload | None = None


@dataclass(frozen=True, slots=True)
class CompletedResetParameterSnapshot:
    """One graph parameter together with both raw moment representations."""

    canonical_name: str
    dimensions: tuple[int, ...]
    parameter: CompletedResetBinary32Payload
    first_moment: CompletedResetMomentSnapshot
    second_moment: CompletedResetMomentSnapshot


@dataclass(frozen=True, slots=True)
class CompletedResetCohortSnapshot:
    """Dense OPT-AGE-001 beta products plus independent root update metadata."""

    first_beta_product: CompletedResetBinary32Payload
    second_beta_product: CompletedResetBinary32Payload
    update_count: int


@dataclass(frozen=True, slots=True, order=True)
class CompletedResetLedgerEntrySnapshot:
    """One sparse committed reset generation."""

    block_number: int
    intermediate_index: int
    reset_generation: int


@dataclass(frozen=True, slots=True)
class CompletedResetLedgerSnapshot:
    """Typed ledger values plus its authenticated canonical representation."""

    initialization_identity_sha256: str
    entries: tuple[CompletedResetLedgerEntrySnapshot, ...]
    canonical_payload: bytes
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class CompletedResetEventSliceSnapshot:
    """One selected cohort and the exact three deterministic material digests."""

    block_number: int
    intermediate_index: int
    update_cohort_ordinal: int
    reset_generation: int
    up_projection_row_sha256: str
    gate_projection_row_sha256: str
    down_projection_column_sha256: str


@dataclass(frozen=True, slots=True)
class CompletedResetEventSnapshot:
    """Authenticated completed-event fields retained with canonical bytes."""

    action_identity_sha256: str
    initialization_identity_sha256: str
    policy_identity_sha256: str | None
    parameter_seed: str
    optimizer_variant_id: str
    selected_slices: tuple[CompletedResetEventSliceSnapshot, ...]
    pre_parameter_generation_id: str
    post_parameter_generation_id: str
    pre_ledger_sha256: str
    post_ledger_sha256: str
    canonical_payload: bytes
    payload_sha256: str


@dataclass(frozen=True, slots=True)
class CompletedResetStateSnapshot:
    """Complete diagnostics-owned PRE or POST read-only state image."""

    schema_id: str
    configuration_sha256: str
    parameter_generation_id: str
    optimizer_variant_id: str
    parameters: tuple[CompletedResetParameterSnapshot, ...]
    cohorts: CompletedResetCohortSnapshot
    ledger: CompletedResetLedgerSnapshot
    last_reset_event: CompletedResetEventSnapshot | None


COMPLETED_RESET_SNAPSHOT_SCHEMA_ID = "kamerton.educational-completed-reset-snapshot/v1"


class ReadOnlyCompletedResetSnapshotSource(Protocol):
    """Runner-owned source that authenticates before releasing immutable evidence."""

    def capture_authenticated(self) -> CompletedResetStateSnapshot: ...


@dataclass(frozen=True, slots=True)
class CompletedResetMaterialReplayRequest:
    """Bindings required for independent deterministic reset-material replay."""

    configuration_sha256: str
    current_parameter_generation_id: str
    parameter_seed: str
    initialization_identity_sha256: str
    selected_slices: tuple[CompletedResetEventSliceSnapshot, ...]


@dataclass(frozen=True, slots=True)
class CompletedResetMaterialSlice:
    """One independently replayed three-parameter reset slice."""

    selection: CompletedResetEventSliceSnapshot
    up_projection_row: CompletedResetBinary32Payload
    gate_projection_row: CompletedResetBinary32Payload
    down_projection_column: CompletedResetBinary32Payload
    up_projection_event_sha256: str
    gate_projection_event_sha256: str
    down_projection_event_sha256: str


class CompletedResetMaterialReplay(Protocol):
    """Runner-owned deterministic reset-material replay boundary."""

    def replay(
        self,
        request: CompletedResetMaterialReplayRequest,
    ) -> tuple[CompletedResetMaterialSlice, ...]: ...


class CompletedResetMomentKind(StrEnum):
    """Closed logical moment selected for q8 replay."""

    FIRST = "first"
    SECOND = "second"


@dataclass(frozen=True, slots=True)
class CompletedResetQ8ReplayRequest:
    """One touched-or-untouched q8 block image to decode/reset/re-encode."""

    parameter: ParameterShapeDescriptor
    moment_kind: CompletedResetMomentKind
    before: CompletedResetMomentSnapshot
    selected_elements: tuple[bool, ...]


class CompletedResetQ8Replay(Protocol):
    """Runner-owned exact q8 replay boundary."""

    def replay(self, request: CompletedResetQ8ReplayRequest) -> CompletedResetMomentSnapshot: ...


@dataclass(frozen=True, slots=True)
class CompletedResetValidationRequest:
    """All read-only authorities required to prove one completed reset."""

    configuration: ConfigurationRecord
    initialization_record: InitializationRecord
    reset_plan: DiagnosticResetPlan
    expected_action_identity_sha256: str
    before: ReadOnlyCompletedResetSnapshotSource
    after: ReadOnlyCompletedResetSnapshotSource
    material_replay: CompletedResetMaterialReplay
    q8_replay: CompletedResetQ8Replay


@dataclass(frozen=True, slots=True)
class CompletedResetValidation:
    """Receipt published only after every postcondition succeeds."""

    pre_parameter_generation_id: str
    post_parameter_generation_id: str
    reset_event_sha256: str
    validated_selection_count: int


@dataclass(frozen=True, slots=True)
class CompletedResetValidationContext:
    """Private immutable capture used for one failure-atomic validation pass."""

    configuration: ConfigurationRecord
    initialization_record: InitializationRecord
    configuration_sha256: str
    reset_plan: DiagnosticResetPlan
    before: CompletedResetStateSnapshot
    after: CompletedResetStateSnapshot
    reset_event: CompletedResetEventSnapshot
    expected_action_identity_sha256: str
    material_replay: CompletedResetMaterialReplay
    q8_replay: CompletedResetQ8Replay

"""Authenticate declared inputs only; no canonical numerical implementation runs."""

import json
from dataclasses import dataclass
from typing import cast

import numpy as np

from kamerton_canonical.configuration import model_sha256
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    OrdinaryArtifactReference,
    decode_initialization_record,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import RecordDtype, StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import (
    LifecycleContext,
    LifecycleState,
    fresh_state,
    frozen_cohorts,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_training import TrainingBatch
from witnesses.pytorch_witnesses.pytorch_suite import WitnessCase, WitnessSuite

_DTYPES: dict[TensorDType, RecordDtype] = {
    TensorDType.FP32: "fp32",
    TensorDType.UINT8: "uint8",
    TensorDType.UINT32: "uint32",
    TensorDType.UINT64: "uint64",
}


@dataclass(frozen=True, slots=True)
class InputAuthority:
    role: str
    path: str
    sha256: str
    payload: bytes


@dataclass(frozen=True, slots=True)
class DeclaredCaseInputs:
    suite_identity: str
    case: WitnessCase
    batch: TrainingBatch
    parameters: tuple[StoredArray, ...]
    context: LifecycleContext | None
    initial_state: LifecycleState | None
    initialization: InitializationRecord | None
    freezes: tuple[tuple[int, ...], ...]
    authorities: tuple[InputAuthority, ...]


def closed(value: object, fields: frozenset[str], role: str) -> dict[str, object]:
    if type(value) is not dict or frozenset(value) != fields:
        raise ValueError(f"first witness {role} fields differ")
    return cast(dict[str, object], value)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("first witness input JSON contains a duplicate field")
        result[name] = value
    return result


def document(payload: bytes) -> object:
    return json.loads(payload, object_pairs_hook=_unique_fields)


def decimal(value: object) -> int:
    if type(value) is not str or not value.isascii() or not value.isdecimal():
        raise ValueError("first witness coordinate requires unsigned decimal text")
    if str(int(value)) != value:
        raise ValueError("first witness coordinate is not canonical decimal")
    return int(value)


def authority(suite: WitnessSuite, case: WitnessCase, role: str) -> InputAuthority:
    reference = case.reference(role)
    return InputAuthority(role, reference.path, reference.sha256, suite.payload(reference))


def stored_record(record: TensorRecord, *, allow_bfloat16: bool = False) -> StoredArray:
    if allow_bfloat16 and record.dtype is TensorDType.BF16:
        # Exact bit expansion only; the original BF16 artifact bytes remain input authority.
        words = np.frombuffer(record.payload, dtype="<u2").astype("<u4") << 16
        return StoredArray(record.name, "fp32", record.shape, words.tobytes())
    if record.dtype not in _DTYPES:
        raise ValueError("first witness declared input has an unsupported representation")
    return StoredArray(record.name, _DTYPES[record.dtype], record.shape, record.payload)


def input_records(suite: WitnessSuite, case: WitnessCase, role: str) -> tuple[StoredArray, ...]:
    return tuple(
        stored_record(record, allow_bfloat16=role in ("effective_input", "effective_target"))
        for record in suite.tensorpack(case.reference(role))
    )


def _one_input(suite: WitnessSuite, case: WitnessCase, role: str, name: str) -> StoredArray:
    values = input_records(suite, case, role)
    if len(values) != 1 or values[0].name != name:
        raise ValueError("first witness input role requires exactly its named tensor")
    return values[0]


def _reference_matches(case: WitnessCase, record: OrdinaryArtifactReference, role: str) -> None:
    reference = case.reference(role)
    if (
        record.name != role
        or record.path != reference.path
        or record.sha256 != reference.sha256
        or record.byte_count != reference.byte_count
        or record.contract_id != reference.contract_id
        or record.media_type != reference.media_type
    ):
        raise ValueError("first witness initialization reference does not bind its case input")


def _initialization(suite: WitnessSuite, case: WitnessCase) -> InitializationRecord:
    reference = case.reference("initialization_record")
    record = decode_initialization_record(
        suite.payload(reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    if record.model_sha256 != model_sha256(case.configuration.model_configuration):
        raise ValueError("first witness initialization model identity differs")
    _reference_matches(case, record.parameter_tensorpack, "initial_parameters")
    if record.initial_state_tensorpack_or_null is None:
        raise ValueError("first witness training initialization omitted its state input")
    _reference_matches(
        case, record.initial_state_tensorpack_or_null, "initial_optimizer_state_tensorpack"
    )
    ledger = closed(
        document(suite.payload(case.reference("initial_neuron_reset_ledger"))),
        frozenset(
            ("schema", "initialization_event_identity_sha256", "neuron_reset_generation_entries")
        ),
        "initial ledger",
    )
    if (
        ledger["schema"] != "kamerton.neuron-reset-generation-ledger/v1"
        or ledger["initialization_event_identity_sha256"] != reference.sha256
        or ledger["neuron_reset_generation_entries"] != []
    ):
        raise ValueError("first witness initial ledger lineage/freshness differs")
    return record


def _fresh_state_matches(suite: WitnessSuite, case: WitnessCase, state: LifecycleState) -> None:
    actual = input_records(suite, case, "initial_optimizer_state_tensorpack")
    expected = tuple(record for record in state.records if record not in state.parameters)
    if {record.name: record for record in actual} != {record.name: record for record in expected}:
        raise ValueError(
            "first witness declared initial state is not the independently fresh state"
        )


def _freeze(suite: WitnessSuite, case: WitnessCase, role: str) -> tuple[int, ...]:
    selection = closed(
        document(suite.payload(case.reference(role))),
        frozenset(("frozen_cohort_ordinals",)),
        "freeze input",
    )["frozen_cohort_ordinals"]
    if type(selection) is not list:
        raise ValueError("first witness freeze input requires an array")
    return tuple(decimal(value) for value in selection)


def load_declared_case_inputs(suite: WitnessSuite, case: WitnessCase) -> DeclaredCaseInputs:
    """Consume initial/input artifacts, never intermediate or final expected numeric outputs."""
    workload = case.configuration.workload_configuration
    if workload is None:
        raise ValueError("first witness declared case lacks its workload")
    batch = TrainingBatch(
        workload,
        case.manifest.numeric_mode,
        _one_input(suite, case, "effective_input", "input"),
        _one_input(suite, case, "effective_target", "target"),
    )
    parameters = input_records(suite, case, "initial_parameters")
    roles = ["configuration", "effective_input", "effective_target", "initial_parameters"]
    optimizer = case.configuration.optimizer_configuration
    context = None
    initial_state = None
    initialization = None
    freezes: tuple[tuple[int, ...], ...] = ()
    if optimizer is not None:
        context = LifecycleContext(case.configuration.model_configuration, optimizer)
        initial_state = fresh_state(context, {value.name: value.float32() for value in parameters})
        initialization = _initialization(suite, case)
        _fresh_state_matches(suite, case, initial_state)
        roles.extend(
            (
                "initialization_record",
                "initial_optimizer_state_tensorpack",
                "initial_neuron_reset_ledger",
            )
        )
        freeze_roles = tuple(f"{phase.phase_id}_freeze_selection" for phase in case.phases)
        freezes = tuple(_freeze(suite, case, role) for role in freeze_roles)
        for frozen in freezes:
            frozen_cohorts(context, frozen)
        roles.extend(freeze_roles)
    return DeclaredCaseInputs(
        suite.suite_manifest_sha256,
        case,
        batch,
        parameters,
        context,
        initial_state,
        initialization,
        freezes,
        tuple(authority(suite, case, role) for role in roles),
    )

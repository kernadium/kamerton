"""Exact family protocol metadata projections; no producer admission or numerical implementation."""

import hashlib
import struct
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any, Protocol, TypedDict, Unpack, cast

import rfc8785
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
)
from kamerton_canonical.runner.protocol.consumed_versions import ConsumedVersions
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_python_shared.configuration.metadata import ParameterDescriptor


class ContentArtifactReference(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def contract_id(self) -> str: ...

    @property
    def media_type(self) -> str: ...

    @property
    def byte_count(self) -> str: ...

    @property
    def sha256(self) -> str: ...


class _OutputDeclaration(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def contract_id(self) -> str: ...

    @property
    def media_type(self) -> str: ...

    @property
    def path(self) -> str: ...


class OutputReferenceArguments(TypedDict):
    name: str
    contract_id: str
    media_type: str
    path: str
    byte_count: str
    sha256: str


class OutputReferenceConstructor[Reference](Protocol):
    def __call__(self, **fields: Unpack[OutputReferenceArguments]) -> Reference: ...


def payload_output_reference[Reference](
    declaration: _OutputDeclaration,
    payload: bytes,
    construct: OutputReferenceConstructor[Reference],
) -> Reference:
    """Bind exact captured bytes through the native reference DTO constructor."""

    return construct(
        name=declaration.name,
        contract_id=declaration.contract_id,
        media_type=declaration.media_type,
        path=declaration.path,
        byte_count=str(len(payload)),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def declared_output_reference[Reference](
    request: ParsedRequest,
    name: str,
    payload: bytes,
    construct: OutputReferenceConstructor[Reference],
) -> Reference:
    declaration = next(item for item in request.expected_outputs if item.name == name)
    return payload_output_reference(declaration, payload, construct)


class _OptimizerStateRecord(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def payload(self) -> bytes: ...


class _TensorRecordExtent(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dtype_code(self) -> int: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def payload_offset_bytes(self) -> int: ...

    @property
    def payload_byte_count(self) -> int: ...


class _ProducerFacts(Protocol):
    @property
    def consumed_versions(self) -> ConsumedVersions: ...

    @property
    def producer(self) -> dict[str, object]: ...


def project_gradient_snapshot(
    request: ParsedRequest,
    gradient: tuple[RequestArtifactReference, bytes],
    project: Callable[
        [tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]]], dict[str, object]
    ],
) -> dict[str, object]:
    """Require the exact retained role before projecting the original native producer phase."""

    if gradient[0].name != "gradient_snapshot":
        raise ValueError("gradient snapshot requires its exact payload role")
    return project((request, request.verb, request.inputs))


def project_captured_gradient_snapshot[Configuration, Facts, Parameters](
    request: ParsedRequest,
    gradient: tuple[RequestArtifactReference, bytes],
    context: tuple[Configuration, Facts, Parameters],
    phase_snapshot: Callable[
        [
            tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
            Configuration,
            Facts,
            Parameters,
            tuple[RequestArtifactReference, bytes],
        ],
        dict[str, object],
    ],
) -> dict[str, object]:
    """Bind captured configuration/producer/parameter facts to the exact existing phase."""

    configuration, facts, parameters = context
    return project_gradient_snapshot(
        request,
        gradient,
        lambda phase: phase_snapshot(phase, configuration, facts, parameters, gradient),
    )


@dataclass(frozen=True, slots=True)
class ProducerFactsFields:
    """Measured facts only; each engine samples, reauthenticates and seals its own instance."""

    producer: dict[str, object]
    consumed_versions: ConsumedVersions


class _ParameterIdentity(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def parameter_fingerprint(self) -> str: ...


class _StateDumpPayloads(Protocol):
    @property
    def state_tensorpack_bytes(self) -> bytes: ...

    @property
    def neuron_reset_generation_ledger_bytes(self) -> bytes: ...

    @property
    def descriptor_bytes(self) -> bytes: ...


class _CapturedStateDump(Protocol):
    @property
    def payloads(self) -> _StateDumpPayloads: ...


def retain_initial_state_dump(
    payloads: dict[str, bytes],
    state_payload: bytes,
    captured: _CapturedStateDump,
    mismatch_message: str,
) -> dict[str, bytes]:
    """Retain actual native dump bytes only after the original exact initial-state join."""

    if captured.payloads.state_tensorpack_bytes != state_payload:
        raise RuntimeError(mismatch_message)
    payloads["initial_neuron_reset_ledger"] = captured.payloads.neuron_reset_generation_ledger_bytes
    payloads["initial_optimizer_state"] = captured.payloads.descriptor_bytes
    return payloads


def finish_initial_training_lineage(
    payloads: dict[str, bytes],
    state_payload: bytes,
    read_lineage: Callable[[], bytes],
    capture_dump: Callable[[NeuronResetGenerationLedger], _CapturedStateDump],
    mismatch_message: str,
) -> dict[str, bytes]:
    """Join actual native initial bytes to their empty ledger and descriptor."""

    payloads["initial_optimizer_state_tensorpack"] = state_payload
    lineage = read_lineage()
    payloads["initialization_record"] = lineage
    ledger = create_neuron_reset_generation_ledger_root(hashlib.sha256(lineage).hexdigest())
    return retain_initial_state_dump(
        payloads, state_payload, capture_dump(ledger), mismatch_message
    )


def optimizer_update_count(
    records: Iterable[_OptimizerStateRecord], refusal: Callable[[str], Exception]
) -> int:
    """Read the already-authenticated UINT64 record, retaining its overflow refusal."""

    count: int = struct.unpack(
        "<Q", next(item for item in records if item.name == "optimizer_state.update_count").payload
    )[0]
    if count == (1 << 64) - 1:  # Contract: OPT-STATE-001 unsigned-64 successful-apply count.
        raise refusal("optimizer update_count would overflow UINT64")
    return count


def require_gradient_generation(
    gradient_generation: str,
    descriptor_generation: str,
    refusal: Callable[[str], Exception],
) -> None:
    """Compare caller-authenticated generation facts; never obtain or admit native state."""

    if gradient_generation != descriptor_generation:
        raise refusal("gradient source generation differs from the optimizer descriptor")


def require_later_optimizer_generation(
    generation: str,
    parameter_fingerprint: str,
    initialization_generation: str,
    refusal: Callable[[str], Exception],
) -> None:
    """Retain the existing distinct-transaction check over already-authenticated facts."""

    if generation in (parameter_fingerprint, initialization_generation):
        raise refusal(
            "later optimizer state requires a distinct authenticated transaction generation"
        )


def content_identity(reference: ContentArtifactReference) -> dict[str, str]:
    """Remove only the relocatable path from an already authenticated reference."""
    return {
        "name": reference.name,
        "contract_id": reference.contract_id,
        "media_type": reference.media_type,
        "byte_count": reference.byte_count,
        "sha256": reference.sha256,
    }


def optimizer_apply_provenance(
    source_configuration_sha256: str,
    before: Callable[[], dict[str, object]],
    after: Callable[[], dict[str, object]],
    freeze_reference: ContentArtifactReference,
) -> dict[str, object]:
    """Project native admitted before/after facts in the existing report field order."""

    return {
        "snapshots": [],
        "train_steps": [],
        "selftest": None,
        "source_state_configuration_sha256": source_configuration_sha256,
        "update_evidence": {
            "before": before(),
            "after": after(),
            "freeze_selection_artifact_identity": content_identity(freeze_reference),
        },
    }


def source_transaction_identity(
    input_reference: ContentArtifactReference,
    target_reference: ContentArtifactReference,
    domain: bytes,
) -> str:
    """Preserve original source roles and the caller's exact engine-owned domain."""
    if input_reference.name != "input" or target_reference.name != "target":
        raise ValueError("source transaction requires the exact input and target roles")
    source = content_identity(input_reference)
    target = content_identity(target_reference)
    projection = rfc8785.dumps({"input": source, "target": target})
    return hashlib.sha256(domain + projection).hexdigest()


def parameter_inventory_sha256(plan: Iterable[ParameterDescriptor]) -> str:
    """Hash the same ordered shape/name/role projection, without selecting its plan."""
    projection = [
        {
            "name": item.name.canonical_name,
            "shape": [str(value) for value in item.shape.dimensions],
            "kind": item.kind,
            "graph_role": item.graph_role,
            "block_ordinal": None if item.block_ordinal is None else str(item.block_ordinal),
        }
        for item in plan
    ]
    return hashlib.sha256(rfc8785.dumps(projection)).hexdigest()


def payload_inventory_identity(
    reference: ContentArtifactReference, extents: Iterable[_TensorRecordExtent]
) -> dict[str, object]:
    """Project the caller's authenticated physical inventory, never read or admit a pack."""

    records = [
        {
            "name": item.name,
            "dtype_code": item.dtype_code,
            "shape_dimensions": [str(value) for value in item.shape],
            "payload_offset_bytes": str(item.payload_offset_bytes),
            "payload_byte_count": str(item.payload_byte_count),
        }
        for item in extents
    ]
    return {
        "artifact": content_identity(reference),
        "records": records,
        "records_sha256": hashlib.sha256(rfc8785.dumps(cast(Any, records))).hexdigest(),
    }


@dataclass(frozen=True, slots=True)
class PayloadInventoryReader[Budget]:
    """Join the native inventory parser/budget to the one family wire-identity projection."""

    read_inventory: Callable[[bytes, str, Budget], Iterable[_TensorRecordExtent]]
    resource_budget: Budget

    def read(self, reference: RequestArtifactReference, payload: bytes) -> dict[str, object]:
        """Read exact retained payload bytes before projecting their physical record inventory."""

        return payload_inventory_identity(
            reference, self.read_inventory(payload, reference.sha256, self.resource_budget)
        )


@dataclass(frozen=True, slots=True)
class PhaseSnapshotReaders:
    """Native read-only projections, invoked in the existing phase record's field order."""

    configuration_sha256: Callable[[], str]
    parameter_inventory: Callable[[], str]
    resolved_execution: Callable[[ParsedRequest], RequestedExecution]
    payload_inventory: Callable[[RequestArtifactReference, bytes], dict[str, object]]


def project_phase_snapshot(
    phase: tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
    facts: _ProducerFacts,
    parameters: _ParameterIdentity,
    payload: tuple[RequestArtifactReference, bytes],
    readers: PhaseSnapshotReaders,
) -> dict[str, object]:
    """Render existing phase metadata in its original order from native authenticated facts.

    The native callbacks retain configuration, inventory, execution and payload admission.
    This renderer neither obtains live state nor selects an engine execution route.
    """

    if payload[0].name not in ("activation_cache", "gradient_snapshot"):
        raise ValueError("unknown phase payload role")
    cache = payload[0].name == "activation_cache"
    request, producer_verb, references = phase
    source = {reference.name: reference for reference in references}
    role = "activation_cache" if cache else "gradient_snapshot"
    return {
        **facts.consumed_versions.document(),
        "configuration_sha256": readers.configuration_sha256(),
        "parameter_inventory_sha256": readers.parameter_inventory(),
        "parameter_generation_id": parameters.parameter_generation_id,
        "parameter_fingerprint_sha256": parameters.parameter_fingerprint,
        "optimizer_state_identity": None,
        "prng_identity": None,
        "input_artifact_identities": [content_identity(source["input"])],
        "target_artifact_identity": None if cache else content_identity(source["target"]),
        "execution_identities": {
            "requested_execution": asdict(request.requested_execution),
            "resolved_execution": asdict(readers.resolved_execution(request)),
        },
        "producer_identity": facts.producer,
        "snapshot_identity": {
            "producer_verb": producer_verb,
            "phase": "forward" if cache else "backward",
            "type": role + "_v1",
            "payload_artifact_name": role,
        },
        "payload_inventory_identity": readers.payload_inventory(*payload),
    }


@dataclass(frozen=True, slots=True)
class TransactionIdentityPolicy[Configuration, Budget]:
    """Bind engine-owned domain, configuration, and inventory readers once per runner."""

    source_domain: bytes
    configuration_sha256: Callable[[Configuration], str]
    parameter_plan: Callable[[Configuration], Iterable[ParameterDescriptor]]
    resolved_execution: Callable[[ParsedRequest], RequestedExecution]
    read_inventory: Callable[[bytes, str, Budget], Iterable[_TensorRecordExtent]]
    artifact_budget: Callable[[Configuration, str], Budget]

    def source_transaction_identity(
        self,
        input_reference: RequestArtifactReference,
        target_reference: RequestArtifactReference,
    ) -> str:
        return source_transaction_identity(input_reference, target_reference, self.source_domain)

    def inventory_sha256(self, configuration: Configuration) -> str:
        return parameter_inventory_sha256(self.parameter_plan(configuration))

    def phase_snapshot_identity(
        self,
        phase: tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
        configuration: Configuration,
        facts: _ProducerFacts,
        parameters: _ParameterIdentity,
        payload: tuple[RequestArtifactReference, bytes],
    ) -> dict[str, object]:
        """Bind one native forward-cache or gradient payload to its complete producer phase."""

        return project_phase_snapshot(
            phase,
            facts,
            parameters,
            payload,
            PhaseSnapshotReaders(
                lambda: self.configuration_sha256(configuration),
                lambda: self.inventory_sha256(configuration),
                self.resolved_execution,
                PayloadInventoryReader(
                    self.read_inventory, self.artifact_budget(configuration, payload[0].name)
                ).read,
            ),
        )


__all__ = [
    "PhaseSnapshotReaders",
    "TransactionIdentityPolicy",
    "content_identity",
    "optimizer_apply_provenance",
    "optimizer_update_count",
    "parameter_inventory_sha256",
    "payload_inventory_identity",
    "project_phase_snapshot",
    "require_gradient_generation",
    "require_later_optimizer_generation",
    "retain_initial_state_dump",
    "source_transaction_identity",
]

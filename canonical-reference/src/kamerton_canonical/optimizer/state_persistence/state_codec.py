"""Complete authenticated optimizer-state load and dump operations.

Every optimizer state operation builds a complete private nonaliasing candidate, authenticates all
of it before return, and leaves one atomic adoption to its caller. Refusal exposes no partial state.
The operation-result records in this module are not persisted identities and have no wire codec.
"""

import hmac
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import final

from ...configuration import (
    OptimizerConfiguration,
    OptimizerStateCompatibility,
    first_optimizer_state_compatibility_difference,
    optimizer_state_compatibility_sha256,
)
from ...data_type import FloatTensor
from ...tensorpack import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    decode_tensorpack,
    encode_tensorpack,
)
from ..neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from ..neuron_reset.neuron_reset_ledger_stream import neuron_reset_generation_ledger_stream_identity
from ..ports import (
    OptimizerError,
    OptimizerParameterPlan,
    OptimizerParameterRegistryPort,
    _require_sha256,
    authenticate_optimizer_parameter_registry,
)
from ..update.core import (
    OptimizerState,
    _authenticate_optimizer_state,
    _validated_optimizer_configuration,
)
from .state_artifact import (
    MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
    payload_identity,
)
from .state_records import optimizer_state_from_records, optimizer_state_records
from .state_resource_budget import optimizer_state_resource_budget


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateAndLedger:
    """Carry one complete non-persisted optimizer-state adoption candidate."""

    optimizer_state: OptimizerState
    neuron_reset_generation_ledger: NeuronResetGenerationLedger
    source_configuration_sha256: str

    def __post_init__(self) -> None:
        if type(self.optimizer_state) is not OptimizerState:
            raise OptimizerError("optimizer_state must be an exact OptimizerState")
        if type(self.neuron_reset_generation_ledger) is not NeuronResetGenerationLedger:
            raise OptimizerError("neuron_reset_generation_ledger must use its exact record type")
        _require_sha256(
            self.source_configuration_sha256,
            "source configuration",
            OptimizerError,
        )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateArtifactPayloads:
    """Compatibility adapter for three tiny resident canonical payloads."""

    descriptor_bytes: bytes
    state_tensorpack_bytes: bytes
    neuron_reset_generation_ledger_bytes: bytes

    def __post_init__(self) -> None:
        for role, payload in (
            ("descriptor_bytes", self.descriptor_bytes),
            ("state_tensorpack_bytes", self.state_tensorpack_bytes),
            (
                "neuron_reset_generation_ledger_bytes",
                self.neuron_reset_generation_ledger_bytes,
            ),
        ):
            if type(payload) is not bytes or not payload:
                raise OptimizerError(f"{role} must be nonempty exact bytes")
            maximum = (
                MAXIMUM_REGISTERED_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT
                if role == "descriptor_bytes"
                else WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT
            )
            if len(payload) > maximum:
                raise OptimizerError(f"{role} exceeds its whole-bytes adapter limit")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerStateBindings:
    """Bind live configuration and parameter authorities to one codec operation."""

    parameter_plan: OptimizerParameterPlan
    optimizer_configuration: OptimizerConfiguration
    optimizer_state_compatibility: OptimizerStateCompatibility
    configuration_digest: str
    parameter_registry: Mapping[str, FloatTensor]
    parameter_registry_port: OptimizerParameterRegistryPort


def _snapshot_bindings(value: object) -> OptimizerStateBindings:
    if type(value) is not OptimizerStateBindings:
        raise OptimizerError("bindings must be an exact OptimizerStateBindings")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("bindings must be a complete OptimizerStateBindings") from error


def _snapshot_payloads(value: object) -> OptimizerStateArtifactPayloads:
    if type(value) is not OptimizerStateArtifactPayloads:
        raise OptimizerError("payloads must be an exact OptimizerStateArtifactPayloads")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError(
            "payloads must be a complete OptimizerStateArtifactPayloads"
        ) from error


def _snapshot_candidate(value: object) -> OptimizerStateAndLedger:
    if type(value) is not OptimizerStateAndLedger:
        raise OptimizerError("candidate must be an exact OptimizerStateAndLedger")
    try:
        return replace(value)
    except AttributeError as error:
        raise OptimizerError("candidate must be a complete OptimizerStateAndLedger") from error


def _context(
    bindings: OptimizerStateBindings,
) -> tuple[str, str, OptimizerConfiguration, OptimizerStateCompatibility]:
    checked_configuration_digest = _require_sha256(
        bindings.configuration_digest,
        "configuration digest",
        OptimizerError,
    )
    optimizer_configuration = _validated_optimizer_configuration(bindings.optimizer_configuration)
    compatibility = bindings.optimizer_state_compatibility
    if type(compatibility) is not OptimizerStateCompatibility:
        raise OptimizerError(
            "optimizer_state_compatibility must use its exact configuration record"
        )
    if compatibility.optimizer_variant != optimizer_configuration.optimizer_variant:
        raise OptimizerError(
            "live optimizer-state compatibility variant disagrees with configuration"
        )
    if (
        compatibility.beta_one != optimizer_configuration.beta_one
        or compatibility.beta_two != optimizer_configuration.beta_two
    ):
        raise OptimizerError(
            "live optimizer-state compatibility beta values disagree with configuration"
        )
    if compatibility.momentum != optimizer_configuration.momentum:
        raise OptimizerError(
            "live optimizer-state compatibility momentum disagrees with configuration"
        )
    optimizer_state_compatibility_sha256(compatibility)
    _, parameter_generation_id, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=bindings.parameter_plan,
        registry=bindings.parameter_registry,
        registry_port=bindings.parameter_registry_port,
    )
    return (
        checked_configuration_digest,
        parameter_generation_id,
        optimizer_configuration,
        compatibility,
    )


def _require_live_compatibility(
    descriptor: OptimizerStateArtifact,
    live: OptimizerStateCompatibility,
) -> None:
    difference = first_optimizer_state_compatibility_difference(
        descriptor.optimizer_state_compatibility,
        live,
    )
    if difference is not None:
        raise OptimizerError(f"persisted optimizer state is incompatible at field {difference}")


def _matches_payload(
    *,
    payload: bytes,
    expected_byte_count: int,
    expected_sha256: str,
    sha256: Callable[[bytes], str],
    role: str,
) -> None:
    _matches_payload_count(
        payload=payload,
        expected_byte_count=expected_byte_count,
        role=role,
    )
    checked_sha256 = _require_sha256(expected_sha256, role, OptimizerError)
    if not hmac.compare_digest(sha256(payload), checked_sha256):
        raise OptimizerError(f"{role} SHA-256 mismatch")


def _matches_payload_count(*, payload: bytes, expected_byte_count: int, role: str) -> None:
    if type(payload) is not bytes:
        raise OptimizerError(f"{role} must be exact bytes")
    if type(expected_byte_count) is not int or expected_byte_count < 1:
        raise OptimizerError(f"{role} byte count must be a positive exact integer")
    if len(payload) != expected_byte_count:
        raise OptimizerError(f"{role} byte count mismatch")


def load_state(
    *,
    bindings: OptimizerStateBindings,
    payloads: OptimizerStateArtifactPayloads,
    descriptor_byte_count: int,
    descriptor_sha256: str,
) -> OptimizerStateAndLedger:
    """Authenticate both persisted payloads before returning one complete state candidate."""

    bindings = _snapshot_bindings(bindings)
    payloads = _snapshot_payloads(payloads)
    descriptor = decode_optimizer_state_artifact(
        payloads.descriptor_bytes,
        expected_byte_count=descriptor_byte_count,
        expected_sha256=descriptor_sha256,
    )
    _, parameter_generation_id, optimizer_configuration, live_compatibility = _context(bindings)
    _require_live_compatibility(descriptor, live_compatibility)
    if descriptor.parameter_generation_id != parameter_generation_id:
        raise OptimizerError("persisted optimizer state parameter generation mismatch")
    _matches_payload_count(
        payload=payloads.state_tensorpack_bytes,
        expected_byte_count=descriptor.state_tensorpack.byte_count,
        role="state TensorPack",
    )
    _matches_payload(
        payload=payloads.neuron_reset_generation_ledger_bytes,
        expected_byte_count=descriptor.neuron_reset_generation_ledger.byte_count,
        expected_sha256=descriptor.neuron_reset_generation_ledger.sha256,
        sha256=neuron_reset_generation_ledger_sha256,
        role="neuron reset generation ledger",
    )
    records = decode_tensorpack(
        payloads.state_tensorpack_bytes,
        expected_sha256=descriptor.state_tensorpack.sha256,
        resource_budget=optimizer_state_resource_budget(
            bindings.parameter_plan, descriptor.optimizer_variant
        ),
    )
    ledger = decode_neuron_reset_generation_ledger(
        bindings.parameter_plan,
        payloads.neuron_reset_generation_ledger_bytes,
    )
    state = optimizer_state_from_records(
        bindings.parameter_plan,
        records,
        optimizer_variant=descriptor.optimizer_variant,
        parameter_generation_id=parameter_generation_id,
    )
    authenticated_state = _authenticate_optimizer_state(
        parameter_plan=bindings.parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=state,
    )
    return OptimizerStateAndLedger(
        optimizer_state=authenticated_state.optimizer_state,
        neuron_reset_generation_ledger=ledger,
        source_configuration_sha256=descriptor.configuration_sha256,
    )


def dump_state(
    *, bindings: OptimizerStateBindings, candidate: OptimizerStateAndLedger
) -> OptimizerStateArtifactPayloads:
    """Build and self-validate named canonical payloads without publishing them."""

    bindings = _snapshot_bindings(bindings)
    candidate = _snapshot_candidate(candidate)
    _, parameter_generation_id, optimizer_configuration, live_compatibility = _context(bindings)
    authenticated_state = _authenticate_optimizer_state(
        parameter_plan=bindings.parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=candidate.optimizer_state,
    )
    state_budget = optimizer_state_resource_budget(
        bindings.parameter_plan, authenticated_state.optimizer_state.optimizer_variant
    )
    if state_budget.maximum_file_byte_count > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        raise OptimizerError("state TensorPack exceeds the whole-bytes adapter limit")
    ledger_identity = neuron_reset_generation_ledger_stream_identity(
        bindings.parameter_plan,
        candidate.neuron_reset_generation_ledger,
    )
    if ledger_identity.byte_count > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        raise OptimizerError("neuron reset ledger exceeds the whole-bytes adapter limit")
    ledger_bytes = encode_neuron_reset_generation_ledger(
        bindings.parameter_plan,
        candidate.neuron_reset_generation_ledger,
    )
    state_tensorpack_bytes = encode_tensorpack(
        optimizer_state_records(bindings.parameter_plan, authenticated_state.optimizer_state)
    )
    descriptor = OptimizerStateArtifact(
        configuration_sha256=candidate.source_configuration_sha256,
        optimizer_state_compatibility=live_compatibility,
        optimizer_state_compatibility_sha256=optimizer_state_compatibility_sha256(
            live_compatibility
        ),
        optimizer_variant=authenticated_state.optimizer_state.optimizer_variant,
        parameter_generation_id=parameter_generation_id,
        state_tensorpack=payload_identity(state_tensorpack_bytes),
        neuron_reset_generation_ledger=payload_identity(ledger_bytes),
    )
    descriptor_bytes = encode_optimizer_state_artifact(descriptor)
    payloads = OptimizerStateArtifactPayloads(
        descriptor_bytes=descriptor_bytes,
        state_tensorpack_bytes=state_tensorpack_bytes,
        neuron_reset_generation_ledger_bytes=ledger_bytes,
    )
    load_state(
        bindings=OptimizerStateBindings(
            parameter_plan=bindings.parameter_plan,
            optimizer_configuration=optimizer_configuration,
            optimizer_state_compatibility=live_compatibility,
            configuration_digest=bindings.configuration_digest,
            parameter_registry=bindings.parameter_registry,
            parameter_registry_port=bindings.parameter_registry_port,
        ),
        payloads=payloads,
        descriptor_byte_count=len(payloads.descriptor_bytes),
        descriptor_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
    )
    return payloads


__all__ = [
    "OptimizerStateAndLedger",
    "OptimizerStateArtifactPayloads",
    "OptimizerStateBindings",
    "dump_state",
    "load_state",
]

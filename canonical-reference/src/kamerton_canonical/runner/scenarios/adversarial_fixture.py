"""Authenticated SCEN-001 1-adv raw fixture and stable-form failure certificate."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast, final

import numpy as np

from ...configuration import ModelConfiguration
from ...data_type import ClassTensor, FloatTensor, immutable_float_tensor
from ...diagnostics.adversarial_certificate import CertificateEvidence, encode_failure_certificate
from ...engine import parameter_specs
from ...engine.inference import CachedForwardRequest, ForwardNumericRequest, forward
from ...engine.training import BackwardRequest, backward
from ...errors import CanonicalReferenceError
from ...tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)
from ..artifacts.artifact_records import parameter_records, parameters_from_records
from .scenario_generation import ScenarioDefinition, scenario_definition

_HOSTILE_INPUT_SHA256: Final = "6cb76b07847bb4564886fb2e88f5a058ac0dadc71990ab5c2f8cf2e4007a7294"
_HOSTILE_PARAMETERS_SHA256: Final = (
    "0f61f075a4499834b2a2b5d618090acf9a49913873b7b107ccfe3df862466cfd"
)
_HOSTILE_TARGET_SHA256: Final = "d6cba4ce5d0ed07145cdd0e3ddc3b43ae6b4dc590c92b81685f44fe3b589ebb8"
_SHA256_LENGTH: Final = 64
_LOWER_HEXADECIMAL: Final = frozenset("0123456789abcdef")


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_LENGTH
        or any(character not in _LOWER_HEXADECIMAL for character in value)
    ):
        raise CanonicalReferenceError(f"{role} must be a lowercase SHA-256")
    return value


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ContentAddressedArtifact:
    """Bind immutable raw TensorPack or certificate bytes to a complete-file identity."""

    role: str
    payload: bytes
    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        if self.role not in ("input", "parameters", "target", "failure_certificate"):
            raise CanonicalReferenceError("content-addressed artifact role is unsupported")
        if type(self.payload) is not bytes or type(self.byte_count) is not int:
            raise CanonicalReferenceError(
                "content-addressed artifact needs immutable bytes and count"
            )
        _require_sha256(self.sha256, f"{self.role} SHA-256")
        if len(self.payload) != self.byte_count:
            raise CanonicalReferenceError(f"{self.role} byte count mismatch")
        if not hmac.compare_digest(hashlib.sha256(self.payload).hexdigest(), self.sha256):
            raise CanonicalReferenceError(f"{self.role} SHA-256 mismatch")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CertifiedAdversarialFixture:
    """Carry authenticated raw fixture bytes and their recomputable failure certificate."""

    definition: ScenarioDefinition
    input_data: FloatTensor
    parameters: Mapping[str, FloatTensor]
    target: ClassTensor
    input_artifact: ContentAddressedArtifact
    parameter_artifact: ContentAddressedArtifact
    target_artifact: ContentAddressedArtifact
    configuration_sha256: str
    certificate_artifact: ContentAddressedArtifact


def _artifact(role: str, payload: bytes) -> ContentAddressedArtifact:
    return ContentAddressedArtifact(
        role=role,
        payload=payload,
        byte_count=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _raw_parameters(configuration: ModelConfiguration) -> dict[str, FloatTensor]:
    parameters = {
        spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in parameter_specs(configuration)
    }
    parameters["input_projection.weight"][:] = np.eye(64, dtype=np.float32)
    for scale_name in (
        "blocks.00000000.normalization_scale",
        "blocks.00000001.normalization_scale",
        "final_normalization.normalization_scale",
    ):
        parameters[scale_name][:] = np.float32(1.0)
    gate_weight = parameters["blocks.00000000.gate_projection.weight"]
    output_weight = parameters["output_projection.weight"]
    # Derived: 7.15625 * 107.5 = 769.296875, whose bf16 RNE store is exactly 768.
    gate_weight[0, 0], gate_weight[1, 0] = np.float32(-107.5), np.float32(107.5)
    output_weight[0, 0], output_weight[1, 0] = np.float32(-107.5), np.float32(107.5)
    return parameters


def _raw_artifacts(
    configuration: ModelConfiguration,
) -> tuple[ContentAddressedArtifact, ContentAddressedArtifact, ContentAddressedArtifact]:
    input_data = np.zeros((4, 64), dtype=np.float32)
    # Derived: one nonzero coordinate divided over width 64 gives the four required mean squares.
    input_data[:, 0] = np.asarray((0.0, 2.0**-8, 2.0**-7, 2.0**-6), dtype=np.float32)
    target = np.zeros((4,), dtype=np.uint32)
    input_payload = encode_tensorpack(
        (
            TensorRecord(
                name="input",
                dtype=TensorDType.FP32,
                shape=input_data.shape,
                payload=input_data.astype("<f4", copy=False).tobytes(order="C"),
            ),
        )
    )
    parameter_payload = encode_tensorpack(
        parameter_records(configuration, _raw_parameters(configuration))
    )
    target_payload = encode_tensorpack(
        (
            TensorRecord(
                name="target",
                dtype=TensorDType.UINT32,
                shape=target.shape,
                payload=target.astype("<u4", copy=False).tobytes(order="C"),
            ),
        )
    )
    return (
        _artifact("input", input_payload),
        _artifact("parameters", parameter_payload),
        _artifact("target", target_payload),
    )


def _records(artifact: ContentAddressedArtifact, *, tensor_count: int) -> tuple[TensorRecord, ...]:
    return decode_tensorpack(
        artifact.payload,
        expected_sha256=artifact.sha256,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=artifact.byte_count,
            maximum_tensor_count=tensor_count,
            maximum_total_payload_byte_count=artifact.byte_count,
        ),
    )


def _decode_raw_fixture(
    configuration: ModelConfiguration,
    input_artifact: ContentAddressedArtifact,
    parameter_artifact: ContentAddressedArtifact,
    target_artifact: ContentAddressedArtifact,
) -> tuple[FloatTensor, Mapping[str, FloatTensor], ClassTensor]:
    input_records = _records(input_artifact, tensor_count=1)
    target_records = _records(target_artifact, tensor_count=1)
    parameter_values = parameters_from_records(
        configuration,
        _records(parameter_artifact, tensor_count=len(parameter_specs(configuration))),
    )
    input_record, target_record = input_records[0], target_records[0]
    if (
        input_record.name != "input"
        or input_record.dtype is not TensorDType.FP32
        or input_record.shape != (4, 64)
        or target_record.name != "target"
        or target_record.dtype is not TensorDType.UINT32
        or target_record.shape != (4,)
    ):
        raise CanonicalReferenceError("hostile raw input or target TensorPack contract mismatch")
    input_data = cast(
        FloatTensor, np.frombuffer(input_record.payload, dtype="<f4").reshape(input_record.shape)
    )
    target = cast(
        ClassTensor, np.frombuffer(target_record.payload, dtype="<u4").reshape(target_record.shape)
    )
    return input_data, MappingProxyType(parameter_values), target


def _require_pinned_raw_identities(
    input_artifact: ContentAddressedArtifact,
    parameter_artifact: ContentAddressedArtifact,
    target_artifact: ContentAddressedArtifact,
) -> None:
    identities = (
        (input_artifact.sha256, _HOSTILE_INPUT_SHA256),
        (parameter_artifact.sha256, _HOSTILE_PARAMETERS_SHA256),
        (target_artifact.sha256, _HOSTILE_TARGET_SHA256),
    )
    if any(observed != expected for observed, expected in identities):
        raise CanonicalReferenceError("hostile raw artifact bytes drifted from the SCEN-001 KAT")


def _logical_fixture_matches(
    fixture: CertifiedAdversarialFixture, rebuilt: CertifiedAdversarialFixture
) -> bool:
    same_registry = tuple(fixture.parameters) == tuple(rebuilt.parameters) and all(
        fixture.parameters[name].tobytes(order="C") == rebuilt.parameters[name].tobytes(order="C")
        for name in rebuilt.parameters
    )
    return (
        fixture.input_data.tobytes(order="C") == rebuilt.input_data.tobytes(order="C")
        and fixture.target.tobytes(order="C") == rebuilt.target.tobytes(order="C")
        and same_registry
    )


def _certify(
    *,
    input_artifact: ContentAddressedArtifact,
    parameter_artifact: ContentAddressedArtifact,
    target_artifact: ContentAddressedArtifact,
    configuration_sha256: str,
) -> CertifiedAdversarialFixture:
    definition = scenario_definition("1-adv")
    configuration = definition.graph_configuration
    input_data, parameters, target = _decode_raw_fixture(
        configuration, input_artifact, parameter_artifact, target_artifact
    )
    forward_result = forward(
        configuration,
        definition.workload_configuration,
        parameters,
        input_data,
        CachedForwardRequest(
            "scen001-1-adv",
            configuration_sha256,
            ForwardNumericRequest(numeric_mode="bf16", capture_numeric_trace=True),
        ),
    )
    backward_result = backward(
        configuration,
        definition.workload_configuration,
        parameters,
        forward_result,
        BackwardRequest(target, configuration_sha256),
    )
    artifacts = (input_artifact, parameter_artifact, target_artifact)
    certificate_payload = encode_failure_certificate(
        CertificateEvidence(
            configuration=configuration,
            artifact_identities=tuple(
                (artifact.role, artifact.byte_count, artifact.sha256) for artifact in artifacts
            ),
            forward_result=forward_result,
            target=target,
            backward_result=backward_result,
        )
    )
    return CertifiedAdversarialFixture(
        definition=definition,
        input_data=immutable_float_tensor(input_data),
        parameters=parameters,
        target=target,
        input_artifact=input_artifact,
        parameter_artifact=parameter_artifact,
        target_artifact=target_artifact,
        configuration_sha256=configuration_sha256,
        certificate_artifact=_artifact("failure_certificate", certificate_payload),
    )


def build_certified_adversarial_fixture(
    *, configuration_sha256: str
) -> CertifiedAdversarialFixture:
    """Build raw, non-PRNG 1-adv bytes and certify actual canonical bf16 execution."""

    checked_configuration_sha256 = _require_sha256(configuration_sha256, "configuration_sha256")
    configuration = scenario_definition("1-adv").graph_configuration
    input_artifact, parameter_artifact, target_artifact = _raw_artifacts(configuration)
    _require_pinned_raw_identities(input_artifact, parameter_artifact, target_artifact)
    return _certify(
        input_artifact=input_artifact,
        parameter_artifact=parameter_artifact,
        target_artifact=target_artifact,
        configuration_sha256=checked_configuration_sha256,
    )


def validate_certified_adversarial_fixture(fixture: CertifiedAdversarialFixture) -> None:
    """Recompute raw decoding, graph evidence, and certificate bytes from authenticated inputs."""

    if type(fixture) is not CertifiedAdversarialFixture:
        raise CanonicalReferenceError("fixture must be an exact CertifiedAdversarialFixture")
    checked_configuration_sha256 = _require_sha256(
        fixture.configuration_sha256, "configuration_sha256"
    )
    _require_pinned_raw_identities(
        fixture.input_artifact, fixture.parameter_artifact, fixture.target_artifact
    )
    rebuilt = _certify(
        input_artifact=fixture.input_artifact,
        parameter_artifact=fixture.parameter_artifact,
        target_artifact=fixture.target_artifact,
        configuration_sha256=checked_configuration_sha256,
    )
    if not hmac.compare_digest(
        rebuilt.certificate_artifact.payload, fixture.certificate_artifact.payload
    ):
        raise CanonicalReferenceError(
            "hostile failure certificate bytes do not match actual execution"
        )
    if not hmac.compare_digest(
        rebuilt.certificate_artifact.sha256, fixture.certificate_artifact.sha256
    ):
        raise CanonicalReferenceError("hostile failure certificate identity mismatch")
    if fixture.definition != rebuilt.definition:
        raise CanonicalReferenceError("hostile fixture definition drifted from SCEN-001")
    if not _logical_fixture_matches(fixture, rebuilt):
        raise CanonicalReferenceError(
            "hostile decoded tensors drifted from authenticated raw bytes"
        )

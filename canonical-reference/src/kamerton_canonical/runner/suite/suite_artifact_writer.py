"""Content-addressed artifact writing shared by case and suite assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, final

from ...errors import CanonicalReferenceError
from ..artifacts.content_store import ContentAddressedBundle
from ..protocol.artifact_identity import ArtifactProvenance, ArtifactReference, GenerationIdentity
from .suite_case_material import GraphEvidenceMaterial

CONFIGURATION_CONTRACT: Final = "kamerton:configuration:1.0"
CONFIGURATION_MEDIA_TYPE: Final = "application/vnd.kamerton.configuration.v1+json"
TENSORPACK_CONTRACT: Final = "kamerton:tensorpack:1.0"
TENSORPACK_MEDIA_TYPE: Final = "application/vnd.kamerton.tensorpack.v1"
GOLDEN_CONTRACT: Final = "kamerton:golden:1.0"
PROTOCOL_CONTRACT: Final = "kamerton:engine_protocol:1.0"
OPTIMIZER_STATE_CONTRACT: Final = "kamerton:optimizer_state:1.0"
TOLERANCE_CONTRACT: Final = "kamerton:tolerance:1.0"
JSON_MEDIA_TYPE: Final = "application/json"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class EncodedToleranceArtifact:
    """Carry bytes produced only by the approved typed tolerance codecs."""

    role: str
    payload: bytes
    input_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.role) is not str or not self.role.endswith("_tolerance"):
            raise CanonicalReferenceError("typed tolerance artifact role must end in _tolerance")
        if type(self.payload) is not bytes or not self.payload:
            raise CanonicalReferenceError("typed tolerance artifact payload must be nonempty bytes")


@final
class SuiteObjectWriter:
    """Add content objects while retaining their first emission order and references."""

    def __init__(
        self,
        generation_identity: GenerationIdentity,
    ) -> None:
        self.bundle = ContentAddressedBundle()
        self._generation_identity = generation_identity
        self._references: dict[str, ArtifactReference] = {}
        self._emission_order: list[str] = []

    def add(
        self,
        payload: bytes,
        *,
        role: str,
        contract_id: str,
        media_type: str,
        input_sha256: tuple[str, ...] = (),
    ) -> ArtifactReference:
        inputs = tuple(
            sorted(
                {
                    *input_sha256,
                },
                key=lambda value: value.encode("utf-8"),
            )
        )
        reference = self.bundle.add_artifact(
            payload,
            role=role,
            contract_id=contract_id,
            media_type=media_type,
            provenance=ArtifactProvenance(
                producer_id=self._generation_identity.generator_id,
                input_files=self._generation_identity.input_files,
                input_sha256=inputs,
            ),
        )
        if reference.path not in self._references:
            self._references[reference.path] = reference
            self._emission_order.append(reference.path)
        return reference

    def references(self) -> tuple[ArtifactReference, ...]:
        return tuple(
            self._references[path]
            for path in sorted(self._references, key=lambda value: value.encode("utf-8"))
        )

    def emission_order(self) -> tuple[str, ...]:
        return tuple(self._emission_order)


def input_digests(*references: ArtifactReference) -> tuple[str, ...]:
    """Return bytewise-sorted unique immediate input identities."""

    return tuple(
        sorted({reference.sha256 for reference in references}, key=lambda value: value.encode())
    )


def add_tensorpack(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    role: str,
    payload: bytes,
    *inputs: ArtifactReference,
) -> ArtifactReference:
    """Retain one typed TensorPack and add it to a case role map."""

    reference = writer.add(
        payload,
        role=role,
        contract_id=TENSORPACK_CONTRACT,
        media_type=TENSORPACK_MEDIA_TYPE,
        input_sha256=input_digests(*inputs),
    )
    artifacts[role] = reference
    return reference


def add_json(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    role: str,
    payload: bytes,
    contract_id: str,
    *inputs: ArtifactReference,
) -> ArtifactReference:
    """Retain one typed canonical-JSON object and add it to a case role map."""

    reference = writer.add(
        payload,
        role=role,
        contract_id=contract_id,
        media_type=JSON_MEDIA_TYPE,
        input_sha256=input_digests(*inputs),
    )
    artifacts[role] = reference
    return reference


def add_graph_evidence(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    evidence: GraphEvidenceMaterial,
    prefix: str,
    *inputs: ArtifactReference,
) -> None:
    """Retain one graph phase with complete conservative immediate-input provenance."""

    qualifier = "observed" if evidence.observed_only else "expected"
    cache = add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_{qualifier}_activation_cache",
        evidence.activation_cache_payload,
        *inputs,
    )
    forward = add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_{qualifier}_forward",
        evidence.forward_output_payload,
        *inputs,
    )
    backward = add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_{qualifier}_backward",
        evidence.backward_output_payload,
        cache,
        *inputs,
    )
    add_tensorpack(
        writer,
        artifacts,
        f"{prefix}_{qualifier}_gradient_snapshot",
        evidence.gradient_snapshot_payload,
        backward,
        *inputs,
    )
    if evidence.forward_pre_round_payload is not None:
        add_tensorpack(
            writer,
            artifacts,
            f"{prefix}_{qualifier}_forward_pre_round",
            evidence.forward_pre_round_payload,
            forward,
            *inputs,
        )
    if evidence.backward_pre_round_payload is not None:
        add_tensorpack(
            writer,
            artifacts,
            f"{prefix}_{qualifier}_backward_pre_round",
            evidence.backward_pre_round_payload,
            backward,
            *inputs,
        )


__all__ = [
    "CONFIGURATION_CONTRACT",
    "CONFIGURATION_MEDIA_TYPE",
    "GOLDEN_CONTRACT",
    "JSON_MEDIA_TYPE",
    "OPTIMIZER_STATE_CONTRACT",
    "PROTOCOL_CONTRACT",
    "TOLERANCE_CONTRACT",
    "EncodedToleranceArtifact",
    "SuiteObjectWriter",
    "add_graph_evidence",
    "add_json",
    "add_tensorpack",
    "input_digests",
]

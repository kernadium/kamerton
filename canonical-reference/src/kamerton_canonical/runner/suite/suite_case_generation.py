"""Assemble authenticated case artifacts while deferring every manifest until last."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from ...errors import CanonicalReferenceError
from ..protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    ArtifactReference,
    CaseManifest,
    GenerationIdentity,
)
from .suite_artifact_writer import (
    CONFIGURATION_CONTRACT,
    GOLDEN_CONTRACT,
    JSON_MEDIA_TYPE,
    TOLERANCE_CONTRACT,
    EncodedToleranceArtifact,
    SuiteObjectWriter,
    add_graph_evidence,
    add_json,
    add_tensorpack,
    input_digests,
)
from .suite_case_material import CaseInputMaterial, GraphEvidenceMaterial
from .suite_records import encode_case_manifest
from .suite_training_artifacts import add_training_artifacts
from .suite_training_generation import TrainingCaseMaterial


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class PendingCaseManifest:
    """Carry a complete case closure before its manifest is allowed to exist."""

    material: CaseInputMaterial
    artifacts: tuple[ArtifactReference, ...]
    comparison_sites: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class FinalizedCaseManifest:
    """Carry a typed manifest and its retained content reference."""

    manifest: CaseManifest
    reference: ArtifactReference


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CaseExecutionMaterial:
    """Group one case's typed inputs, execution, and encoded tolerance assets."""

    material: CaseInputMaterial
    graph: GraphEvidenceMaterial | None
    training: TrainingCaseMaterial | None
    tolerances: tuple[EncodedToleranceArtifact, ...]


def _expected_tolerance_roles(execution: CaseExecutionMaterial) -> tuple[str, ...]:
    if execution.material.definition.roster_id == "4":
        return ()
    if execution.training is None:
        return ("phase01_forward_tolerance", "phase01_backward_tolerance")
    return tuple(
        f"apply{apply.apply_number:02d}_{phase}_tolerance"
        for apply in execution.training.applies
        for phase in ("forward", "backward", "optimizer")
    )


def _base_artifacts(
    writer: SuiteObjectWriter,
    material: CaseInputMaterial,
    runtime_attestation: ArtifactReference,
) -> tuple[
    dict[str, ArtifactReference],
    ArtifactReference,
    ArtifactReference,
    ArtifactReference,
    ArtifactReference,
]:
    artifacts = {"runtime_attestation": runtime_attestation}
    configuration = add_json(
        writer,
        artifacts,
        "configuration",
        material.configuration_payload,
        CONFIGURATION_CONTRACT,
    )
    logical_input = add_tensorpack(
        writer, artifacts, "logical_input", material.logical_input_payload, configuration
    )
    logical_target = add_tensorpack(
        writer, artifacts, "logical_target", material.logical_target_payload, configuration
    )
    effective_input = add_tensorpack(
        writer,
        artifacts,
        "effective_input",
        material.effective_input_payload,
        logical_input,
    )
    effective_target = add_tensorpack(
        writer,
        artifacts,
        "effective_target",
        material.effective_target_payload,
        logical_target,
    )
    initial_parameters = add_tensorpack(
        writer,
        artifacts,
        "initial_parameters",
        material.initial_parameters_payload,
        configuration,
    )
    adversarial = material.adversarial_fixture
    if adversarial is not None:
        raw_references: list[ArtifactReference] = []
        for name, artifact in (
            ("hostile_raw_input", adversarial.input_artifact),
            ("hostile_raw_parameters", adversarial.parameter_artifact),
            ("hostile_raw_target", adversarial.target_artifact),
        ):
            raw_references.append(
                add_tensorpack(writer, artifacts, name, artifact.payload, configuration)
            )
        certificate = writer.add(
            adversarial.certificate_artifact.payload,
            role="failure_certificate",
            contract_id=GOLDEN_CONTRACT,
            media_type=JSON_MEDIA_TYPE,
            input_sha256=input_digests(configuration, *raw_references),
        )
        artifacts[certificate.role] = certificate
    return (
        artifacts,
        configuration,
        effective_input,
        effective_target,
        initial_parameters,
    )


def _add_tolerance_artifacts(
    writer: SuiteObjectWriter,
    artifacts: dict[str, ArtifactReference],
    execution: CaseExecutionMaterial,
) -> None:
    observed_roles = tuple(item.role for item in execution.tolerances)
    if observed_roles != _expected_tolerance_roles(execution):
        raise CanonicalReferenceError("case has an incomplete or unknown typed tolerance census")
    for tolerance in execution.tolerances:
        if tolerance.role in artifacts:
            raise CanonicalReferenceError("duplicate typed tolerance artifact role")
        artifacts[tolerance.role] = writer.add(
            tolerance.payload,
            role=tolerance.role,
            contract_id=TOLERANCE_CONTRACT,
            media_type=JSON_MEDIA_TYPE,
            input_sha256=tolerance.input_sha256,
        )
    if execution.material.definition.roster_id == "4" and any(
        "expected" in role for role in artifacts
    ):
        raise CanonicalReferenceError("goldenless case cannot retain an expected payload")


def assemble_case_artifacts(
    writer: SuiteObjectWriter,
    execution: CaseExecutionMaterial,
    runtime_attestation: ArtifactReference,
) -> PendingCaseManifest:
    """Retain all nonmanifest bytes for one exact golden-bearing or diagnostic row."""

    material, graph, training = execution.material, execution.graph, execution.training
    (
        artifacts,
        configuration,
        effective_input,
        effective_target,
        initial_parameters,
    ) = _base_artifacts(writer, material, runtime_attestation)
    if training is not None:
        add_training_artifacts(
            writer,
            artifacts,
            material,
            training,
            (configuration, effective_input, effective_target, initial_parameters),
        )
    elif graph is None:
        raise CanonicalReferenceError("graph-only case omitted its executed graph evidence")
    else:
        add_graph_evidence(
            writer,
            artifacts,
            graph,
            "phase01",
            configuration,
            effective_input,
            effective_target,
            initial_parameters,
        )
    _add_tolerance_artifacts(writer, artifacts, execution)
    if graph is not None:
        sites = graph.comparison_sites
    elif training is not None:
        sites = training.applies[0].graph_evidence.comparison_sites
    else:
        raise CanonicalReferenceError("case has no graph comparison-site evidence")
    return PendingCaseManifest(
        material=material,
        artifacts=tuple(
            artifacts[role] for role in sorted(artifacts, key=lambda value: value.encode())
        ),
        comparison_sites=sites,
    )


def finalize_case_manifest(
    writer: SuiteObjectWriter,
    pending: PendingCaseManifest,
    generation_identity: GenerationIdentity,
) -> FinalizedCaseManifest:
    """Emit one case manifest only after every referenced nonmanifest object exists."""

    definition = pending.material.definition
    goldenless = definition.roster_id == "4"
    mode = pending.material.numeric_mode
    manifest = CaseManifest(
        roster_id=definition.roster_id,
        case_id=definition.case_id,
        variant_id=definition.variant_id,
        numeric_mode=mode,
        artifact_set_kind=(
            "goldenless_scale_diagnostic"
            if goldenless
            else ("mandatory_conformance" if mode == "bf16" else "diagnostic_reference")
        ),
        golden_status="absent" if goldenless else "v1",
        generation_identity=generation_identity,
        artifacts=pending.artifacts,
        comparison_sites=pending.comparison_sites,
    )
    payload = encode_case_manifest(manifest)
    reference = writer.add(
        payload,
        role="case_manifest",
        contract_id=CASE_MANIFEST_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
        input_sha256=tuple(reference.sha256 for reference in pending.artifacts),
    )
    return FinalizedCaseManifest(manifest=manifest, reference=reference)


__all__ = [
    "EncodedToleranceArtifact",
    "FinalizedCaseManifest",
    "PendingCaseManifest",
    "SuiteObjectWriter",
    "assemble_case_artifacts",
    "finalize_case_manifest",
]

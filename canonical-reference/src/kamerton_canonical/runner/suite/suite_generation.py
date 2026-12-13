"""Assemble the exact authenticated suite entirely in memory before publication."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

from ...configuration import ModelConfiguration
from ...data_type import FloatTensor, NumericMode
from ...errors import CanonicalReferenceError
from ..artifacts.content_store import ContentAddressedBundle
from ..protocol.artifact_identity import (
    MANDATORY_ROSTER,
    SUITE_MANIFEST_CONTRACT,
    ArtifactReference,
    GenerationIdentity,
    SuiteCaseReference,
    SuiteDiagnosticReference,
    SuiteManifest,
)
from ..scenarios.scenario_generation import scenario_definition
from .suite_artifact_writer import JSON_MEDIA_TYPE, SuiteObjectWriter, input_digests
from .suite_authority import (
    GENERATOR_ID,
    RUNTIME_ATTESTATION_CONTRACT,
    RUNTIME_ATTESTATION_MEDIA_TYPE,
    GenerationProducer,
    build_generation_identity,
)
from .suite_case_generation import (
    CaseExecutionMaterial,
    FinalizedCaseManifest,
    PendingCaseManifest,
    assemble_case_artifacts,
    finalize_case_manifest,
)
from .suite_case_material import execute_case_graph, materialize_case_inputs
from .suite_records import encode_suite_manifest
from .suite_route_catalog import add_seed_catalog, authenticated_seed_catalog_payload
from .suite_tolerance_generation import generate_case_tolerances
from .suite_training_generation import execute_training_case

_SUITE_ID: Final = "mandatory_v1"
_DIAGNOSTIC_ROSTER_ID: Final = "4"
_MODES: Final[tuple[NumericMode, ...]] = ("bf16", "fp32")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedSuite:
    """Carry the closed object image and its authenticated deterministic entry point."""

    generation_identity: GenerationIdentity
    bundle: ContentAddressedBundle
    suite_manifest: SuiteManifest
    suite_reference: ArtifactReference
    emission_order: tuple[str, ...]

    def snapshot(self) -> dict[str, bytes]:
        """Return one isolated exact image for replay or publication."""

        return self.bundle.snapshot()


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _SuiteExecutionContext:
    generation_identity: GenerationIdentity
    elementary_envelope_catalog_payload: bytes


@final
@dataclass(slots=True)
class _SuiteAssemblyState:
    pending: list[PendingCaseManifest]
    first_apply: dict[tuple[str, NumericMode], bytes]
    logical_material: dict[tuple[str, NumericMode], tuple[bytes, bytes, bytes]]
    parameter_cache: dict[ModelConfiguration, Mapping[str, FloatTensor]]


def _runtime_reference(writer: SuiteObjectWriter, payload: bytes) -> ArtifactReference:
    return writer.add(
        payload,
        role="runtime_attestation",
        contract_id=RUNTIME_ATTESTATION_CONTRACT,
        media_type=RUNTIME_ATTESTATION_MEDIA_TYPE,
    )


def _execute_case(
    roster_id: str,
    mode: NumericMode,
    context: _SuiteExecutionContext,
    shared_parameters: Mapping[str, FloatTensor] | None,
) -> CaseExecutionMaterial:
    material = materialize_case_inputs(
        roster_id,
        mode,
        shared_parameters=shared_parameters,
    )
    if material.optimizer_configuration is None:
        graph = execute_case_graph(material)
        training = None
    else:
        graph = None
        training = execute_training_case(material)
    tolerances = generate_case_tolerances(
        material,
        graph,
        training,
        elementary_envelope_catalog_payload=context.elementary_envelope_catalog_payload,
    )
    return CaseExecutionMaterial(
        material=material,
        graph=graph,
        training=training,
        tolerances=tolerances,
    )


def _assert_cross_variant_first_apply(
    first_apply: dict[tuple[str, NumericMode], bytes],
) -> None:
    for mode in _MODES:
        adam = first_apply.get(("2b", mode))
        hybrid = first_apply.get(("3", mode))
        if adam is None or hybrid is None or adam != hybrid:
            raise CanonicalReferenceError(
                "SCEN-001 paired AdamW32/hybrid first-apply parameters diverged"
            )


def _assert_logical_pairing(
    logical_material: dict[tuple[str, NumericMode], tuple[bytes, bytes, bytes]],
) -> None:
    for roster_id in MANDATORY_ROSTER:
        bf16 = logical_material.get((roster_id, "bf16"))
        fp32 = logical_material.get((roster_id, "fp32"))
        if bf16 is None or fp32 is None or bf16 != fp32:
            raise CanonicalReferenceError(
                "paired modes do not share exact logical fixture material"
            )
    for mode in _MODES:
        if logical_material[("2b", mode)] != logical_material[("3", mode)]:
            raise CanonicalReferenceError("SCEN-001 case 3 does not reuse case 2b logical material")


def _finalize_cases(
    writer: SuiteObjectWriter,
    pending: tuple[PendingCaseManifest, ...],
    identity: GenerationIdentity,
) -> tuple[FinalizedCaseManifest, ...]:
    return tuple(finalize_case_manifest(writer, item, identity) for item in pending)


def _suite_case_references(
    finalized: tuple[FinalizedCaseManifest, ...],
) -> tuple[tuple[SuiteCaseReference, ...], tuple[SuiteDiagnosticReference, ...]]:
    by_key = {
        (item.manifest.roster_id, item.manifest.numeric_mode): item.reference for item in finalized
    }
    if len(by_key) != len(finalized):
        raise CanonicalReferenceError("finalized case manifest identities are not unique")
    cases = tuple(
        SuiteCaseReference(
            roster_id=roster_id,
            numeric_mode=mode,
            manifest=by_key[(roster_id, mode)],
        )
        for roster_id in MANDATORY_ROSTER
        for mode in _MODES
    )
    diagnostics = (
        SuiteDiagnosticReference(
            roster_id=_DIAGNOSTIC_ROSTER_ID,
            manifest=by_key[(_DIAGNOSTIC_ROSTER_ID, "bf16")],
        ),
    )
    return cases, diagnostics


def _collect_mandatory_cases(
    writer: SuiteObjectWriter,
    runtime_reference: ArtifactReference,
    context: _SuiteExecutionContext,
) -> _SuiteAssemblyState:
    state = _SuiteAssemblyState([], {}, {}, {})
    for roster_id in MANDATORY_ROSTER:
        for mode in _MODES:
            configuration = scenario_definition(roster_id).graph_configuration
            shared_parameters = (
                None if roster_id == "1-adv" else state.parameter_cache.get(configuration)
            )
            execution = _execute_case(roster_id, mode, context, shared_parameters)
            if roster_id != "1-adv":
                state.parameter_cache.setdefault(
                    configuration, execution.material.parameter_registry
                )
            state.logical_material[(roster_id, mode)] = (
                execution.material.logical_input_payload,
                execution.material.logical_target_payload,
                execution.material.initial_parameters_payload,
            )
            if execution.training is not None and roster_id in ("2b", "3"):
                state.first_apply[(roster_id, mode)] = execution.training.applies[
                    0
                ].next_parameters_payload
            state.pending.append(assemble_case_artifacts(writer, execution, runtime_reference))
    return state


def _append_diagnostic(
    writer: SuiteObjectWriter,
    runtime_reference: ArtifactReference,
    context: _SuiteExecutionContext,
    state: _SuiteAssemblyState,
) -> None:
    configuration = scenario_definition(_DIAGNOSTIC_ROSTER_ID).graph_configuration
    diagnostic = _execute_case(
        _DIAGNOSTIC_ROSTER_ID,
        "bf16",
        context,
        state.parameter_cache.get(configuration),
    )
    state.pending.append(assemble_case_artifacts(writer, diagnostic, runtime_reference))


def generate_authenticated_suite(
    *,
    source_root: Path,
    reference_revision: str | None,
    runtime_attestation_payload: bytes,
) -> GeneratedSuite:
    """Execute and retain exactly twelve golden-bearing cases plus case 4."""

    identity = build_generation_identity(
        source_root=source_root,
        reference_revision=reference_revision,
        runtime_attestation_payload=runtime_attestation_payload,
        producer=GenerationProducer(
            generator_id=GENERATOR_ID,
            executing_source_root=Path(__file__).resolve().parents[5],
        ),
    )
    writer = SuiteObjectWriter(identity)
    runtime_reference = _runtime_reference(writer, runtime_attestation_payload)
    elementary_envelope_catalog_payload = authenticated_seed_catalog_payload()
    add_seed_catalog(writer, elementary_envelope_catalog_payload)
    context = _SuiteExecutionContext(
        generation_identity=identity,
        elementary_envelope_catalog_payload=elementary_envelope_catalog_payload,
    )
    state = _collect_mandatory_cases(writer, runtime_reference, context)
    _append_diagnostic(writer, runtime_reference, context, state)
    _assert_cross_variant_first_apply(state.first_apply)
    _assert_logical_pairing(state.logical_material)

    nonmanifest_paths = frozenset(writer.emission_order())
    finalized = _finalize_cases(writer, tuple(state.pending), identity)
    if any(item.reference.path in nonmanifest_paths for item in finalized):
        raise CanonicalReferenceError("case manifest collided with an earlier nonmanifest object")
    cases, diagnostics = _suite_case_references(finalized)
    outputs = writer.references()
    manifest = SuiteManifest(
        suite_id=_SUITE_ID,
        golden_status="v1",
        generation_identity=identity,
        cases=cases,
        diagnostics=diagnostics,
        outputs=outputs,
    )
    suite_reference = writer.add(
        encode_suite_manifest(manifest),
        role="suite_manifest",
        contract_id=SUITE_MANIFEST_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
        input_sha256=input_digests(*outputs),
    )
    emission_order = writer.emission_order()
    if not emission_order or emission_order[-1] != suite_reference.path:
        raise CanonicalReferenceError("suite manifest was not the final emitted object")
    if frozenset(reference.path for reference in outputs) != frozenset(emission_order[:-1]):
        raise CanonicalReferenceError(
            "suite output closure differs from every prior content object"
        )
    return GeneratedSuite(
        generation_identity=identity,
        bundle=writer.bundle,
        suite_manifest=manifest,
        suite_reference=suite_reference,
        emission_order=emission_order,
    )


def verify_byte_clean_replay(first: GeneratedSuite, second: GeneratedSuite) -> None:
    """Require two independently assembled in-memory suite images to match exactly."""

    if type(first) is not GeneratedSuite or type(second) is not GeneratedSuite:
        raise CanonicalReferenceError("scratch replay requires two exact generated suites")
    if (
        first.snapshot() != second.snapshot()
        or first.emission_order != second.emission_order
        or first.suite_reference != second.suite_reference
    ):
        raise CanonicalReferenceError("complete scratch generation is not byte-clean")


__all__ = [
    "GeneratedSuite",
    "generate_authenticated_suite",
    "verify_byte_clean_replay",
]

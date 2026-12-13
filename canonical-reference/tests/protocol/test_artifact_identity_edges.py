"""Closed-record edge coverage for provisional artifact identities."""

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    MANDATORY_ROSTER,
    ArtifactProvenance,
    ArtifactReference,
    ArtifactSetKind,
    CaseManifest,
    GenerationIdentity,
    SuiteCaseReference,
    SuiteDiagnosticReference,
    SuiteManifest,
    require_sha256,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions

type InvalidFactory = Callable[[], object]

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _identity() -> GenerationIdentity:
    return GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="canonical_golden_generator_v1",
        canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
        input_files=("spec/assets/consumed-versions.json",),
    )


def _provenance() -> ArtifactProvenance:
    return ArtifactProvenance(
        producer_id="canonical_golden_generator_v1",
        input_sha256=(_SHA_A,),
        input_files=("spec/assets/consumed-versions.json",),
    )


def _artifact(
    role: str = "case_manifest",
    path: str = "cases/1a/bf16/manifest.json",
    *,
    contract_id: str = CASE_MANIFEST_CONTRACT,
    digest: str = _SHA_A,
) -> ArtifactReference:
    return ArtifactReference(
        role=role,
        path=path,
        contract_id=contract_id,
        media_type="application/json",
        byte_count="17",
        sha256=digest,
        provenance=_provenance(),
    )


def _case(mode: NumericMode = "bf16") -> CaseManifest:
    kind: ArtifactSetKind = "mandatory_conformance" if mode == "bf16" else "diagnostic_reference"
    return CaseManifest(
        roster_id="1a",
        case_id="case1_benign_graph_v1",
        variant_id="benign_mse_output_bias",
        numeric_mode=mode,
        artifact_set_kind=kind,
        golden_status="v1",
        generation_identity=_identity(),
        artifacts=(
            _artifact("config", "objects/config.json", contract_id="kamerton:configuration:1.0"),
        ),
        comparison_sites=("prediction",),
    )


def _goldenless_case() -> CaseManifest:
    return CaseManifest(
        roster_id="4",
        case_id="measured_blas_dispatch_hedge_v1",
        variant_id="measured_blas_dispatch_hedge_v1",
        numeric_mode="bf16",
        artifact_set_kind="goldenless_scale_diagnostic",
        golden_status="absent",
        generation_identity=_identity(),
        artifacts=(_artifact("input", "objects/input.tensorpack"),),
        comparison_sites=("logits",),
    )


def _suite() -> SuiteManifest:
    cases: list[SuiteCaseReference] = []
    outputs: list[ArtifactReference] = []
    modes: tuple[NumericMode, ...] = ("bf16", "fp32")
    for roster_number, roster_id in enumerate(MANDATORY_ROSTER):
        for mode_number, mode in enumerate(modes):
            digest = f"{roster_number * 2 + mode_number + 1:064x}"
            manifest = _artifact(
                path=f"cases/{roster_id}/{mode}/manifest.json",
                digest=digest,
            )
            cases.append(
                SuiteCaseReference(roster_id=roster_id, numeric_mode=mode, manifest=manifest)
            )
            outputs.append(manifest)
    diagnostic = _artifact(path="cases/4/bf16/manifest.json", digest=f"{99:064x}")
    outputs.append(diagnostic)
    return SuiteManifest(
        suite_id="mandatory_v1",
        golden_status="v1",
        generation_identity=_identity(),
        cases=tuple(cases),
        diagnostics=(SuiteDiagnosticReference(roster_id="4", manifest=diagnostic),),
        outputs=tuple(sorted(outputs, key=lambda item: item.path.encode("utf-8"))),
    )


@pytest.mark.parametrize(
    "invalid_factory",
    (
        pytest.param(lambda: require_sha256(_SHA_A.upper(), "test"), id="sha-uppercase"),
        pytest.param(lambda: replace(_identity(), generator_id="Bad"), id="generator-id"),
        pytest.param(lambda: replace(_identity(), canonical_numerics_id="Bad"), id="numerics-id"),
        pytest.param(
            lambda: replace(_identity(), input_files=cast(tuple[str, ...], [])),
            id="identity-input-container",
        ),
        pytest.param(
            lambda: replace(_identity(), input_files=("/outside",)), id="identity-input-path"
        ),
        pytest.param(
            lambda: replace(_identity(), input_files=("spec/z.json", "spec/a.json")),
            id="identity-input-order",
        ),
        pytest.param(lambda: replace(_provenance(), producer_id="Bad"), id="producer-id"),
        pytest.param(
            lambda: replace(_provenance(), input_files=()),
            id="producer-inputs-empty",
        ),
        pytest.param(
            lambda: replace(_provenance(), input_sha256=cast(tuple[str, ...], [])),
            id="provenance-input-container",
        ),
        pytest.param(
            lambda: replace(_provenance(), input_sha256=("x",)), id="provenance-input-digest"
        ),
        pytest.param(
            lambda: replace(_provenance(), input_sha256=(_SHA_B, _SHA_A)),
            id="provenance-input-order",
        ),
        pytest.param(lambda: replace(_artifact(), role="Bad"), id="artifact-role"),
        pytest.param(lambda: replace(_artifact(), path=cast(str, object())), id="path-type"),
        pytest.param(lambda: replace(_artifact(), path=""), id="path-empty"),
        pytest.param(lambda: replace(_artifact(), path="/absolute"), id="path-absolute"),
        pytest.param(lambda: replace(_artifact(), path="a/../b"), id="path-traversal"),
        pytest.param(lambda: replace(_artifact(), contract_id="bad"), id="contract-id"),
        pytest.param(lambda: replace(_artifact(), media_type="Bad"), id="media-type"),
        pytest.param(lambda: replace(_artifact(), byte_count=cast(str, 17)), id="byte-count-type"),
        pytest.param(lambda: replace(_artifact(), byte_count="01"), id="byte-count-leading-zero"),
        pytest.param(lambda: replace(_artifact(), sha256="x"), id="artifact-digest"),
        pytest.param(
            lambda: replace(_artifact(), provenance=cast(ArtifactProvenance, object())),
            id="provenance-type",
        ),
        pytest.param(lambda: replace(_case(), numeric_mode=cast(NumericMode, "f64")), id="mode"),
        pytest.param(
            lambda: replace(_goldenless_case(), numeric_mode="fp32"), id="goldenless-mode"
        ),
        pytest.param(
            lambda: replace(_case(), artifact_set_kind="diagnostic_reference"), id="case-kind"
        ),
        pytest.param(lambda: replace(_case(), golden_status="absent"), id="case-status"),
        pytest.param(
            lambda: replace(_case(), generation_identity=cast(GenerationIdentity, object())),
            id="case-identity-type",
        ),
        pytest.param(
            lambda: replace(_case(), artifacts=cast(tuple[ArtifactReference, ...], [])),
            id="artifact-container",
        ),
        pytest.param(lambda: replace(_case(), artifacts=()), id="artifact-empty"),
        pytest.param(
            lambda: replace(_case(), artifacts=cast(tuple[ArtifactReference, ...], (object(),))),
            id="artifact-type",
        ),
        pytest.param(
            lambda: replace(_case(), artifacts=(_artifact("same"), _artifact("same"))),
            id="artifact-role-order",
        ),
        pytest.param(
            lambda: replace(_case(), comparison_sites=cast(tuple[str, ...], [])),
            id="site-container",
        ),
        pytest.param(lambda: replace(_case(), comparison_sites=()), id="site-empty"),
        pytest.param(lambda: replace(_case(), comparison_sites=("Bad",)), id="site-identifier"),
        pytest.param(lambda: replace(_case(), comparison_sites=("z", "a")), id="site-order"),
        pytest.param(
            lambda: SuiteCaseReference(roster_id="4", numeric_mode="bf16", manifest=_artifact()),
            id="suite-roster",
        ),
        pytest.param(
            lambda: SuiteCaseReference(
                roster_id="1a", numeric_mode=cast(NumericMode, "f64"), manifest=_artifact()
            ),
            id="suite-mode",
        ),
        pytest.param(
            lambda: SuiteCaseReference(
                roster_id="1a", numeric_mode="bf16", manifest=_artifact("input")
            ),
            id="suite-manifest-role",
        ),
        pytest.param(
            lambda: SuiteCaseReference(
                roster_id="1a",
                numeric_mode="bf16",
                manifest=_artifact(contract_id="kamerton:tensorpack:1.0"),
            ),
            id="suite-manifest-contract",
        ),
        pytest.param(
            lambda: SuiteDiagnosticReference(roster_id="1a", manifest=_artifact()),
            id="diagnostic-roster",
        ),
        pytest.param(
            lambda: SuiteDiagnosticReference(roster_id="4", manifest=_artifact("input")),
            id="diagnostic-role",
        ),
        pytest.param(
            lambda: SuiteDiagnosticReference(
                roster_id="4", manifest=_artifact(contract_id="kamerton:tensorpack:1.0")
            ),
            id="diagnostic-contract",
        ),
        pytest.param(lambda: replace(_suite(), golden_status="absent"), id="suite-status"),
        pytest.param(
            lambda: replace(_suite(), generation_identity=cast(GenerationIdentity, object())),
            id="suite-identity-type",
        ),
        pytest.param(lambda: replace(_suite(), cases=tuple(reversed(_suite().cases))), id="cases"),
        pytest.param(lambda: replace(_suite(), diagnostics=()), id="diagnostics"),
        pytest.param(
            lambda: replace(_suite(), outputs=cast(tuple[ArtifactReference, ...], [])),
            id="output-container",
        ),
        pytest.param(lambda: replace(_suite(), outputs=()), id="output-empty"),
        pytest.param(
            lambda: replace(_suite(), outputs=cast(tuple[ArtifactReference, ...], (object(),))),
            id="output-type",
        ),
        pytest.param(
            lambda: replace(_suite(), outputs=tuple(reversed(_suite().outputs))), id="output-order"
        ),
        pytest.param(lambda: replace(_suite(), outputs=_suite().outputs[1:]), id="case-closure"),
        pytest.param(
            lambda: replace(_suite(), outputs=_suite().outputs[:-1]), id="diagnostic-closure"
        ),
    ),
)
def test_should_refuse_invalid_artifact_identity_when_record_is_constructed(
    invalid_factory: InvalidFactory,
) -> None:
    # Given: one closed identity record with a malformed field or relation
    # When: its exact constructor validates the complete record
    # Then: invalid structure refuses without normalization or substitution
    with pytest.raises(CanonicalReferenceError):
        invalid_factory()

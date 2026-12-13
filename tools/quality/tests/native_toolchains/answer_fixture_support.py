"""Small current-schema data-input fixtures, never numerical or qualification evidence."""

from __future__ import annotations

import json
from pathlib import Path

from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.runner.current_answers.placement import ANSWER_ROOTS
from kamerton_canonical.runner.protocol.artifact_identity import (
    MANDATORY_ROSTER,
    ArtifactReference,
    ArtifactSetKind,
    CaseManifest,
    GenerationIdentity,
    GoldenStatus,
    SuiteCaseReference,
    SuiteDiagnosticReference,
    SuiteManifest,
)
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_records import (
    encode_case_manifest,
    encode_suite_manifest,
)

OPAQUE_ANSWER = b"test-only opaque answer input"
OPAQUE_CENTER = b"test-only opaque center input"


def _case_reference(
    writer: SuiteObjectWriter, generation: GenerationIdentity, roster: str, mode: NumericMode
) -> ArtifactReference:
    # These schema fixtures intentionally contain no graph/configuration or expected math verdict.
    data = writer.add(
        OPAQUE_ANSWER,
        role="input",
        contract_id="kamerton:fixture:1.0",
        media_type="application/octet-stream",
    )
    kind: ArtifactSetKind = (
        "goldenless_scale_diagnostic"
        if roster == "4"
        else ("mandatory_conformance" if mode == "bf16" else "diagnostic_reference")
    )
    status: GoldenStatus = "absent" if roster == "4" else "v1"
    case = CaseManifest(
        roster_id=roster,
        case_id=f"archive_fixture_{roster}_{mode}",
        variant_id="archive_fixture",
        numeric_mode=mode,
        artifact_set_kind=kind,
        golden_status=status,
        generation_identity=generation,
        artifacts=(data,),
        comparison_sites=("test_only",),
    )
    return writer.add(
        encode_case_manifest(case),
        role="case_manifest",
        contract_id="kamerton:case_manifest:1.0",
        media_type="application/json",
    )


def answer_fixture_files() -> tuple[dict[str, bytes | str], list[str]]:
    """Provide a closed typed suite and separate center data for archive/readset controls."""
    generation = GenerationIdentity(
        consumed_versions=current_consumed_versions(),
        generator_id="archive_fixture",
        canonical_numerics_id="archive_fixture",
        input_files=("fixture",),
    )
    writer = SuiteObjectWriter(generation)
    modes: tuple[NumericMode, ...] = ("bf16", "fp32")
    cases = tuple(
        SuiteCaseReference(
            roster_id=roster,
            numeric_mode=mode,
            manifest=_case_reference(writer, generation, roster, mode),
        )
        for roster in MANDATORY_ROSTER
        for mode in modes
    )
    diagnostic = SuiteDiagnosticReference(
        roster_id="4", manifest=_case_reference(writer, generation, "4", "bf16")
    )
    suite = SuiteManifest(
        suite_id="archive_fixture",
        golden_status="v1",
        generation_identity=generation,
        cases=cases,
        diagnostics=(diagnostic,),
        outputs=writer.references(),
    )
    identity = writer.bundle.add_object(encode_suite_manifest(suite))
    files: dict[str, bytes | str] = {
        ANSWER_ROOTS[0] + "/" + path: payload for path, payload in writer.bundle.snapshot().items()
    }
    locator = {
        "path": ANSWER_ROOTS[0] + "/" + identity.path,
        "byte_count": identity.byte_count,
        "sha256": identity.sha256,
    }
    files["spec/canonical-reference-status.json"] = json.dumps({"suite_manifest": locator})
    inventory = json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "tests/conformance/selftest-fixtures/manifest.json"
        ).read_bytes()
    )
    inventory["retained_suite"]["manifest"] = locator
    files["tests/conformance/selftest-fixtures/manifest.json"] = json.dumps(inventory)
    centers = ContentAddressedBundle()
    center = centers.add_object(OPAQUE_CENTER)
    files.update(
        {ANSWER_ROOTS[1] + "/" + path: payload for path, payload in centers.snapshot().items()}
    )
    files["spec/assets/tolerance/calibration.json"] = json.dumps(
        {
            "schema": "kamerton:tolerance_calibration:1.0",
            "decision_id": "TOL-001",
            "full_numerical_inputs": {"sha256": "0" * 64, "byte_count": 1},
            "rows": [{}],
            "center_tensorpacks": [
                {
                    "identity": ["fixture"],
                    "record_count": 1,
                    "tensorpack": {
                        "path": center.path,
                        "byte_count": center.byte_count,
                        "sha256": center.sha256,
                    },
                }
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return files, sorted(
        path for path in files if any(path.startswith(root + "/") for root in ANSWER_ROOTS)
    )

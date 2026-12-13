"""Manifest-entry authentication and active-policy boundaries, without calibration execution."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.diagnostics import (
    native_graph_comparison,
    tolerance_calibration,
)
from kamerton_canonical.diagnostics import tolerance_comparison as graph_comparison
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedToleranceScope,
)
from kamerton_canonical.diagnostics.tolerance_calibration_store import (
    calibrated_center_record,
    registered_calibration_rows,
)
from kamerton_canonical.diagnostics.tolerance_numeric import ToleranceComparisonVerdict
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_records import encode_case_manifest
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from tests.tolerance.test_tolerance_comparison import _asset
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_ROOT = Path(__file__).resolve().parents[3]


def _scope(roster: str, mode: str = "bf16") -> CalibratedToleranceScope:
    suite = load_current_witness_suite(_ROOT)
    case = next(
        row
        for row in suite.cases
        if (row.manifest.roster_id, row.manifest.numeric_mode) == (roster, mode)
    )
    return CalibratedToleranceScope(
        source_root=_ROOT,
        calibration_data_directory=answer_directory(
            _ROOT, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=case.manifest.case_id,
        roster_id=roster,
        numeric_mode=case.manifest.numeric_mode,
        case_manifest_sha256=case.manifest_sha256,
        phase_id=case.phases[0].phase_id,
        manifest_payload=encode_case_manifest(case.manifest),
    )


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("relative", id="relative-directory"),
        pytest.param("missing", id="missing-directory"),
        pytest.param("symlink", id="symlink-directory"),
    ),
)
def test_should_refuse_physical_directory_when_scope_custody_is_invalid(
    tmp_path: Path, fault: str
) -> None:
    # Given: an authenticated current case and a bad physical placement, not new semantics.
    scope = _scope("1a")
    selected = tmp_path / "missing"
    if fault == "relative":
        selected = Path("relative")
    elif fault == "symlink":
        selected = tmp_path / "alias"
        selected.symlink_to(tmp_path, target_is_directory=True)
    # When: the scope is updated with that invalid calibration directory.
    # Then: a physical override cannot relax absolute/no-symlink directory custody.
    with pytest.raises(CanonicalReferenceError, match="calibrated data directory"):
        replace(scope, calibration_data_directory=selected)


def test_should_preserve_semantic_identity_when_missing_external_center_refuses_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a source-authenticated case/row whose ordinary center actually exists.
    rows = registered_calibration_rows(
        (_ROOT / tolerance_calibration.CALIBRATION_PATH).read_bytes()
    )
    identity, row = next(
        (identity, row)
        for identity, row in rows.items()
        if row.get("_center_reference") is not None
    )
    scope = replace(_scope(identity[1], identity[2]), phase_id=identity[3])
    assert calibrated_center_record(scope, row, identity[5]) is not None
    # When: the checking owner supplies a distinct valid directory, without its selected pack.
    selected = replace(scope, calibration_data_directory=tmp_path)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", "invalid-ambient-location")
    # Then: diagnostics uses the supplied custody, not environment/fallback or a new identity.
    assert selected == scope
    assert selected.role_identity(identity[4], identity[5]) == identity
    with pytest.raises(FileNotFoundError):
        calibrated_center_record(selected, row, identity[5])


@pytest.mark.parametrize(
    "field,value",
    (
        ("roster_id", "2b"),
        ("numeric_mode", "fp32"),
        ("case_id", "different"),
        ("phase_id", "absent"),
    ),
    ids=("spoofed-roster", "spoofed-mode", "spoofed-case", "spoofed-phase"),
)
def test_should_refuse_spoofed_labels_when_scope_is_bound_to_actual_manifest(
    field: str,
    value: str,
) -> None:
    # Given: actual authenticated current 2a bytes, including its selected workload.
    scope = _scope("2a")
    # When: a transport changes only a selector label, not the manifest authority.
    # Then: no 2b/outside-inventory fallback can be constructed.
    with pytest.raises(CanonicalReferenceError, match="scope labels differ"):
        replace(scope, **cast(Any, {field: value}))


def test_should_accept_matching_fp32_tensors_when_uncalibrated_comparison_has_no_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an ordinary actual FP32 asset, no calibrated scope, and a row-lookup tripwire.
    def forbidden_row(*_arguments: object, **_keywords: object) -> None:
        raise AssertionError("FP32 entered the calibrated row path")

    monkeypatch.setattr(tolerance_calibration, "apply_gradient_row_check", forbidden_row)
    # When: the public graph judge reaches its uncalibrated FP32 diagnostics.
    actual = graph_comparison.compare_graph_phase_tensors(
        asset=_asset(bf16=False),
        golden_tensors={"tensor": np.ones(2, dtype=np.float32)},
        candidate_tensors={"tensor": np.ones(2, dtype=np.float32)},
        route_bindings=(),
        envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    # Then: the comparison passes without a calibration scope or a row lookup.
    assert isinstance(actual, ToleranceComparisonVerdict)
    assert actual.status == "pass"


@pytest.mark.parametrize("mode", ("fp32", "bf16"), ids=("fp32-mode", "bf16-mode"))
@pytest.mark.parametrize("judge", ("generic", "native"), ids=("generic-judge", "native-judge"))
def test_should_leave_row_predicate_inert_when_landing_engine_judges_compare(
    mode: str, judge: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an authored outside-inventory role and a tripwire at every possible row join.
    def forbidden_row(*_arguments: object, **_keywords: object) -> None:
        raise AssertionError("landing judge activated an unadmitted row predicate")

    monkeypatch.setattr(tolerance_calibration, "apply_gradient_row_check", forbidden_row)
    for module in (graph_comparison, native_graph_comparison):
        monkeypatch.setattr(module, "apply_gradient_row_check", forbidden_row, raising=False)
    asset = _asset(bf16=mode == "bf16")
    values = (
        np.asarray([0x3F80, 0x3F80], dtype=np.uint16)
        if mode == "bf16"
        else np.ones(2, dtype=np.float32)
    )
    # When: either actual public judge evaluates the uncalibrated whole-role tolerance predicate.
    if judge == "generic":
        actual = graph_comparison.compare_graph_phase_tensors(
            asset=asset,
            golden_tensors={"tensor": values},
            candidate_tensors={"tensor": values},
            route_bindings=(),
            envelope_catalog=canonical_elementary_envelope_catalog(),
        )
        assert isinstance(actual, ToleranceComparisonVerdict)
        assert actual.status == "pass"
    else:
        record = TensorRecord(
            name="tensor",
            dtype=TensorDType.BF16 if mode == "bf16" else TensorDType.FP32,
            shape=(2,),
            payload=values.tobytes(),
        )
        results = native_graph_comparison.compare_native_graph_roles(
            asset=asset,
            scope=_scope("1b", mode),
            canonical_records=(record,),
            observed_records=(record,),
            comparison_ids={"tensor": "tensor"},
            route_bindings=(),
            envelope_catalog=canonical_elementary_envelope_catalog(),
        )
        # Then: no row evidence is read or credited, and the parent result remains unchanged.
        assert len(results) == 1 and type(results[0].result) is not NoEvidence
        assert results[0].result.passed


def test_should_refuse_relabelled_case_when_actual_julia_optimizer_transport_is_executed() -> None:
    # Given: the real Julia transport source and current 2a manifest, falsely labelled 2b.
    root = _ROOT / "src/julia/Kamerton/test/calibrated"
    prelude = (
        (root / "calibrated_comparison_judge_support.jl")
        .read_text()
        .split('raw"""')[1]
        .split('"""')[0]
    )
    judge = (
        (root / "calibrated_optimizer_judge_support.jl")
        .read_text()
        .split('raw"""')[1]
        .split('"""')[0]
    )
    scope = _scope("2a")
    payload = scope.manifest_payload
    phase = {
        "manifest": {
            "payload_hex": payload.hex(),
            "byte_count": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "case_manifest_sha256": scope.case_manifest_sha256,
        "case_id": scope.case_id,
        "roster_id": "2b",
        "numeric_mode": "bf16",
        "phase_id": scope.phase_id,
    }
    # When: the actual transport authenticates its input before reading any candidate/asset.
    result = subprocess.run(
        [sys.executable, "-B", "-c", prelude + judge + "\njudge(json.load(sys.stdin))", str(_ROOT)],
        input=json.dumps(phase),
        capture_output=True,
        text=True,
        check=False,
    )
    # Then: labels cannot bypass the changed-case boundary or reach later asset parsing.
    assert result.returncode != 0
    assert "Julia optimizer case scope differs" in result.stderr

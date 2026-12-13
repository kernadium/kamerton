"""Canonical host bytes exercise the cpp_kokkos join, never supply GPU/optimizer PASS."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    require_array,
    require_object,
    sha256_bytes,
)
from native_graph_qualification_transport import (
    REQUIRED_RUN_COUNT,
)

from native_qualification.cpp_kokkos_optimizer_qualification import (
    OptimizerCapture,
    compare_optimizer_capture,
    judge_optimizer_apply,
)
from native_qualification.cpp_kokkos_optimizer_test_support import (
    host_index,
    host_members,
    host_selection,
    load_host_index,
)


@pytest.mark.parametrize(
    "mode,variant",
    [
        pytest.param("bf16", "adamw32", id="bf16-adamw32"),
        pytest.param("bf16", "hybrid", id="bf16-hybrid"),
        pytest.param("fp32", "adamw32", id="fp32-adamw32"),
        pytest.param("fp32", "hybrid", id="fp32-hybrid"),
    ],
)
@pytest.mark.parametrize(
    "phase",
    [
        pytest.param("apply01", id="apply01"),
        pytest.param("apply02", id="apply02"),
        pytest.param("apply03", id="apply03"),
        pytest.param("apply04", id="apply04"),
    ],
)
def test_should_preserve_canonical_verdict_when_existing_optimizer_judge_receives_host_controls(
    native_graph_fixture_root: Path, mode: str, variant: str, phase: str
) -> None:
    # Given: authenticated canonical bytes, not Kokkos output or an elementary envelope.
    selection = host_selection(native_graph_fixture_root, mode, variant, phase)
    observed = host_members(selection)
    # When: the existing canonical optimizer judge receives the four stored members.
    result = judge_optimizer_apply(selection, observed)
    # Then: calibrated BF16 applies pass; BF16 2a/apply04 and FP32 routes stay NoEvidence.
    verdict = require_object(result["result"], "verdict")
    expected_status = (
        "pass" if mode == "bf16" and (variant, phase) != ("adamw32", "apply04") else "no_evidence"
    )
    assert verdict["status"] == expected_status
    if expected_status == "no_evidence":
        assert verdict["reason_id"]
        assert verdict["detail_ids"]


def test_should_preserve_no_evidence_when_two_repeatable_host_observations_are_judged(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: two identical host observations for the BF16 apply with unresolved calibrated controls.
    selection = host_selection(native_graph_fixture_root, "bf16", "adamw32", "apply04")
    document = host_index(tmp_path, selection)
    # When: neutral custody feeds both observations into the canonical judge.
    capture = load_host_index(tmp_path, document)
    result = compare_optimizer_capture(capture, selection)
    # Then: repeat equality is transport-only; both real verdicts stay NoEvidence.
    assert result["qualification_complete"] is False
    assert result["own_route_repeat"] is True
    rows = require_array(result["runs"], "judgments")
    assert len(rows) == REQUIRED_RUN_COUNT
    for row in rows:
        verdict = require_object(require_object(row, "judgment")["result"], "verdict")
        assert verdict["status"] == "no_evidence"


def test_should_refuse_foreign_numeric_mode_when_selected_case_cannot_be_observed_truth(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: BF16 capture controls and an externally selected FP32 case.
    selection = host_selection(native_graph_fixture_root)
    capture = load_host_index(tmp_path, host_index(tmp_path, selection))
    foreign = host_selection(native_graph_fixture_root, "fp32")
    capture.index["case_manifest"] = foreign.manifest
    # When: the comparator joins the capture to the externally selected case.
    with pytest.raises(ValueError, match="numeric mode") as refusal:
        compare_optimizer_capture(capture, foreign)
    # Then: the observed mode cannot redirect that selection.
    assert refusal.match("numeric mode")


def test_should_refuse_nonapply_phase_when_observation_cannot_choose_a_comparison(
    native_graph_fixture_root: Path,
) -> None:
    # Given: real host controls but a phase outside the four admitted applies.
    selection = host_selection(native_graph_fixture_root)
    changed = replace(selection, phase="phase01")
    # When: the judge receives the nonapply phase selection.
    with pytest.raises(ValueError, match="calibrated scope labels differ from manifest") as refusal:
        judge_optimizer_apply(changed, host_members(selection))
    # Then: the adapter never chooses another asset from the candidate bytes.
    assert refusal.match("calibrated scope labels differ from manifest")


def test_should_refuse_foreign_judge_when_reference_source_differs(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: actual canonical host members, but a foreign imported-source selection.
    selected = host_selection(native_graph_fixture_root)
    changed = replace(selected, source_root=tmp_path)
    # When: the actual canonical judge is joined to the externally selected source root.
    with pytest.raises(ValueError, match="canonical judge source root differs") as refusal:
        judge_optimizer_apply(changed, host_members(selected))
    # Then: source custody remains strict without whole-policy file fingerprints.
    assert refusal.match("canonical judge source root differs")


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("case_manifest", id="case-manifest"),
        pytest.param("phase_id", id="phase-id"),
    ],
)
def test_should_refuse_foreign_selection_when_capture_cannot_redirect_its_reference(
    tmp_path: Path, native_graph_fixture_root: Path, field: str
) -> None:
    # Given: one capture field differs from the externally selected case/apply.
    selection = host_selection(native_graph_fixture_root)
    capture = load_host_index(tmp_path, host_index(tmp_path, selection))
    capture.index[field] = {} if field == "case_manifest" else "apply04"
    # When: the comparator checks the external case and phase selection.
    with pytest.raises(ValueError, match=r"selected .* differs") as refusal:
        compare_optimizer_capture(capture, selection)
    # Then: observed custody cannot choose a different reference or phase.
    assert refusal.match(r"selected .* differs")


def test_should_refuse_foreign_engine_when_loaded_capture_is_redirected(
    tmp_path: Path,
    native_graph_fixture_root: Path,
) -> None:
    # Given: an authenticated capture whose in-memory selection is subsequently redirected.
    selection = host_selection(native_graph_fixture_root)
    capture = load_host_index(tmp_path, host_index(tmp_path, selection))
    require_object(capture.index["execution"], "execution")["engine_id"] = "cpp_hip"
    # When: comparison rechecks its selected engine identity.
    with pytest.raises(ValueError, match="judge engine differs") as refusal:
        compare_optimizer_capture(capture, selection)
    # Then: this reaches the comparison guard, not only the capture producer guard.
    assert refusal.match("judge engine differs")


def test_should_bind_record_when_selected_phase_and_original_members_are_judged(
    native_graph_fixture_root: Path,
) -> None:
    # Given: an external apply selection and the original four host-control members.
    selection = host_selection(native_graph_fixture_root)
    observed = host_members(selection)
    # When: the adapter records the unchanged canonical judgment.
    result = judge_optimizer_apply(selection, observed)
    # Then: record metadata binds the selection and bytes, without an extra ledger verdict.
    assert result["phase"] == selection.phase
    assert result["case_manifest_sha256"] == selection.manifest["sha256"]
    assert result["observed_sha256"] == {
        name: sha256_bytes(payload) for name, payload in observed.items()
    }
    assert "ledger_matches_selected_reference" not in result


@pytest.mark.parametrize(
    "count", [pytest.param(0, id="zero"), pytest.param(1, id="one"), pytest.param(3, id="three")]
)
def test_should_refuse_comparison_when_direct_capture_has_wrong_run_denominator(
    native_graph_fixture_root: Path,
    count: int,
) -> None:
    # Given: a directly constructed capture bypassing the loader's two-run check.
    selection = host_selection(native_graph_fixture_root)
    run = host_members(selection)
    capture = OptimizerCapture({}, tuple(run for _ in range(count)), "0" * 64)
    # When: the comparator authenticates its own observation denominator.
    with pytest.raises(ValueError, match="two actual own-route runs") as refusal:
        compare_optimizer_capture(capture, selection)
    # Then: it refuses before indexing, judging or manufacturing any run.
    assert refusal.match("two actual own-route runs")

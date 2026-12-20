"""Tests for physical-limit measurement errors, beaten measured references, and release holds."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference.asset_refusal import UNTRACED_BATCH_REASON
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_benchmark.publication.public_rows.output_check import (
    REPEATABILITY_FINAL_FORWARD_OUTPUT,
    REPEATABILITY_FULL_STATE,
    forward_output_check,
    forward_repeatability_from_report,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.validation import LABEL_STARTS_DIFFERENT_RESULTS
from kamerton_quality.docs_site.__main__ import main as docs_site_main
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.ceiling_formatting import PHYSICAL_LIMIT_HEADLINE
from kamerton_quality.docs_site.results.formatting import collect_output_check_escalations

from tools.quality.tests.docs_site.results.test_preview_results import (
    _single_ranked_route_root,
)
from tools.quality.tests.docs_site.results_test_support import (
    N2_B1 as _N2_B1,
)
from tools.quality.tests.docs_site.results_test_support import (
    N2_B16K as _N2_B16K,
)
from tools.quality.tests.docs_site.results_test_support import (
    ROOT,
    put_run_durations,
    stage_cli_docs_release_fixture,
)
from tools.quality.tests.docs_site.results_test_support import (
    fill_did_not_run_rows as _fill_did_not_run_rows,
)
from tools.quality.tests.docs_site.results_test_support import (
    forward_ceiling as _forward_ceiling,
)
from tools.quality.tests.docs_site.results_test_support import (
    forward_row as _forward_row,
)
from tools.quality.tests.docs_site.results_test_support import (
    git as _git,
)
from tools.quality.tests.docs_site.results_test_support import (
    gpu_limits as _gpu_limits,
)
from tools.quality.tests.docs_site.results_test_support import (
    pin_checkout as _pin,
)
from tools.quality.tests.docs_site.results_test_support import (
    put_result as _put,
)
from tools.quality.tests.docs_site.results_test_support import (
    release_run_context as _release_run_context,
)
from tools.quality.tests.docs_site.results_test_support import (
    strix_device as _strix_device,
)
from tools.quality.tests.docs_site.results_test_support import (
    training_row as _training_row,
)
from tools.quality.tests.docs_site.results_test_support import (
    write_probe_evidence as _write_probe_evidence,
)

_CLI_USAGE_EXIT = 2
_BEATEN_ROSTER_COUNT = 3


def _stage_single_route_release_root(checkout: Path) -> tuple[Path, str, str]:
    root = _single_ranked_route_root(checkout)
    shutil.copytree(ROOT / "benchmarks/hardware", root / "benchmarks/hardware")
    shutil.copytree(ROOT / "benchmarks/schemas", root / "benchmarks/schemas")
    code_scope = root / "src/cpp/hip"
    code_scope.mkdir(parents=True)
    shutil.copy2(ROOT / "src/cpp/hip/README.md", code_scope)
    source = _pin(root)
    source_tree = _git(root, "rev-parse", f"{source.revision}^{{tree}}")
    return root, source.revision, source_tree


def test_should_label_beaten_reference_and_keep_engine_times_when_two_engines_beat_reference(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: two GPU engines exceeding the measured reference at batch 16,384, plus one slower row.
    device = _strix_device()
    slow_probe_limits = _gpu_limits(ops_per_sec=9.518e12)
    beat_ref = _forward_ceiling(
        _N2_B16K, "GPU", "219400000", limits=slow_probe_limits, device=device
    )
    assert require_object(beat_ref["audit"], "audit")["engine_exceeds_measured_reference"] is True
    slower_ref = _forward_ceiling(
        _N2_B16K, "GPU", "320000000", limits=slow_probe_limits, device=device
    )
    for plan_id, median_ns, machine_ref in (
        ("cpp-hip-forward-session", "219400000", beat_ref),
        ("cpp-kokkos-forward-session", "219400000", beat_ref),
        ("python-jax-gpu-forward-session", "320000000", slower_ref),
    ):
        _put(
            checkout,
            canonical_json_bytes(
                _forward_row(
                    plan_id,
                    _N2_B16K,
                    median_ns,
                    machine_ref,
                    tol_reason=UNTRACED_BATCH_REASON,
                )
            ),
        )
    base_pin = _pin(checkout)
    evidence = _write_probe_evidence(tmp_path / "hw-beaten.json", commit=base_pin.revision)
    pin = ResultsPin(checkout, base_pin.revision, hardware_limits_path=evidence)
    # When: projecting the results commit without any override file.
    projected = read_preview_results(v010_root, pin)
    markdown = projected.markdown()
    # Then: every engine keeps its time and ranking eligibility, while the measured reference and
    # percentages computed from it carry the beaten-reference label and re-measurement footnote.
    assert len(projected.ceiling_escalations) == 1
    assert projected.ceiling_escalations[0].startswith("multiple_engines_beat_measured_reference:")
    measured_rows = [row for row in projected.rows if row.status == "preview"]
    assert len(measured_rows) == _BEATEN_ROSTER_COUNT
    assert all(row.ranked_eligible is True for row in measured_rows)
    assert all(row.measured_reference_flagged is True for row in measured_rows)
    assert all(row.measurement_error is None for row in measured_rows)
    assert (
        "118.5% of measured reference (compute) (reference beaten by 2 engines; "
        "re-measure reference); 11.3 TFLOPS (matrix work)" in markdown
    )
    assert (
        "81.3% of measured reference (compute) (reference beaten by 2 engines; "
        "re-measure reference); 7.73 TFLOPS (matrix work)" in markdown
    )
    assert (
        "Measured reference flagged (GPU, Forward, batch 16,384): beaten by 2 engines" in markdown
    )
    assert "re-measure" in markdown and "measured again" in markdown
    assert "ceiling_escalations" not in projected.record()
    assert "output_check_escalations" not in projected.record()


def test_should_show_physical_limit_violation_only_in_row_details_when_engine_exceeds_limit(
    checkout: Path, tmp_path: Path
) -> None:
    # Given: a release-complete roster whose single measured row is faster than the chip's limit.
    root, source_rev, source_tree = _stage_single_route_release_root(checkout)
    fast_ref = _forward_ceiling(
        _N2_B1, "GPU", "300000", limits=_gpu_limits(), device=_strix_device()
    )
    assert require_object(fast_ref["audit"], "audit")["engine_exceeds_theoretical"] is True
    row_doc = _forward_row("cpp-hip-forward-session", _N2_B1, "300000", fast_ref)
    row_doc["run_context"] = _release_run_context(source_rev, source_tree)
    _put(checkout, canonical_json_bytes(row_doc))
    _fill_did_not_run_rows(root, checkout, skip=frozenset({("cpp-hip-forward-session", _N2_B1)}))
    put_run_durations(checkout, ("cpp-hip",), source_commit=source_rev)
    pinned = _pin(checkout)
    evidence = _write_probe_evidence(tmp_path / "hw-physical.json", commit=pinned.revision)
    # When: reading with release requirement (no override file exists or is needed).
    released = read_preview_results(
        root,
        ResultsPin(checkout, pinned.revision, source_rev, hardware_limits_path=evidence),
        requirement="release",
    )
    markdown = released.markdown()
    # Then: the table row headline prints a measurement error (never ranked or showing 0.300 ms in
    # the table row), while the details section and JSON row detail show the observed error.
    measured = next(row for row in released.rows if row.status == "preview")
    assert measured.display == PHYSICAL_LIMIT_HEADLINE
    assert measured.ranked_eligible is False
    assert measured.measurement_error is not None
    assert measured.measurement_error["kind"] == "faster_than_physical_limit"
    assert measured.measurement_error["label"] == "measurement error"
    assert "0.300 ms per forward pass" in str(measured.measurement_error["observed_display"])
    table_lines = [
        line
        for line in markdown.splitlines()
        if line.startswith("| Kamerton's") and "| Forward, batch 1 |" in line
    ]
    assert len(table_lines) == 1
    assert PHYSICAL_LIMIT_HEADLINE in table_lines[0]
    assert "0.300 ms" not in table_lines[0]
    assert "196.7%" not in table_lines[0]
    assert "## Measurement error details" in markdown
    assert "Measurement error (Kamerton's C++ HIP engine, GPU" in markdown
    assert "observed Preview: 0.300 ms per forward pass" in markdown
    assert "196.7% of theoretical limit" in markdown


def test_should_hide_broken_measured_reference_and_keep_engine_time_when_probe_exceeds_limit(
    checkout: Path, v010_root: Path, tmp_path: Path
) -> None:
    # Given: a measured probe faster than vendor bandwidth, while the engine itself is below limit.
    broken_probe_limits = _gpu_limits(bytes_per_sec=400e9)
    ref = _forward_ceiling(
        _N2_B1, "GPU", "1950000", limits=broken_probe_limits, device=_strix_device()
    )
    audit = require_object(ref["audit"], "audit")
    assert audit["measured_reference_exceeds_theoretical"] is True
    assert audit["engine_exceeds_theoretical"] is False
    _put(
        checkout,
        canonical_json_bytes(_forward_row("cpp-hip-forward-session", _N2_B1, "1950000", ref)),
    )
    pinned = _pin(checkout)
    evidence = _write_probe_evidence(tmp_path / "hw-broken-probe.json", commit=pinned.revision)
    # When: projecting the pinned results commit.
    projected = read_preview_results(
        v010_root, ResultsPin(checkout, pinned.revision, hardware_limits_path=evidence)
    )
    # Then: the engine keeps its time and ranking eligibility, theoretical share stays visible,
    # and the broken measured reference prints as not measured.
    measured = next(row for row in projected.rows if row.status == "preview")
    assert measured.ranked_eligible is True
    assert measured.measurement_error is None
    assert "1.95 ms per forward pass" in measured.display
    assert (
        measured.machine_reference_display == "30.3% of theoretical (memory bandwidth); "
        "measured reference rejected: faster than the physical limit"
    )


def test_should_hold_release_build_when_output_check_or_declared_repeatability_fails(
    checkout: Path, tmp_path: Path
) -> None:
    # Given: a release-complete roster with a failed forward output check, then a declared
    # repeatable training row whose starts gave different results.
    root, source_rev, source_tree = _stage_single_route_release_root(checkout)
    good_ref = _forward_ceiling(
        _N2_B1, "GPU", "1950000", limits=_gpu_limits(), device=_strix_device()
    )
    failed_fwd = _forward_row("cpp-hip-forward-session", _N2_B1, "1950000", good_ref)
    failed_fwd["output_check"] = forward_output_check(
        outcome="failed", reason_code="nonfinite_output", tolerance_status=None
    )
    failed_fwd["run_context"] = _release_run_context(source_rev, source_tree)
    _put(checkout, canonical_json_bytes(failed_fwd))
    _fill_did_not_run_rows(root, checkout, skip=frozenset({("cpp-hip-forward-session", _N2_B1)}))
    fwd_pin = _pin(checkout)
    fwd_evidence = _write_probe_evidence(tmp_path / "hw-fwd-fail.json", commit=fwd_pin.revision)
    # When: reading with requirement="release" on the failed forward output check.
    # Then: release fails closed with no override option.
    with pytest.raises(ValueError, match="active output-check failures"):
        read_preview_results(
            root,
            ResultsPin(checkout, fwd_pin.revision, source_rev, hardware_limits_path=fwd_evidence),
            requirement="release",
        )
    # And: a declared-repeatable training mismatch keeps its time and label yet holds release.
    for item in (checkout / "results").glob("*.json"):
        item.unlink()
    mismatched_train = _training_row("cpp-hip-forward-session", "731600000", None)
    require_object(mismatched_train["measurements"], "measurements")["labels"] = [
        LABEL_STARTS_DIFFERENT_RESULTS
    ]
    mismatched_train["output_check"] = training_output_check(
        repeatability={
            "status": "mismatched",
            "scope": REPEATABILITY_FULL_STATE,
            "repeat_count": 3,
            "declared_repeatable": True,
        }
    )
    train_context = _release_run_context(source_rev, source_tree)
    require_object(train_context["command"], "command")["template_id"] = (
        "preview_training_network2_batch16384_adamw32_v1"
    )
    mismatched_train["run_context"] = train_context
    _put(checkout, canonical_json_bytes(mismatched_train))
    _fill_did_not_run_rows(
        root,
        checkout,
        skip=frozenset({("cpp-hip-forward-session", "network_2_batch16384_adamw32")}),
    )
    train_pin = _pin(checkout)
    preview = read_preview_results(root, ResultsPin(checkout, train_pin.revision, source_rev))
    measured_train = next(row for row in preview.rows if row.status == "preview")
    assert "731.6 ms per training step" in measured_train.display
    assert "starts gave different results" in measured_train.display
    assert measured_train.ranked_eligible is False
    with pytest.raises(ValueError, match="training_repeatability_mismatch"):
        read_preview_results(
            root,
            ResultsPin(checkout, train_pin.revision, source_rev),
            requirement="release",
        )


def test_should_reject_removed_acknowledgements_flag_and_omit_manifest_key_when_cli_runs(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a release-complete docs checkout whose row exceeds the physical limit (no ack file).
    docs_root, data, source = stage_cli_docs_release_fixture(
        tmp_path, checkout, exceed_theoretical=True
    )
    assert data.hardware_limits_path is not None
    # When: invoking CLI with the removed --maintainer-acknowledgements flag, then cleanly without.
    monkeypatch.setattr(
        sys,
        "argv",
        ["kamerton_quality.docs_site", "build", "--maintainer-acknowledgements", "ack.json"],
    )
    with pytest.raises(SystemExit) as caught:
        docs_site_main()
    assert caught.value.code == _CLI_USAGE_EXIT
    assert "unrecognized arguments: --maintainer-acknowledgements" in capsys.readouterr().err
    args = [
        "--repository-root",
        str(docs_root),
        "--output",
        "build/docs-site",
        "--results-root",
        str(checkout),
        "--results-revision",
        data.revision,
        "--public-source-revision",
        source.revision,
        "--results-hardware-limits",
        str(data.hardware_limits_path),
        "--require-release-metadata",
    ]
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "build", *args])
    docs_site_main()
    monkeypatch.setattr(sys, "argv", ["kamerton_quality.docs_site", "check", *args])
    docs_site_main()
    # Then: release build succeeds with the measurement-error details and no ack manifest field.
    manifest = json.loads((docs_root / "build/docs-site/build-manifest.json").read_bytes())
    results_html = (docs_root / "build/docs-site/results.html").read_text(encoding="utf-8")
    assert "maintainer_acknowledgements_sha256" not in manifest
    assert "Measurement error details" in results_html
    assert "faster than the chip" in results_html


def test_should_escalate_forward_repeatability_mismatch_when_starts_differ() -> None:
    # Given: a forward output_check carrying a declared-repeatable repeatability mismatch.
    check: JsonObject = {
        **forward_output_check(
            outcome="passed",
            tolerance_status="passed",
        ),
        "repeatability": {
            "status": "mismatched",
            "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
            "repeat_count": 3,
            "declared_repeatable": True,
        },
    }
    # When: collecting release output-check escalations for that preview forward row.
    escalations = collect_output_check_escalations(
        [("C++ HIP", "GPU", "network_1_batch1", "preview", check)]
    )
    # Then: the forward repeatability mismatch triggers a release escalation naming the scope.
    assert escalations == (
        "forward_repeatability_mismatch: C++ HIP on GPU network_1_batch1 (final_forward_output)",
    )
    non_repeatable_report: JsonObject = {
        "repeatability": {
            "status": "mismatched",
            "cohorts": [
                {"execution_ids": ["run-a", "run-b", "run-c"], "status": "mismatched"},
            ],
        }
    }
    non_repeatable_rep = forward_repeatability_from_report(
        non_repeatable_report, declared_repeatable=False
    )
    assert non_repeatable_rep == {
        "status": "mismatched",
        "scope": REPEATABILITY_FINAL_FORWARD_OUTPUT,
        "repeat_count": 3,
    }
    non_repeatable_check: JsonObject = {
        **forward_output_check(outcome="passed", tolerance_status="passed"),
        "repeatability": non_repeatable_rep,
    }
    assert (
        collect_output_check_escalations(
            [("C++ HIP", "GPU", "network_1_batch1", "preview", non_repeatable_check)]
        )
        == ()
    )

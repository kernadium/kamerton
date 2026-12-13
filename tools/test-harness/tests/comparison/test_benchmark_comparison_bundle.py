"""Comparison uses ordinary byte/custody replay, even for unqualified fake-engine observations."""

from __future__ import annotations

import shutil
from pathlib import Path

import measurement.test_benchmark_measurement_execution as measurement_fixtures
import pytest
from kamerton_benchmark.comparison.comparison_inputs import comparison_contract
from kamerton_benchmark.comparison.comparison_replay import verify_run
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json, require_object
from kamerton_benchmark.runtime.source_binding import source_projection

measured_bundle = measurement_fixtures.measured_bundle


def copied_run(measured_bundle: Path, tmp_path: Path) -> tuple[JsonObject, JsonObject]:
    """Copy only the current fixture's own bundle, keeping the earlier fixture unchanged."""
    bundle = tmp_path / measured_bundle.name
    shutil.copytree(measured_bundle, bundle)
    raw = load_json(bundle / "raw.json", "observations", canonical=True)
    report = load_json(bundle / "report.json", "report", canonical=True)
    binding = require_object(raw["binding"], "binding")
    source = source_projection(binding)
    declaration: JsonObject = {
        "arms": {"baseline": {"source": source, "plan": {"sha256": raw["plan_sha256"]}}},
        "contract": comparison_contract(load_json(bundle / "plan.json", "plan", canonical=True)),
        "measurement_lock": raw["measurement_lock"],
    }
    run: JsonObject = {
        "ordinal": 0,
        "label": "baseline",
        "started_ns": 1,
        "finished_ns": 2,
        "bundle": bundle.name,
        "raw": raw,
        "report": report,
    }
    return run, declaration


def test_should_replay_all_ordinary_artifacts_when_labelled_run_uses_a_real_fake_engine_bundle(
    measured_bundle: Path,
    tmp_path: Path,
) -> None:
    # Given: retained supervised fake-engine observations with no qualification or speed claim.
    run, declaration = copied_run(measured_bundle, tmp_path)
    # When: comparison replay invokes the unchanged ordinary bundle/custody verifier.
    report = verify_run(tmp_path, run, declaration, 0)
    # Then: all actual capture inputs/outputs are authenticated without upgrading their meaning.
    assert report == run["report"] and report["qualification"] == "unqualified"
    assert report["publication_eligible"] is False


def test_should_refuse_ordinary_artifact_corruption_when_labelled_snapshot_is_unchanged(
    measured_bundle: Path,
    tmp_path: Path,
) -> None:
    # Given: the current test's copied ordinary bundle is corrupted after its labelled snapshot.
    run, declaration = copied_run(measured_bundle, tmp_path)
    path = tmp_path / str(run["bundle"]) / "raw.json"
    path.write_bytes(path.read_bytes() + b"\n")
    # When: the compare step validates the original manifest before reading summary timings.
    with pytest.raises(BenchmarkError, match="artifact identity differs: raw") as caught:
        verify_run(tmp_path, run, declaration, 0)
    # Then: a still-consistent comparison label cannot rescue the corrupted ordinary artifact.
    assert caught.value.code == "BENCH_MANIFEST_DIGEST"

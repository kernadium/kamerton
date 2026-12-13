"""Tests for per-route tuning switches, empty-root refusal, and choice_source."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.publication.same_computation import (
    STORE_VARIABLE,
    declared_tuning_fill_environment,
    declared_tuning_roots,
    engine_environment,
)
from kamerton_benchmark.route_runner import tuning as route_tuning
from kamerton_benchmark.route_runner.tuning import (
    TuningFillRequest,
    run_tuning_fill,
    summarize_choice_source,
)
from kamerton_benchmark.storage.store import FileStore

_REPO_ROOT = Path(__file__).resolve().parents[4]
_TRITON_EXECUTION: JsonObject = {
    "engine_id": "python_triton",
    "backend_id": "gpu_triton",
    "provider_id": "project_owned_triton",
    "device_id": "hip_gpu0",
}
_BURN_EXECUTION: JsonObject = {
    "engine_id": "rust_burn",
    "backend_id": "burn_rocm",
    "provider_id": "burn",
    "device_id": "hip_device_0",
}
_CUBECL_EXECUTION: JsonObject = {
    "engine_id": "rust_cubecl",
    "backend_id": "cubecl_hip",
    "provider_id": "project_owned_cubecl",
    "device_id": "hip_device_0",
}


def test_should_declare_triton_tuning_switch_when_building_untimed_vs_measured_env() -> None:
    # Given: Live tuning-choice-roots.json declarations for Triton, Burn, and untuned CubeCL.
    triton_roots = declared_tuning_roots(_REPO_ROOT, _TRITON_EXECUTION)
    cubecl_roots = declared_tuning_roots(_REPO_ROOT, _CUBECL_EXECUTION)
    triton_fill = declared_tuning_fill_environment(_REPO_ROOT, _TRITON_EXECUTION)
    burn_fill = declared_tuning_fill_environment(_REPO_ROOT, _BURN_EXECUTION)
    cubecl_fill = declared_tuning_fill_environment(_REPO_ROOT, _CUBECL_EXECUTION)
    # When: Building child environment for untimed fill vs measured launch.
    harness = {STORE_VARIABLE: "/nonexistent/store", "KAMERTON_TRITON_TILE_TUNING": "1"}
    untimed_env = engine_environment({}, triton_roots, harness, fill_variables=tuple(triton_fill))
    measured_env = engine_environment({}, triton_roots, harness)
    # Then: Triton declares KAMERTON_TRITON_TILE_TUNING=1 per route, CubeCL declares no roots.
    assert triton_roots == ["triton-tile-choices"]
    assert cubecl_roots == []
    assert triton_fill == {"KAMERTON_TRITON_TILE_TUNING": "1"}
    assert burn_fill == {} and cubecl_fill == {}
    assert untimed_env["KAMERTON_TRITON_TILE_TUNING"] == "1"
    assert "KAMERTON_TRITON_TILE_TUNING" not in measured_env


def test_should_apply_triton_fill_switch_and_refuse_when_root_gained_zero_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A cold tuning store and a Triton fill request carrying its declared switch.
    monkeypatch.delenv("KAMERTON_TRITON_TILE_TUNING", raising=False)
    store_dir = tmp_path / "tuning-store"
    observed_switches: list[str | None] = []
    write_choices = False

    def fake_execute(
        _root: Path, _store: FileStore, _plan: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        observed_switches.append(os.environ.get("KAMERTON_TRITON_TILE_TUNING"))
        if write_choices:
            target = store_dir / "triton-tile-choices" / "machine.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('{"choices":{}}\n', encoding="utf-8")
            raise BenchmarkError("BENCH_TUNING_CHOICES_CHANGED", "tile choices saved")
        return {"result_bundles": []}

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    request = TuningFillRequest(
        route_id="python-triton-gpu",
        tuning_roots=("triton-tile-choices",),
        reads_tuning_phase=False,
        correctness_plan=Path("plans/triton/correctness-plan.json"),
        store_path=store_dir,
        mode="auto",
        workload_key="a" * 64,
        fill_environment=(("KAMERTON_TRITON_TILE_TUNING", "1"),),
    )
    # When: First fill writes zero files, and second fill saves tile choices under the root.
    empty_state = tmp_path / "state-empty"
    empty_state.mkdir()
    with (
        closing(FileStore(empty_state)) as parent_store,
        pytest.raises(BenchmarkError, match="zero saved choices") as failure,
    ):
        run_tuning_fill(_REPO_ROOT, parent_store, request)
    empty_env_clean = "KAMERTON_TRITON_TILE_TUNING" not in os.environ
    empty_marker_exists = (store_dir / "filled-workloads").exists()

    write_choices = True
    filled_state = tmp_path / "state-filled"
    filled_state.mkdir()
    with closing(FileStore(filled_state)) as parent_store:
        status = run_tuning_fill(_REPO_ROOT, parent_store, request)

    # Then: Empty fill refuses with BENCH_TUNING_FILL_EMPTY, filled succeeds, and env is restored.
    assert failure.value.code == "BENCH_TUNING_FILL_EMPTY"
    assert empty_env_clean and not empty_marker_exists
    assert status == "completed"
    assert observed_switches == ["1", "1"]
    assert "KAMERTON_TRITON_TILE_TUNING" not in os.environ
    assert list((store_dir / "filled-workloads" / "python-triton-gpu").glob("*.json"))


def test_should_refuse_non_xla_fill_when_declared_root_remains_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A Triton GPU fill that creates the declared root directory without saving any file.
    route_id = "python-triton-gpu"
    root_name = "triton-tile-choices"
    store_dir = tmp_path / f"store-{route_id}"

    def fake_execute(
        _root: Path, _store: FileStore, _plan: Path, *, retry_when_busy: bool
    ) -> JsonObject:
        del retry_when_busy
        (store_dir / root_name).mkdir(parents=True, exist_ok=True)
        return {"result_bundles": []}

    monkeypatch.setattr(route_tuning, "execute_plan_in_store", fake_execute)
    request = TuningFillRequest(
        route_id=route_id,
        tuning_roots=(root_name,),
        reads_tuning_phase=False,
        correctness_plan=Path(f"plans/{route_id}/correctness-plan.json"),
        store_path=store_dir,
        mode="auto",
        workload_key="b" * 64,
    )
    # When: Fill runs without creating saved choice files.
    state_dir = tmp_path / f"state-{route_id}"
    state_dir.mkdir()
    with (
        closing(FileStore(state_dir)) as parent_store,
        pytest.raises(BenchmarkError, match="zero saved choices") as failure,
    ):
        run_tuning_fill(_REPO_ROOT, parent_store, request)
    # Then: Empty root refuses and writes no workload marker.
    assert failure.value.code == "BENCH_TUNING_FILL_EMPTY"
    assert not (store_dir / "filled-workloads").exists()


_UNKNOWN_CHOICE: JsonObject = {
    "choice_source": "unknown",
    "tuning_applied": None,
    "launch_choice_sources": [],
}


def _scored_observation(sample_id: str, request_id: str, ordinal: int = 0) -> JsonObject:
    return {
        "position": {"stage": "score", "ordinal": ordinal},
        "sample": {
            "stage": "score",
            "sample_id": sample_id,
            "request_id": request_id,
            "duration_ns": 1_000_000_000,
        },
    }


def _write_scored_receipt(
    bundle_dir: Path,
    sample_id: str,
    request_id: str,
    measured_choices: list[JsonValue] | None,
) -> None:
    receipt_path = bundle_dir / "samples" / sample_id / "outputs" / "report.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    provenance: JsonObject = (
        {"measured_launch_choices": measured_choices} if measured_choices is not None else {}
    )
    receipt_path.write_bytes(
        canonical_json_bytes({"request_id": request_id, "provenance": provenance})
    )


def _write_cell_report(
    bundle_dir: Path,
    scored_observations: list[JsonValue],
    *,
    report_kind: str = "benchmark",
    extra: JsonObject | None = None,
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    document: JsonObject = {
        "report_kind": report_kind,
        "scored_observations": scored_observations,
        **(extra or {}),
    }
    (bundle_dir / "report.json").write_bytes(canonical_json_bytes(document))


def test_should_export_choice_source_when_measured_launch_receipts_are_verified(
    tmp_path: Path,
) -> None:
    # Given: A populated tuning store plus valid measured-launch receipts (tuned, default, mixed).
    store_dir = tmp_path / "store"
    (store_dir / "triton-tile-choices").mkdir(parents=True)
    (store_dir / "triton-tile-choices" / "other-shape.json").write_text("{}", encoding="utf-8")

    tuned_bundle = tmp_path / "tuned"
    _write_cell_report(tuned_bundle, [_scored_observation("score-0", "req-tuned-0")])
    _write_scored_receipt(
        tuned_bundle,
        "score-0",
        "req-tuned-0",
        [
            {
                "launch_key": "dense_1024",
                "choice_source": "tuned",
                "store_path": "triton-tile-choices/abc.json",
                "stage": "score",
                "sample_id": "score-0",
            }
        ],
    )
    default_bundle = tmp_path / "default"
    _write_cell_report(default_bundle, [_scored_observation("score-0", "req-default-0")])
    _write_scored_receipt(
        default_bundle,
        "score-0",
        "req-default-0",
        [{"launch_key": "dense_1024", "choice_source": "default"}],
    )
    mixed_bundle = tmp_path / "mixed"
    _write_cell_report(mixed_bundle, [_scored_observation("score-0", "req-mixed-0")])
    _write_scored_receipt(
        mixed_bundle,
        "score-0",
        "req-mixed-0",
        [
            {
                "launch_key": "dense_1024",
                "choice_source": "tuned",
                "store_path": "triton-tile-choices/abc.json",
            },
            {"launch_key": "dense_512", "choice_source": "default"},
        ],
    )
    plain_bundle = tmp_path / "plain"
    _write_cell_report(plain_bundle, [_scored_observation("score-0", "req-plain-0")])

    # When: Summarizing measured-launch receipts vs populated-store-only and CPU routes.
    tuned = summarize_choice_source(tuned_bundle, ("triton-tile-choices",), store_dir)
    default = summarize_choice_source(default_bundle, ("triton-tile-choices",), store_dir)
    mixed = summarize_choice_source(mixed_bundle, ("triton-tile-choices",), store_dir)
    populated_unused = summarize_choice_source(plain_bundle, ("triton-tile-choices",), store_dir)
    no_roots = summarize_choice_source(plain_bundle, (), None)

    # Then: Verified measured-launch receipts export exact telemetry; unattributed stays unknown.
    assert tuned == {
        "choice_source": "tuned",
        "tuning_applied": True,
        "launch_choice_sources": [
            {
                "choice_source": "tuned",
                "launch_key": "dense_1024",
                "store_path": "triton-tile-choices/abc.json",
            }
        ],
    }
    assert default["choice_source"] == "default" and default["tuning_applied"] is False
    assert mixed["choice_source"] == "mixed" and mixed["tuning_applied"] is True
    assert populated_unused == _UNKNOWN_CHOICE
    assert no_roots == {
        "choice_source": "none",
        "tuning_applied": False,
        "launch_choice_sources": [],
    }


def test_should_ignore_planted_choice_sources_when_receipts_are_diagnostic_unkeyed_or_mismatched(
    tmp_path: Path,
) -> None:
    # Given: Planted tuned diagnostic/calibration blocks with no measured-launch receipt, plus
    # missing launch_key, mismatched request_id, foreign store_path, incomplete starts, correctness.
    store_dir = tmp_path / "store"
    (store_dir / "triton-tile-choices").mkdir(parents=True)
    (store_dir / "triton-tile-choices" / "other-shape.json").write_text("{}", encoding="utf-8")
    tuned_choice: JsonObject = {
        "launch_key": "dense_1024",
        "choice_source": "tuned",
        "store_path": "triton-tile-choices/abc.json",
    }

    diag_bundle = tmp_path / "diag-only"
    _write_cell_report(
        diag_bundle,
        [_scored_observation("score-0", "req-diag-0")],
        extra={
            "tile_choices": [{"launch_key": "dense_1024", "choice_source": "tuned"}],
            "diagnostics": {"choice_source": "tuned", "launch_key": "dense_1024"},
            "calibration": {"choice_source": "tuned", "launch_key": "dense_1024"},
        },
    )
    _write_scored_receipt(diag_bundle, "calibration-0", "req-cal-0", [tuned_choice])
    _write_scored_receipt(diag_bundle, "score-0", "req-diag-0", None)

    unkeyed_bundle = tmp_path / "unkeyed"
    _write_cell_report(unkeyed_bundle, [_scored_observation("score-0", "req-unkeyed-0")])
    _write_scored_receipt(
        unkeyed_bundle,
        "score-0",
        "req-unkeyed-0",
        [{"choice_source": "tuned", "store_path": "triton-tile-choices/abc.json"}],
    )

    mismatched_bundle = tmp_path / "mismatched-req"
    _write_cell_report(mismatched_bundle, [_scored_observation("score-0", "req-expected")])
    _write_scored_receipt(mismatched_bundle, "score-0", "req-different", [tuned_choice])

    foreign_bundle = tmp_path / "foreign-root"
    _write_cell_report(foreign_bundle, [_scored_observation("score-0", "req-foreign-0")])
    _write_scored_receipt(
        foreign_bundle,
        "score-0",
        "req-foreign-0",
        [{"launch_key": "dense_1024", "choice_source": "tuned", "store_path": "other/abc.json"}],
    )

    partial_bundle = tmp_path / "partial"
    _write_cell_report(
        partial_bundle,
        [
            _scored_observation("score-0", "req-p0", ordinal=0),
            _scored_observation("score-1", "req-p1", ordinal=1),
        ],
    )
    _write_scored_receipt(partial_bundle, "score-0", "req-p0", [tuned_choice])

    correctness_bundle = tmp_path / "correctness"
    _write_cell_report(
        correctness_bundle,
        [_scored_observation("score-0", "req-corr-0")],
        report_kind="correctness",
    )
    _write_scored_receipt(correctness_bundle, "score-0", "req-corr-0", [tuned_choice])

    # When: Summarizing every non-measured, unkeyed, mismatched, foreign, or incomplete bundle.
    summaries = [
        summarize_choice_source(bundle, ("triton-tile-choices",), store_dir)
        for bundle in (
            diag_bundle,
            unkeyed_bundle,
            mismatched_bundle,
            foreign_bundle,
            partial_bundle,
            correctness_bundle,
        )
    ]
    # Then: Every planted or incomplete bundle stays unknown.
    assert all(summary == _UNKNOWN_CHOICE for summary in summaries)


def test_should_refuse_choice_source_when_request_id_is_missing_or_blank(
    tmp_path: Path,
) -> None:
    # Given: Positive scored observation with ONLY request_id removed (plus blank/whitespace IDs)
    # and a valid tuned receipt for a different request placed in the expected sample directory.
    store_dir = tmp_path / "store"
    (store_dir / "triton-tile-choices").mkdir(parents=True)
    tuned_choice: JsonObject = {
        "launch_key": "dense_1024",
        "choice_source": "tuned",
        "store_path": "triton-tile-choices/abc.json",
    }

    missing_bundle = tmp_path / "missing-req-id"
    obs = _scored_observation("score-0", "req-removed")
    sample_without_id = dict(require_object(obs["sample"], "sample"))
    sample_without_id.pop("request_id")
    _write_cell_report(missing_bundle, [{"position": obs["position"], "sample": sample_without_id}])
    _write_scored_receipt(missing_bundle, "score-0", "req-other", [tuned_choice])

    blank_bundle = tmp_path / "blank-req-id"
    _write_cell_report(blank_bundle, [_scored_observation("score-0", "")])
    _write_scored_receipt(blank_bundle, "score-0", "", [tuned_choice])

    whitespace_bundle = tmp_path / "whitespace-req-id"
    _write_cell_report(whitespace_bundle, [_scored_observation("score-0", "   ")])
    _write_scored_receipt(whitespace_bundle, "score-0", "   ", [tuned_choice])

    # When: Summarizing bundles with missing, empty, or whitespace request_id.
    summaries = [
        summarize_choice_source(bundle, ("triton-tile-choices",), store_dir)
        for bundle in (missing_bundle, blank_bundle, whitespace_bundle)
    ]
    # Then: Missing, empty, or whitespace request_id never disables identity matching.
    assert all(summary == _UNKNOWN_CHOICE for summary in summaries)

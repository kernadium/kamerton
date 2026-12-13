"""Training-report fair-comparison integration, Markdown output, and schema parity controls."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.fair_comparison import design_reasons as design_reasons_module
from kamerton_benchmark.fair_comparison.markdown import render_training_fair_comparison_markdown
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.measurement_memory_observer import GPU_SCOPE, HIGH_WATER_SCOPE
from kamerton_benchmark.machine.steady_step_memory import (
    PROCESS_GPU_SCOPE,
    STEADY_MAIN_SCOPE,
    aggregate_session_memory,
)
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.preview.preview_routes import EXECUTION_MODE_CAPTION, Network, Route
from kamerton_benchmark.publication.same_computation import same_computation
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import plan_prefix
from kamerton_benchmark.training_timing.training_report import (
    REPORT_SCHEMA_FILE as TRAINING_REPORT_SCHEMA_FILE,
)
from kamerton_benchmark.training_timing.training_report import training_report
from training_timing.training_plan_support import (
    OUTPUT,
    POINTS,
    STATE,
    plan_options,
    prepared_index,
    scored_train_session_report,
    training_checkout,
)

_ROOT = Path(__file__).resolve().parents[4]
_ROUTE = "dotnet-educational"
_GPU_ROUTE = "python-jax-gpu"


def _hwm_projection(value_bytes: int) -> JsonObject:
    return {
        "per_sample": "authenticated_external_observations_in_sample_records",
        "run_status": "succeeded",
        "step_count": 8,
        "route_reading": "process_high_water",
        "basis": "kernel_process_high_water_not_concurrent_tree_peak",
        "reading": {
            "status": "observed",
            "value_bytes": value_bytes,
            "sample_count": 3,
            "attempt_count": 3,
            "failure_count": 0,
            "scope": HIGH_WATER_SCOPE,
            "reason": None,
        },
        "artifact": None,
        "timed_samples_replaced": False,
        "attribution": HIGH_WATER_SCOPE,
    }


def _gpu_device_wide_projection() -> JsonObject:
    return {
        "per_sample": "authenticated_external_observations_in_sample_records",
        "run_status": "succeeded",
        "step_count": 8,
        "route_reading": "graphics_memory",
        "basis": "largest_sampled_value_not_allocation_peak",
        "reading": {
            "status": "observed",
            "scope": GPU_SCOPE,
            "reason": None,
            "attempt_count": 3,
            "failure_count": 0,
            "devices": [
                {
                    "device_identity": "/sys/devices/pci0000:00/0000:c3:00.0",
                    "vram": {
                        "status": "observed",
                        "value_bytes": 600_000_000,
                        "sample_count": 3,
                        "attempt_count": 3,
                        "failure_count": 0,
                        "scope": GPU_SCOPE,
                        "reason": None,
                        "baseline_bytes": 100_000_000,
                        "maximum_delta_bytes": 500_000_000,
                    },
                    "gtt": {
                        "status": "observed",
                        "value_bytes": 80_000_000,
                        "sample_count": 3,
                        "attempt_count": 3,
                        "failure_count": 0,
                        "scope": GPU_SCOPE,
                        "reason": None,
                        "baseline_bytes": 20_000_000,
                        "maximum_delta_bytes": 60_000_000,
                    },
                }
            ],
        },
        "artifact": None,
        "timed_samples_replaced": False,
        "attribution": "visible_device_wide_not_engine_attributed",
    }


def _scored_report(*, gpu: bool = False) -> JsonObject:
    return {
        **scored_train_session_report(
            estimates=["1035"] * 8, frozen={"W": 4, "R_warm": 3, "N": 8, "L": 20}
        ),
        "route_identity": {
            "build_configuration": {
                "runtime_identity": {
                    "runtime": "python" if gpu else "dotnet",
                    "runtime_version": "3.14.10" if gpu else "10.0.100",
                    "packages": {"jax": "0.12.0"} if gpu else {"dotnet": "10.0.100"},
                }
            }
        },
        "machine": {"physical_core_count": 16, "logical_cpu_count": 32},
        "engine_cpu_set": {"cpus": "0-31", "cpu_count": 32, "physical_core_count": 16},
        "memory_observations": (
            _gpu_device_wide_projection() if gpu else _hwm_projection(160_000_000)
        ),
    }


def _install_cells(monkeypatch: pytest.MonkeyPatch, shown: dict[tuple[str, str], Cell]) -> None:
    def cells(
        _store: FileStore,
        routes: list[Route],
        networks: list[Network],
        *,
        plan_hashes: Mapping[str, str] | None = None,
    ) -> dict[tuple[str, str], Cell]:
        assert plan_hashes is not None
        return {
            (route.plan_id, network.label): shown.get(
                (route.plan_id, network.label), Cell(None, None, "no run yet", None)
            )
            for route in routes
            for network in networks
        }

    monkeypatch.setattr("kamerton_benchmark.training_timing.training_report.collect_cells", cells)


def _make_bundle(tmp_path: Path, name: str) -> Path:
    bundle = tmp_path / name
    bundle.mkdir()
    comp = same_computation(
        environment={"OMP_NUM_THREADS": "16"},
        argv=["engine"],
        child_affinity=list(range(32)),
        engine_reported_threads=None,
        roots=(),
    )
    (bundle / "binding.json").write_bytes(canonical_json_bytes({"same_computation": comp}))
    return bundle


def test_should_keep_timing_once_and_render_separate_memory_columns_when_writing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared checkout with one CPU measured cell, one GPU device-wide cell, and spy.
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    cpu_bundle = _make_bundle(tmp_path, "cpu-bundle")
    gpu_bundle = _make_bundle(tmp_path, "gpu-bundle")
    _install_cells(
        monkeypatch,
        {
            (plan_prefix(_ROUTE), POINTS[0]): Cell(
                _scored_report(gpu=False), 1, None, None, bundle=cpu_bundle
            ),
            (plan_prefix(_GPU_ROUTE), POINTS[0]): Cell(
                _scored_report(gpu=True), 1, None, None, bundle=gpu_bundle
            ),
        },
    )
    load_count = 0
    real_load = design_reasons_module.load_engine_design_reasons

    def counted_load(repo_root: Path) -> dict[str, JsonObject]:
        nonlocal load_count
        load_count += 1
        return real_load(repo_root)

    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.training_report.load_engine_design_reasons",
        counted_load,
    )
    output_json = root / "build/training-report.json"
    output_md = root / "build/training-report.md"

    # When: running training-report with --markdown-output via the public CLI.
    exit_code = cli.main(
        [
            "training-report",
            "--repository-root",
            str(root),
            "--state-root",
            str(root / STATE),
            "--plans",
            str(root / OUTPUT / "training-plans.json"),
            "--output",
            str(output_json),
            "--markdown-output",
            str(output_md),
            "--json",
        ]
    )

    # Then: reasons load once, timing appears once per row, and GPU memory is never called observed.
    assert exit_code == 0
    assert load_count == 1
    document = json.loads(output_json.read_bytes())
    validate_public_document(_ROOT, TRAINING_REPORT_SCHEMA_FILE, document)
    rows = [require_object(item, "row") for item in require_array(document["rows"], "rows")]
    cpu_row = next(
        row for row in rows if row["route_id"] == _ROUTE and row["point_id"] == POINTS[0]
    )
    gpu_row = next(
        row for row in rows if row["route_id"] == _GPU_ROUTE and row["point_id"] == POINTS[0]
    )
    assert "step_times" in cpu_row
    cpu_fc = require_object(cpu_row["fair_comparison"], "cpu fair_comparison")
    assert "step_timing" not in cpu_fc
    assert set(cpu_fc) == {
        "framework_versions",
        "compute_threads",
        "external_memory",
        "design_reasons",
    }
    assert require_object(cpu_row["step_times"], "step_times")["step_estimate_basis"] == (
        "ordinary_train_session_completed_work_v1"
    )
    gpu_mem = require_object(
        require_object(gpu_row["fair_comparison"], "gpu fc")["external_memory"], "ext mem"
    )
    assert require_object(gpu_mem["gpu_memory"], "gpu memory")["status"] == "not_recorded"
    markdown = output_md.read_text(encoding="utf-8")
    assert "| External Main Memory | External GPU Memory |" in markdown
    assert "HWM 152.6 MiB (160000000 B)" in markdown
    assert "not_recorded (device-wide only; not per-process)" in markdown
    assert "600000000 B" not in markdown
    assert EXECUTION_MODE_CAPTION in markdown
    assert markdown == render_training_fair_comparison_markdown(document)


def _inject_training_schema_fault(document: JsonObject, fault: str) -> None:
    row = require_object(require_array(document["rows"], "rows")[0], "row")
    fc = require_object(row["fair_comparison"], "fair_comparison")
    if fault == "extra-fair-comparison-field":
        fc["unexpected"] = True
    elif fault == "recorded-versionless-framework":
        require_object(fc["framework_versions"], "versions").update(
            status="recorded",
            source="route_identity.runtime_identity",
            runtime="python",
            runtime_version=None,
            components=[],
            reason=None,
        )
    elif fault == "recorded-threads-without-controls":
        require_object(fc["compute_threads"], "threads").update(
            status="recorded",
            machine_physical_core_count=16,
            allocated_cpu_set="0-31",
            allocated_cpu_count=32,
            configured_thread_controls=None,
            reason=None,
        )
    elif fault == "observed-main-memory-without-counter":
        main = require_object(
            require_object(fc["external_memory"], "ext")["main_memory"], "main_memory"
        )
        main.update(status="observed", process_high_water=None, reason=None)
    elif fault == "gpu-memory-marked-observed":
        gpu = require_object(
            require_object(fc["external_memory"], "ext")["gpu_memory"], "gpu_memory"
        )
        gpu.update(status="observed", reason="device-wide")
    elif fault == "null-source-with-counter":
        ext = require_object(fc["external_memory"], "ext")
        ext["source"] = None
        require_object(ext["main_memory"], "main").update(
            status="not_recorded",
            process_high_water={
                "status": "unknown",
                "reason": "external_memory_observation_not_available",
            },
            reason="external_memory_observation_not_available",
        )
    elif fault == "non-null-source-without-counters":
        ext = require_object(fc["external_memory"], "ext")
        ext["source"] = "memory_observations"
        require_object(ext["main_memory"], "main").update(
            status="not_recorded", process_high_water=None, reason="none"
        )
        require_object(ext["gpu_memory"], "gpu").update(
            status="not_applicable", graphics_memory=None, reason="cpu"
        )
    elif fault == "no-estimate-with-median":
        row.update(status="no_estimate", reason="stopped early")
    else:
        times = require_object(row["step_times"], "step_times")
        times["spread"] = None


@pytest.mark.parametrize(
    ("fault", "expected_path", "expected_detail"),
    [
        pytest.param(
            "extra-fair-comparison-field",
            "/rows/0/fair_comparison",
            "Additional properties are not allowed ('unexpected'",
            id="extra-fair-comparison-field",
        ),
        pytest.param(
            "recorded-versionless-framework",
            "/rows/0/fair_comparison/framework_versions",
            "is not valid under any of the given schemas",
            id="parity-versionless-framework-versions",
        ),
        pytest.param(
            "recorded-threads-without-controls",
            "/rows/0/fair_comparison/compute_threads/configured_thread_controls",
            "should not be valid under {'type': 'null'}",
            id="parity-recorded-threads-require-controls",
        ),
        pytest.param(
            "observed-main-memory-without-counter",
            "/rows/0/fair_comparison/external_memory/main_memory/process_high_water",
            "should not be valid under {'type': 'null'}",
            id="parity-observed-main-memory-requires-counter",
        ),
        pytest.param(
            "gpu-memory-marked-observed",
            "/rows/0/fair_comparison/external_memory/gpu_memory/graphics_memory",
            "should not be valid under {'type': 'null'}",
            id="parity-gpu-memory-observed-requires-per-process-counter",
        ),
        pytest.param(
            "null-source-with-counter",
            "/rows/0/fair_comparison/external_memory/main_memory/process_high_water",
            "is not of type 'null'",
            id="parity-null-source-forbids-counters",
        ),
        pytest.param(
            "non-null-source-without-counters",
            "/rows/0/fair_comparison/external_memory",
            "is not valid under any of the given schemas",
            id="parity-non-null-source-requires-counter",
        ),
        pytest.param(
            "no-estimate-with-median",
            "/rows/0/step_times/median_step_ns",
            "is not of type 'null'",
            id="parity-no-estimate-forbids-median",
        ),
        pytest.param(
            "median-without-spread",
            "/rows/0/step_times/spread",
            "should not be valid under {'type': 'null'}",
            id="parity-median-requires-spread",
        ),
    ],
)
def test_should_keep_python_extractors_and_public_schema_in_agreement_when_validating_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    expected_path: str,
    expected_detail: str,
) -> None:
    # Given: a schema-valid training report with one Python-enforced invariant violated in JSON.
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _ROUTE))
    bundle = _make_bundle(tmp_path, "parity-bundle")
    _install_cells(
        monkeypatch,
        {(plan_prefix(_ROUTE), POINTS[0]): Cell(_scored_report(), 1, None, None, bundle=bundle)},
    )
    with closing(FileStore(root / STATE)) as store:
        document = copy.deepcopy(
            training_report(root, store, root / OUTPUT / "training-plans.json")
        )
    rows = [require_object(item, "row") for item in require_array(document["rows"], "rows")]
    measured = next(row for row in rows if row["status"] == "measured")
    document["rows"] = [measured]
    validate_public_document(_ROOT, TRAINING_REPORT_SCHEMA_FILE, document)
    _inject_training_schema_fault(document, fault)

    # When: validating the mutated document against training-report.schema.json.
    with pytest.raises(BenchmarkError) as refusal:
        validate_public_document(_ROOT, TRAINING_REPORT_SCHEMA_FILE, document)

    # Then: schema validation refuses with the exact offending path and detail matching Python.
    assert refusal.value.code == "BENCH_PUBLIC_SCHEMA"
    assert expected_path in str(refusal.value)
    assert expected_detail in str(refusal.value)


def _drm_fdinfo_session_observation() -> JsonObject:
    return {
        "main_memory": {
            "status": "observed",
            "value_bytes": 1_826_979_840,
            "clear_refs_reset_applied": True,
            "sample_count": 1,
            "attempt_count": 1,
            "failure_count": 0,
            "scope": STEADY_MAIN_SCOPE,
            "reason": None,
        },
        "gpu_memory": {
            "status": "observed",
            "value_bytes": 7_986_466_816,
            "vram_bytes": 1_220_608,
            "gtt_bytes": 7_985_246_208,
            "polling_interval_ns": 100_000_000,
            "final_poll_attempted": True,
            "client_ids_deduplicated": True,
            "sample_count": 104,
            "attempt_count": 104,
            "failure_count": 0,
            "scope": PROCESS_GPU_SCOPE,
            "reason": None,
        },
    }


def test_should_render_observed_per_process_gpu_memory_when_training_report_uses_drm_fdinfo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a GPU training report carrying a real aggregate_session_memory drm-fdinfo observation.
    root = training_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, _GPU_ROUTE))
    gpu_bundle = _make_bundle(tmp_path, "gpu-drm-bundle")
    observed_report = _scored_report(gpu=True)
    observed_report.pop("memory_observations")
    observed_report["external_memory"] = aggregate_session_memory(
        [_drm_fdinfo_session_observation()], is_gpu_route=True
    )
    _install_cells(
        monkeypatch,
        {
            (plan_prefix(_GPU_ROUTE), POINTS[0]): Cell(
                observed_report, 1, None, None, bundle=gpu_bundle
            )
        },
    )
    output_json = root / "build/training-report-drm.json"
    output_md = root / "build/training-report-drm.md"

    # When: training-report writes both JSON and Markdown, and a malformed record is rendered.
    exit_code = cli.main(
        [
            "training-report",
            "--repository-root",
            str(root),
            "--state-root",
            str(root / STATE),
            "--plans",
            str(root / OUTPUT / "training-plans.json"),
            "--output",
            str(output_json),
            "--markdown-output",
            str(output_md),
            "--json",
        ]
    )
    document = json.loads(output_json.read_bytes())
    broken = copy.deepcopy(document)
    gpu_row = next(
        row
        for row in require_array(broken["rows"], "rows")
        if require_object(row, "row")["route_id"] == _GPU_ROUTE
        and require_object(row, "row")["point_id"] == POINTS[0]
    )
    graphics = require_object(
        require_object(
            require_object(require_object(gpu_row, "row")["fair_comparison"], "fc")[
                "external_memory"
            ],
            "ext",
        )["gpu_memory"],
        "gpu",
    )["graphics_memory"]
    require_object(graphics, "graphics").pop("vram_bytes")

    # Then: JSON passes the public schema, Markdown shows flat VRAM/GTT bytes, and missing fails.
    assert exit_code == 0
    validate_public_document(_ROOT, TRAINING_REPORT_SCHEMA_FILE, document)
    markdown = output_md.read_text(encoding="utf-8")
    assert "HWM 1742.3 MiB (1826979840 B)" in markdown
    assert "VRAM 1.2 MiB (1220608 B) / GTT 7615.3 MiB (7985246208 B) (per-process drm-fdinfo)" in (
        markdown
    )
    with pytest.raises(BenchmarkError, match="gpu vram_bytes"):
        render_training_fair_comparison_markdown(broken)

"""A contained checkout with stubbed .NET builds, two training points and the training plans."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from kamerton_benchmark.learning.route_cells import PlanPreparationOptions
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session.parameters import TRAIN_SPEED_SCOPE
from kamerton_benchmark.training_timing.plan_writer import (
    TrainingPlanOptions,
    prepare_training_plans,
)
from learning.learning_route_support import (
    copy_plan_metadata,
    install_built_route_stubs,
    stub_source_identity,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
OUTPUT = Path("build/benchmark/training-plans/trial")
# The measurement history the run command keeps; state roots stay below build/benchmark.
STATE = Path("build/benchmark/state")
# The smallest release points: network 1 at batch 1 with each release optimizer.
POINTS = ("network_1_batch1_adamw32", "network_1_batch1_hybrid_blockwise_adamw8bit")
_PROFILES = (
    "benchmarks/profiles/network-1-batch1.json",
    "benchmarks/profiles/training-network-1-batch1-adamw32.json",
    "benchmarks/profiles/training-network-1-batch1-hybrid-blockwise-adamw8bit.json",
)


def training_checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Route metadata, two training profiles and .NET builds the plans can bind."""
    copy_plan_metadata(root, REPOSITORY_ROOT)
    (root / "benchmarks/profiles").mkdir()
    for relative in _PROFILES:
        shutil.copy2(REPOSITORY_ROOT / relative, root / relative)
    install_built_route_stubs(monkeypatch, root)
    writer = "kamerton_benchmark.training_timing.plan_writer"
    monkeypatch.setattr(f"{writer}.source_identity", stub_source_identity)
    monkeypatch.setattr(f"{writer}.require_current_build", lambda *_arguments: None)
    (root / "sys_drm/card1/device").mkdir(parents=True)
    return root


def plan_options(root: Path, route: str | None = None, *changed: str) -> TrainingPlanOptions:
    """Options as the command builds them, with this machine's power profile given."""
    return TrainingPlanOptions(
        OUTPUT,
        PlanPreparationOptions(
            route_selector=route,
            lock_path=root / "machine.lock",
            power_profile="performance",
            sysfs_drm_root=root / "sys_drm",
        ),
        changed,
    )


def prepared_index(root: Path, options: TrainingPlanOptions) -> JsonObject:
    """Prepare the plans against an empty measurement history and read the admission table."""
    with closing(FileStore(root / STATE)) as history:
        written = prepare_training_plans(root, history, options)
    return load_json(root / str(written["path"]), "training plans")


def route_points(index: JsonObject) -> dict[str, list[JsonObject]]:
    """Each route's points by route id."""
    points: dict[str, list[JsonObject]] = {}
    for value in require_array(index["routes"], "routes"):
        route = require_object(value, "route")
        points[require_string(route["route_id"], "route id")] = [
            require_object(point, "point") for point in require_array(route["points"], "points")
        ]
    return points


def scored_train_session_report(
    *,
    estimates: list[JsonValue],
    frozen: JsonObject,
) -> JsonObject:
    """Shared scored ordinary_train_session_completed_work_v1 report fields for report tests."""
    return {
        "precision": {
            "median": "1035",
            "minimum": "1000",
            "maximum": "1070",
            "range_over_median": "0.0676",
            "satisfies_precision_rule": True,
        },
        "interval_estimates_ns_per_step": list(estimates),
        "train_session": {
            "outcome": "scored",
            "frozen": frozen,
            "training_inputs": {
                "distinct_example_count": 1536,
                "batch_count": 1536,
                "input_byte_count": 595968,
            },
            "calibration": {
                "sample": {
                    "session_time_budget": {
                        "warm_end": "stable",
                        "warm_slowdown": {"flagged": False},
                    }
                }
            },
            "intervals": [
                {
                    "sample": {
                        "session_time_budget": {
                            "warm_stable": True,
                            "warm_slowdown": {"flagged": False},
                            "load_to_ready_ns": 100_000_000,
                            "finish_duration_ns": 10_000_000,
                        }
                    }
                }
                for _ in estimates
            ],
            "finish_growth_check": {
                "status": "observed",
                "reference_finish_duration_ns": 9_500_000,
                "finish_growth_ratio": "0.0005",
            },
        },
        "qualification": "unqualified",
        "reason": "diagnostic only",
        "timing_scope": SESSION_TIMING_SCOPE,
        "training_speed_scope": TRAIN_SPEED_SCOPE,
    }


def stopped_train_session_metadata() -> JsonObject:
    """Shared unmeasurable_within_plan_limits train_session metadata for report/extractor tests."""
    return {
        "outcome": "unmeasurable_within_plan_limits",
        "frozen": None,
        "training_inputs": {
            "distinct_example_count": 1536,
            "batch_count": 1536,
            "input_byte_count": 595968,
        },
        "calibration": None,
        "intervals": [],
        "finish_growth_check": {
            "status": "not_assessed",
            "reference_finish_duration_ns": None,
            "finish_growth_ratio": None,
        },
    }

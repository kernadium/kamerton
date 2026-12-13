"""Synthetic MEAS-001 policy fixtures for isolated tmp_path repositories and unit tests."""

from __future__ import annotations

import copy
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from kamerton_benchmark.forward_session.settings import (
    MEASUREMENT_SETTINGS_PATH,
    SessionSettings,
    load_session_settings,
)
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.time_budget.time_budget_core import (
    DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    DEFAULT_FORWARD_SCORED_RUN_BUDGET_SECONDS,
    DEFAULT_INTERVAL_COUNT,
    DEFAULT_INTERVALS_PER_START,
    DEFAULT_LOAD_COMPILE_BUDGET_SECONDS,
    DEFAULT_MIN_WARM_ROUNDS,
    DEFAULT_STARTS_PER_POINT,
    DEFAULT_TARGET_DURATION_NS,
    DEFAULT_TRAIN_SCORED_RUN_BUDGET_SECONDS,
    DEFAULT_WARMUP_TIME_CAP_SECONDS,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_POINT_WALL_TIME_LIMIT_SECONDS = 5400

STANDARD_SAMPLING: JsonObject = {
    "interval_count": DEFAULT_INTERVAL_COUNT,
    "starts_per_point": DEFAULT_STARTS_PER_POINT,
    "interval_schedule": [DEFAULT_INTERVALS_PER_START] * DEFAULT_STARTS_PER_POINT,
    "stable_last": 3,
    "stable_ratio_max": "1.10",
}

STANDARD_FORWARD_TIME_BUDGET: JsonObject = {
    "warm_round_target_ns": 500_000_000,
    "warm_minimum_ns": 2_000_000_000,
    "warm_maximum_ns": 30_000_000_000,
    "min_warm_rounds": DEFAULT_MIN_WARM_ROUNDS,
    "warm_time_cap_seconds": DEFAULT_WARMUP_TIME_CAP_SECONDS,
    "target_duration_ns": DEFAULT_TARGET_DURATION_NS,
    "scored_run_budget_seconds": DEFAULT_FORWARD_SCORED_RUN_BUDGET_SECONDS,
    "point_wall_time_limit_seconds": TEST_POINT_WALL_TIME_LIMIT_SECONDS,
    "load_compile_budget_seconds": DEFAULT_LOAD_COMPILE_BUDGET_SECONDS,
    "slowdown_ratio_max": "1.10",
    "evidence_byte_limit": 134_217_728,
    "evidence_file_limit": 4096,
}

STANDARD_TRAIN_TIME_BUDGET: JsonObject = {
    "warm_round_target_ns": 500_000_000,
    "warm_minimum_ns": 2_000_000_000,
    "warm_maximum_ns": 30_000_000_000,
    "min_warm_rounds": DEFAULT_MIN_WARM_ROUNDS,
    "warm_time_cap_seconds": DEFAULT_WARMUP_TIME_CAP_SECONDS,
    "target_duration_ns": DEFAULT_TARGET_DURATION_NS,
    "scored_run_budget_seconds": DEFAULT_TRAIN_SCORED_RUN_BUDGET_SECONDS,
    "point_wall_time_limit_seconds": TEST_POINT_WALL_TIME_LIMIT_SECONDS,
    "load_compile_budget_seconds": DEFAULT_LOAD_COMPILE_BUDGET_SECONDS,
    "slowdown_ratio_max": "1.10",
    "train_input_byte_limit": 33_554_432,
    "train_input_file_limit": 3072,
    "step_safety_limit_seconds": 3600,
    "answer_wait_limit_seconds": DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    "evidence_byte_limit": 134_217_728,
    "evidence_file_limit": 4096,
}

FAST_FORWARD_TIME_BUDGET: JsonObject = {
    "warm_round_target_ns": 1_000_000,
    "warm_minimum_ns": 3_000_000,
    "warm_maximum_ns": 50_000_000,
    "min_warm_rounds": DEFAULT_MIN_WARM_ROUNDS,
    "warm_time_cap_seconds": 60,
    "target_duration_ns": 4_000_000,
    "scored_run_budget_seconds": 120,
    "point_wall_time_limit_seconds": TEST_POINT_WALL_TIME_LIMIT_SECONDS,
    "load_compile_budget_seconds": 60,
    "slowdown_ratio_max": "1.10",
    "evidence_byte_limit": 134_217_728,
    "evidence_file_limit": 4096,
}

FAST_TRAIN_TIME_BUDGET: JsonObject = {
    "warm_round_target_ns": 1_000_000,
    "warm_minimum_ns": 3_000_000,
    "warm_maximum_ns": 50_000_000,
    "min_warm_rounds": DEFAULT_MIN_WARM_ROUNDS,
    "warm_time_cap_seconds": 60,
    "target_duration_ns": 4_000_000,
    "scored_run_budget_seconds": 120,
    "point_wall_time_limit_seconds": TEST_POINT_WALL_TIME_LIMIT_SECONDS,
    "load_compile_budget_seconds": 60,
    "slowdown_ratio_max": "1.10",
    "train_input_byte_limit": 33_554_432,
    "train_input_file_limit": 3072,
    "step_safety_limit_seconds": 3600,
    "answer_wait_limit_seconds": DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    "evidence_byte_limit": 134_217_728,
    "evidence_file_limit": 4096,
}


def synthetic_meas_document(
    *,
    forward_sampling: JsonObject | None = None,
    forward_budget: JsonObject | None = None,
    train_sampling: JsonObject | None = None,
    train_budget: JsonObject | None = None,
) -> JsonObject:
    """Build a synthetic MEAS-001 document with multi-start sampling and scored-RUN budgets."""
    base = load_json(_REPO_ROOT / "spec/decisions/MEAS-001.json", "base MEAS-001")
    document = copy.deepcopy(base)
    normative = require_object(document["normative_value"], "MEAS-001 normative_value")
    fwd = require_object(
        normative["ordinary_forward_session_completed_work"], "forward session procedure"
    )
    fwd["selected_sampling"] = dict(forward_sampling or STANDARD_SAMPLING)
    fwd["selected_time_budget"] = dict(forward_budget or STANDARD_FORWARD_TIME_BUDGET)
    trn = require_object(
        normative["ordinary_train_session_completed_work"], "train session procedure"
    )
    trn["selected_sampling"] = dict(train_sampling or STANDARD_SAMPLING)
    trn["selected_time_budget"] = dict(train_budget or STANDARD_TRAIN_TIME_BUDGET)
    trn["step_safety_limit_reason"] = (
        "Sixty minutes (3600 s) is the longest one training step may hold the shared machine: "
        "a stalled engine cannot hold it indefinitely, and a step that really takes longer is "
        "stopped and recorded as stopped at the step safety limit."
    )
    return document


def synthetic_meas_normative(
    *,
    forward_sampling: JsonObject | None = None,
    forward_budget: JsonObject | None = None,
    train_sampling: JsonObject | None = None,
    train_budget: JsonObject | None = None,
) -> JsonObject:
    """Return normative_value from synthetic_meas_document."""
    doc = synthetic_meas_document(
        forward_sampling=forward_sampling,
        forward_budget=forward_budget,
        train_sampling=train_sampling,
        train_budget=train_budget,
    )
    return require_object(doc["normative_value"], "MEAS-001 normative_value")


def install_synthetic_meas_policy(
    repo_root: Path,
    *,
    forward_sampling: JsonObject | None = None,
    forward_budget: JsonObject | None = None,
    train_sampling: JsonObject | None = None,
    train_budget: JsonObject | None = None,
) -> tuple[JsonObject, str]:
    """Write a synthetic MEAS-001.json into a temporary repository and return (normative, sha)."""
    policy_path = repo_root / "spec/decisions/MEAS-001.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    document = synthetic_meas_document(
        forward_sampling=forward_sampling,
        forward_budget=forward_budget,
        train_sampling=train_sampling,
        train_budget=train_budget,
    )
    payload = canonical_json_bytes(document)
    policy_path.write_bytes(payload)
    normative = require_object(document["normative_value"], "MEAS-001 normative_value")
    return normative, sha256_bytes(payload)


def load_synthetic_session_settings(relative_or_absolute: Path) -> SessionSettings:
    """Load one committed forward settings file against a disposable synthetic MEAS-001.json."""
    relative = (
        relative_or_absolute.relative_to(_REPO_ROOT)
        if relative_or_absolute.is_absolute()
        else relative_or_absolute
    )
    with tempfile.TemporaryDirectory(prefix="kamerton-meas-settings-") as scratch:
        root = Path(scratch)
        for item in (
            Path("spec/decisions/SCEN-001.json"),
            Path("benchmarks/route-names.json"),
            Path("benchmarks/comparison-anchors.json"),
            Path(MEASUREMENT_SETTINGS_PATH),
            relative,
        ):
            dest = root / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_REPO_ROOT / item, dest)
        install_synthetic_meas_policy(root)
        return replace(load_session_settings(root, relative), path=_REPO_ROOT / relative)

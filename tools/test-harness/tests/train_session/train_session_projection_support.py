"""Shared deterministic-clock and bundle-export helpers for train_session tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.publication.public_rows.export import (
    TrainingResultRequest,
    public_training_result_row,
)
from kamerton_benchmark.train_session.parameters import TRAIN_SESSION_BASIS
from meas_policy_test_support import FAST_TRAIN_TIME_BUDGET, STANDARD_SAMPLING
from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)


def fast_train_parameters() -> JsonObject:
    return {
        "measurement_basis": TRAIN_SESSION_BASIS,
        "state_retention": "records_only_diagnostic_v1",
        "train_cycle_length": 2,
        "sampling": dict(STANDARD_SAMPLING),
        "session_time_budget": {
            **FAST_TRAIN_TIME_BUDGET,
            "warm_round_target_ns": 4_000_000,
            "warm_minimum_ns": 12_000_000,
            "warm_maximum_ns": 80_000_000,
            "target_duration_ns": 25_000_000,
            "change": None,
        },
        "precision": {
            "metric": "observed_range_over_median",
            "maximum_ratio": "0.10",
            "positive_estimates_required": True,
        },
        "fitness": {
            "gpu_busy_percent_max": 5,
            "load_average_1m_max": "1.5",
            "competing_accelerator_processes_max": 0,
            "mains_required": True,
            "power_profile": "performance",
        },
        "lock_identity": {"path": "/synthetic/shared.lock", "mode": "shared_host_lock"},
    }


def stabilize_collected_env(metadata: JsonObject) -> None:
    healthy_env: JsonObject = {
        "poll_count": 1,
        "mains_online_throughout": True,
        "profile_values": ["performance"],
        "profile_assessable": True,
    }
    observations = [
        require_object(metadata["calibration"], "cal"),
        *(
            require_object(item, "start")
            for item in require_array(metadata["intervals"], "intervals")
        ),
    ]
    if isinstance(metadata.get("finish_reference"), dict):
        observations.append(require_object(metadata["finish_reference"], "finish_ref"))
    for entry in observations:
        require_object(entry["sample"], "sample")["environment_diagnostics"] = dict(healthy_env)


def install_deterministic_session_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    step_ns: int,
    finish_ns_per_step: int = 0,
) -> None:
    """Pin worker SessionPipe exchange durations to exact step_ns * work_count (real IPC intact)."""
    clock_site = tmp_path / "steady-clock-site"
    clock_site.mkdir()
    (clock_site / "sitecustomize.py").write_text(
        "\n".join(
            (
                "import os",
                "from kamerton_benchmark.ordinary.ordinary_session import decode_body",
                "from kamerton_benchmark.supervision import session_io",
                "_step_ns = int(os.environ.get('KAMERTON_TEST_STEADY_STEP_NS', '0'))",
                "_finish_per_step = int(os.environ.get('KAMERTON_TEST_FINISH_NS_PER_STEP', '0'))",
                "if _step_ns > 0:",
                "    _real_exchange = session_io.SessionPipe.exchange",
                "    _last_ns = [0]",
                "    _steps = [0]",
                "    def _steady_exchange(self, framed_request, timeout_seconds, **kwargs):",
                "        res = _real_exchange(self, framed_request, timeout_seconds, **kwargs)",
                "        frame = decode_body(framed_request[4:])",
                "        kind = frame.get('kind')",
                "        if kind == 'open':",
                "            _last_ns[0] = 0",
                "            _steps[0] = 0",
                "        if kind == 'run':",
                "            count = int(frame['work_count'])",
                "            _steps[0] += count",
                "            dur = _step_ns * count",
                "        elif kind == 'finish':",
                "            dur = 1_000_000 + _finish_per_step * _steps[0]",
                "        else:",
                "            dur = 1_000_000",
                "        started = max(res.started_ns, _last_ns[0])",
                "        completed = started + dur",
                "        _last_ns[0] = completed",
                "        return session_io.SessionExchange(res.body, dur, started, completed)",
                "    session_io.SessionPipe.exchange = _steady_exchange",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    existing = os.environ.get("PYTHONPATH", "")
    updated = os.pathsep.join(part for part in (str(clock_site), existing) if part)
    monkeypatch.setenv("PYTHONPATH", updated)
    monkeypatch.setenv("KAMERTON_TEST_STEADY_STEP_NS", str(step_ns))
    monkeypatch.setenv("KAMERTON_TEST_FINISH_NS_PER_STEP", str(finish_ns_per_step))


def export_training_bundle_row(
    monkeypatch: pytest.MonkeyPatch,
    bundle: Path,
    raw: JsonObject,
    report: JsonObject,
) -> JsonObject:
    metadata = require_object(raw["train_session"], "train_session")
    _plan, _prof, pub_raw, pub_report = _controlled_bundle_documents(root=ROOT, training=True)
    profile = "network_2_batch16384_adamw32"
    pub_report["plan_id"] = f"cpp-hip-training-{profile}"
    pub_raw["measurement_parameters"] = raw["measurement_parameters"]
    pub_raw["train_session"] = metadata
    pub_report.update(
        {
            "measurement_parameters": raw["measurement_parameters"],
            "train_session": metadata,
            "training_speed": report["training_speed"],
            "interval_estimates_ns_per_step": report["interval_estimates_ns_per_step"],
            "precision": report["precision"],
            "start_schedule_summary": report["start_schedule_summary"],
            "reason": str(report["reason"]),
        }
    )
    _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
    monkeypatch.setattr(
        "kamerton_benchmark.publication.public_rows.export.extract_training_step_times",
        lambda rep: {
            "median_step_ns": require_object(rep["training_speed"], "speed")["median_ns"],
            "spread": (
                None
                if rep["precision"] is None
                else {
                    "range_over_median": require_object(rep["precision"], "p")["range_over_median"]
                }
            ),
            "step_estimates_ns": rep["interval_estimates_ns_per_step"],
        },
    )
    return public_training_result_row(TrainingResultRequest(ROOT, bundle, "cpp-hip", profile))

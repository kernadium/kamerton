"""Calibration duration preservation and slow-single-step export CLI tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    JsonObject,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_parameters import train_session_parameters
from kamerton_benchmark.publication.public_rows.export import load_public_result
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainPhase,
    TrainSessionLimits,
    TrainSessionPlan,
    train_policy_step,
    warm_rounds,
    warm_stop,
)
from meas_policy_test_support import (
    FAST_TRAIN_TIME_BUDGET,
    STANDARD_SAMPLING,
    synthetic_meas_normative,
)

from publication.publication_cli_support import (
    build_real_bundle_with_planted_secrets,
    stabilized_run_duration_ns,
)

_ROOT = Path(__file__).resolve().parents[4]
_SLOW_SINGLE_STEP_DELAY_S = 0.006
_SLOW_ALLOWANCE = 1024
_MS = 1_000_000


def _fast_train_budget() -> TrainTimeBudget:
    normative = synthetic_meas_normative(
        train_sampling=STANDARD_SAMPLING,
        train_budget=dict(FAST_TRAIN_TIME_BUDGET),
    )
    return TrainTimeBudget.from_parameters(
        train_session_parameters(normative, train_cycle_length=1, change=None)
    )


def _calibration_exchange(work: int, duration_ns: int) -> JsonObject:
    return {
        "duration_ns": duration_ns,
        "acknowledgement": {"kind": "completed", "completed_work": work},
    }


@pytest.mark.parametrize(
    ("recorded_trace", "expected_warm_end"),
    [
        pytest.param(
            (
                ("ramp", 1, 59_998 * _MS),
                ("warm", 1, 2 * _MS),
                ("calibration", 1, 4 * _MS),
            ),
            "warm_time_cap",
            id="warm-time-cap-below-target-keeps-calibration-run",
        ),
        pytest.param(
            (
                ("ramp", 1, 40 * _MS),
                ("warm", 1, 2 * _MS),
                ("warm", 1, 1 * _MS),
                ("warm", 1, 2 * _MS),
                ("warm", 1, 3 * _MS),
                ("warm", 1, 4 * _MS),
            ),
            "not_stable_at_maximum",
            id="six-round-maximum-stop-keeps-not-stable-label",
        ),
        pytest.param(
            (
                ("ramp", 1, 6 * _MS),
                ("warm", 1, 6 * _MS),
                ("warm", 1, 6 * _MS),
            ),
            "stable",
            id="slow-single-step-steady-3-rounds",
        ),
        pytest.param(
            (
                ("ramp", 1, 2 * _MS),
                ("warm", 1, 2 * _MS),
                ("warm", 1, 2 * _MS),
                ("calibration", 1, 2 * _MS),
                ("calibration", 2, 4 * _MS),
            ),
            "stable",
            id="fast-multi-step-with-calibration-runs",
        ),
    ],
)
def test_should_preserve_policy_actions_and_warm_end_when_stabilizing_calibration_runs(
    recorded_trace: tuple[tuple[str, int, int], ...],
    expected_warm_end: str,
) -> None:
    # Given: recorded FAST_TRAIN_TIME_BUDGET calibration traces covering warm_time_cap with a
    # trailing calibration RUN, six-round not_stable_at_maximum, slow single-step, and multi-step.
    budget = _fast_train_budget()
    plan = TrainSessionPlan("calibration", budget)
    limits = TrainSessionLimits(allowance=_SLOW_ALLOWANCE, prior_scored_run_ns=0)

    # When: stabilizing calibration RUN durations and replaying them through train_policy_step.
    history: list[TrainExchange] = []
    warm_history: list[TrainExchange] = []
    for expected_phase, expected_work, recorded_ns in recorded_trace:
        step = train_policy_step(plan, history, limits)
        assert step == (expected_phase, expected_work)
        dur = stabilized_run_duration_ns(
            "calibration", _calibration_exchange(expected_work, recorded_ns), _MS
        )
        exchange = TrainExchange(cast(TrainPhase, expected_phase), expected_work, dur)
        history.append(exchange)
        if expected_phase in {"ramp", "warm"}:
            warm_history.append(exchange)
    final_step = train_policy_step(plan, history, limits)
    observed_warm_end = warm_stop(
        warm_rounds(warm_history, budget.round_target_ns),
        sum(item.duration_ns for item in warm_history),
        budget,
    )

    # Then: every RUN action, the final policy_complete stop, and the warm_end label are preserved.
    assert final_step == "policy_complete"
    assert observed_warm_end == expected_warm_end


def test_should_export_privacy_safe_row_when_calibration_stops_on_slow_single_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a real verified bundle whose fake step delay (6 ms) exceeds the 4 ms target budget.
    repo_root, bundle, secrets, _commit, _tree = build_real_bundle_with_planted_secrets(
        tmp_path, monkeypatch, step_delay_s=_SLOW_SINGLE_STEP_DELAY_S
    )
    raw_doc = load_json(bundle / "raw.json", "raw", canonical=True)
    train = require_object(raw_doc["train_session"], "train_session")
    cal_budget = require_object(
        require_object(require_object(train["calibration"], "calibration")["sample"], "sample")[
            "session_time_budget"
        ],
        "calibration budget",
    )
    cal_runs = [
        require_object(item, "run") for item in require_array(cal_budget["runs"], "cal runs")
    ]
    frozen = require_object(train["frozen"], "frozen")
    out_dir = tmp_path / "exported"
    out_dir.mkdir()

    # When: exporting a privacy-safe public row from the slow-single-step bundle.
    exit_code = main(
        [
            "export-public-result",
            "--repository-root",
            str(repo_root),
            "--route",
            "dotnet-educational",
            "--profile",
            "network_2_batch16384_adamw32",
            "--bundle",
            str(bundle),
            "--output-directory",
            str(out_dir),
            "--machine-class",
            "workstation",
            "--power-mode",
            "balanced",
            "--runtime-not-applicable",
            "--known-defects-reviewed",
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)

    # Then: calibration ended directly on a warm round with policy_complete and export succeeded.
    assert all(str(run["phase"]) in {"ramp", "warm"} for run in cal_runs)
    assert cal_budget["stop"] == "policy_complete"
    assert frozen["W"] == 1
    assert frozen["N"] == 1
    assert train["finish_reference"] is None
    assert exit_code == 0, envelope
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    written = Path(str(require_object(envelope["data"], "data")["output_path"]))
    exported_text = written.read_text(encoding="utf-8")
    for secret in (*secrets, str(tmp_path)):
        assert secret not in exported_text
    row = load_public_result(written, root=repo_root)
    assert row["outcome"] == "preview"

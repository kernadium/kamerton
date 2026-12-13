"""New warm collector/replay controls through the real worker and synthetic ordinary receipts."""

from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.session_measurement import (
    SESSION_TIMING_SCOPE,
    run_session_sample,
    verify_session_trace,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_evidence import (
    EXCHANGE_INDEX,
    RECEIVED_STREAM,
    SENT_STREAM,
    STDERR_STREAM,
    ExchangeBytes,
    read_session_evidence,
    stderr_reference,
)
from kamerton_benchmark.tuning.tuning_plan import common_warm_work, invocation_context
from ordinary_session_test_support import SOURCE_BINDING, retain_exchanges, session_fixture

_OPEN_EMPTY_WARM_COMMANDS = 3


@pytest.mark.parametrize(
    "historical", [False, True], ids=["before-ready", "old-ready-without-launch"]
)
def test_should_preserve_original_failure_when_no_launch_observation_was_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    historical: bool,
) -> None:
    # Given: a planted ordinary failure with no READY or a historical READY lacking launch time.
    if historical:
        retain_exchanges(
            tmp_path,
            [
                (
                    ExchangeBytes(b"TEST_ONLY_OPEN", b"TEST_ONLY_READY", b""),
                    {"TEST_ONLY_HISTORICAL": True, "stderr": stderr_reference(b"")},
                )
            ],
        )
    original = BenchmarkError("BENCH_SESSION_EOF", "TEST_ONLY_ORIGINAL_MESSAGE")
    invocation = invocation_context(
        _declaration(),
        ("pilot", 2, "baseline"),
        deadline=time.perf_counter_ns() + 30_000_000_000,
        warm=1,
    )
    context = cast(
        MeasurementContext,
        SimpleNamespace(
            adaptive_context=invocation,
            deadline_ns=invocation["deadline_ns"],
            cell=SimpleNamespace(timeout_seconds=5, effective_preparation_timeout_seconds=5),
            store=SimpleNamespace(root=tmp_path),
            bundle=tmp_path,
        ),
    )

    def fail(*_arguments: object, **_options: object) -> JsonObject:
        raise original

    monkeypatch.setattr(measurement_samples, "run_session_sample", fail)
    # When: the actual sample dispatch catches this exact failure.
    with pytest.raises(BenchmarkError) as caught:
        measurement_samples._execute_sample(
            context, Path("ordinary"), tmp_path, {"ordinal": 0}, measure=True
        )
    # Then: no wrapper, load duration, score or new evidence file is manufactured.
    assert caught.value is original
    assert sorted(path.name for path in tmp_path.iterdir()) == (
        sorted((EXCHANGE_INDEX, RECEIVED_STREAM, SENT_STREAM, STDERR_STREAM)) if historical else []
    )


def _declaration() -> JsonObject:
    return {
        "arms": {"baseline": {"source": SOURCE_BINDING}},
        "tuning": {
            "mode": "tuning_v1",
            "purpose": "before",
            "baseline_selection": "frozen_before",
            "fixed_work_count": 1,
            "pilot_block_count": 4,
            "minimum_scored_blocks": 4,
            "wall_budget_seconds": 60,
            "one_step_check": False,
            "selection_history": [],
            "transport": "ordinary_session",
            "warmup": {"batch_work_count": 1, "calibration_work_count": 1},
        },
    }


@pytest.mark.parametrize(
    "tamper",
    [None, "command", "request", "duration", "warm_count"],
    ids=["case-0-none", "case-1-command", "case-2-request", "case-3-duration", "case-4-warm-count"],
)
def test_should_bind_external_warm_batch_to_exact_full_prefix_and_replay_when_checked(
    tmp_path: Path,
    tamper: str | None,
) -> None:
    # Given: the existing full2-update ordinary request, split into W1+N1 on one real child.
    with (
        session_fixture(tmp_path, "good", materialize_source=False) as (
            worker,
            declaration,
            original_directory,
        ),
        closing(FileStore(original_directory.parent.parent.resolve())) as store,
    ):
        bundle = store.root / "session-control"
        directory = bundle / "ordinary"
        invocation = invocation_context(
            _declaration(),
            ("pilot", 2, "baseline"),
            deadline=time.perf_counter_ns() + 30_000_000_000,
            warm=1,
        )
        parameters: JsonObject = {"sampling": {"stable_last": 1, "stable_ratio_max": "1.10"}}
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                worker=worker,
                adaptive_context=invocation,
                store=store,
                bundle=bundle,
                cell=SimpleNamespace(
                    operation="train", timeout_seconds=5, effective_preparation_timeout_seconds=5
                ),
                deadline_ns=invocation["deadline_ns"],
                plan=SimpleNamespace(measurement_parameters=parameters),
            ),
        )
        # When: the warm collector reuses the worker's actual ordinary completion reader.
        result = run_session_sample(context, Path(declaration.work_directory), directory)
        trace = load_json(directory / "session-trace.json", "trace", canonical=True)
        exchanges = require_array(trace["exchanges"], "trace exchanges")
        # Then: the intact trace replays, while altered bindings cannot replay.
        if tamper is None:
            # Final state includes both updates; only the completed N batch supplies time.
            report = load_json(directory / "outputs/report.json", "report")
            assert (
                len(
                    require_array(
                        require_object(report["provenance"], "provenance")["train_steps"],
                        "train steps",
                    )
                )
                == declaration.work_limit
            )
            duration, stability = verify_session_trace(directory, trace, parameters)
            assert duration == result["duration_ns"]
            assert duration > 0
            assert result["timing_scope"] == SESSION_TIMING_SCOPE
            assert stability["stable_work_counts"] == [1]
            assert require_object(exchanges[3], "scored exchange")["duration_ns"] == duration
            assert result["exit_code"] == 0 and result["status"] == "succeeded"
            assert (
                result["load_to_ready"]
                == require_object(exchanges[0], "READY")["load_wall_observation"]
            )
            return
        if tamper == "command":
            # The first warm RUN's command: its slice follows the OPEN and EMPTY frames.
            retained = read_session_evidence(directory)
            offset = len(retained[0].channels.sent) + len(retained[1].channels.sent)
            path = directory / SENT_STREAM
            payload = bytearray(path.read_bytes())
            payload[offset + 4] ^= 1
            path.write_bytes(bytes(payload))
        elif tamper == "request":
            path = directory / "request.json"
            path.write_bytes(path.read_bytes() + b" ")
        elif tamper == "duration":
            exchange = require_object(exchanges[2], "warm exchange")
            acknowledgement = require_object(exchange["acknowledgement"], "acknowledgement")
            acknowledgement["completed_total_work"] = 0
        elif tamper == "warm_count":
            require_object(trace["context"], "trace context")["warm_work_count"] = 0
        # None of these altered bindings can replay as the same completed batch.
        with pytest.raises(BenchmarkError):
            verify_session_trace(directory, trace, parameters)


def test_should_require_both_traces_stable_when_selecting_common_warm_work() -> None:
    # Given: both arms hit stability, but one no longer does at the greater common W.
    left: JsonObject = {"first_stable_work": 3, "stable_work_counts": [3, 4]}
    right: JsonObject = {"first_stable_work": 4, "stable_work_counts": [4]}
    # When: common W4 is admitted, with no unequal adaptive final warm states.
    # Then: the assertion checks this exact declared outcome.
    assert common_warm_work([left, right]) == right["first_stable_work"]
    left["stable_work_counts"] = [3]
    with pytest.raises(BenchmarkError, match="both arms"):
        common_warm_work([left, right])


def test_should_report_insufficient_budget_when_no_stable_position_exists() -> None:
    # Given: a finite calibration cannot silently grow or reset its prefix.
    # When: the declared input is submitted to the subject.
    # Then: the assertions below check the documented outcome.
    with pytest.raises(BenchmarkError, match="no stable W"):
        common_warm_work(
            [
                {"first_stable_work": None, "stable_work_counts": []},
                {"first_stable_work": 3, "stable_work_counts": [3]},
            ]
        )


def test_should_abort_before_scoring_when_fresh_session_is_unstable_at_frozen_work(
    tmp_path: Path,
) -> None:
    # Given: frozen W1 cannot satisfy the declared three-batch stability window.
    with (
        session_fixture(tmp_path, "good", materialize_source=False) as (
            worker,
            declaration,
            original_directory,
        ),
        closing(FileStore(original_directory.parent.parent.resolve())) as store,
    ):
        bundle = store.root / "session-control"
        directory = bundle / "ordinary"
        invocation = invocation_context(
            _declaration(),
            ("score", 20, "baseline"),
            deadline=time.perf_counter_ns() + 30_000_000_000,
            warm=1,
        )
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                worker=worker,
                adaptive_context=invocation,
                store=store,
                bundle=bundle,
                cell=SimpleNamespace(
                    operation="train", timeout_seconds=5, effective_preparation_timeout_seconds=5
                ),
                deadline_ns=invocation["deadline_ns"],
                plan=SimpleNamespace(
                    measurement_parameters={
                        "sampling": {"stable_last": 3, "stable_ratio_max": "1.10"}
                    }
                ),
            ),
        )
        # When: the real collector reaches frozen W before issuing any scored RUN.
        with pytest.raises(BenchmarkError, match="unstable at frozen common W") as caught:
            run_session_sample(context, Path(declaration.work_directory), directory)
        # Then: only OPEN/EMPTY/warm RUN exist; abort retains failure without final outputs.
        assert caught.value.code == "BENCH_TUNING_BUDGET"
        assert len(read_session_evidence(directory)) == _OPEN_EMPTY_WARM_COMMANDS
        response = load_json(directory / "worker-response.json", "aborted completion")
        assert response["status"] == "failed" and "memory_observation" in response
        assert not (directory / "outputs/report.json").exists()
        assert not (directory / "session-trace.json").exists()

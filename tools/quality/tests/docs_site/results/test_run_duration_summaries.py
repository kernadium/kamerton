"""Tests for run-duration summary aggregation, deduplication, and clock consistency."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_quality.docs_site.results import (
    format_elapsed_duration,
    format_run_durations_markdown,
    summarize_run_durations_from_summaries,
)

from tools.quality.tests.docs_site.results.test_preview_results import ROOT

_NS_PER_SECOND = 1_000_000_000
_TWO_ATTEMPTS = 2
_THREE_ATTEMPTS = 3


def sample_summary_docs(*, with_utc: bool = False) -> tuple[JsonObject, JsonObject]:
    fwd_doc: JsonObject = {
        "schema": "kamerton.route-run-summary/v1",
        "kind": "run_routes",
        "dry_run": False,
        "device_filter": "all",
        "tuning_fill": "auto",
        "tuning_store": None,
        "workload_profile": "benchmarks/profiles/network-2-batch1.json",
        "selected_count": 2,
        "succeeded_count": 2,
        "failed_count": 0,
        "summary_path": None,
        "output_path": None,
        "publication_eligible": False,
        "wall_duration_ns": 150 * _NS_PER_SECOND,
        "routes": [
            {
                "route_id": "cpp-hip",
                "status": "succeeded",
                "attempt_number": 2,
                "wall_duration_ns": 60 * _NS_PER_SECOND,
                "prior_attempt": {"attempt_number": 1, "wall_duration_ns": 40 * _NS_PER_SECOND},
            },
            {
                "route_id": "rust-educational",
                "status": "succeeded",
                "wall_duration_ns": 50 * _NS_PER_SECOND,
            },
        ],
    }
    train_doc: JsonObject = {
        "kind": "training_run",
        "dry_run": False,
        "wall_duration_ns": 200 * _NS_PER_SECOND,
        "routes": [
            {
                "route_id": "cpp-hip",
                "points": [
                    {
                        "point_id": "network_2_batch16384_adamw32",
                        "status": "completed",
                        "wall_duration_ns": 180 * _NS_PER_SECOND,
                    }
                ],
            }
        ],
    }
    if with_utc:
        fwd_doc["started_at_utc"] = "2026-12-08T10:00:00Z"
        fwd_doc["finished_at_utc"] = "2026-12-08T10:02:30Z"
        train_doc["started_at_utc"] = "2026-12-08T10:03:30Z"
        train_doc["finished_at_utc"] = "2026-12-08T10:06:50Z"
    return fwd_doc, train_doc


def _assert_retried_attempt_counts(
    tmp_path: Path, fwd_doc: JsonObject, train_doc: JsonObject
) -> None:
    retry_fwd_path = tmp_path / "retry-fwd.json"
    retry_fwd_path.write_bytes(
        canonical_json_bytes(
            {
                **fwd_doc,
                "wall_duration_ns": 30 * _NS_PER_SECOND,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "attempt_number": 2,
                        "wall_duration_ns": 20 * _NS_PER_SECOND,
                        "prior_attempt": {
                            "attempt_number": 1,
                            "wall_duration_ns": 10 * _NS_PER_SECOND,
                        },
                    }
                ],
            }
        )
    )
    retry_fwd = summarize_run_durations_from_summaries(ROOT, [retry_fwd_path])
    assert retry_fwd.engine_durations[0].elapsed_ns == 30 * _NS_PER_SECOND
    assert retry_fwd.engine_durations[0].record_count == _TWO_ATTEMPTS
    retry_train_path = tmp_path / "retry-train.json"
    retry_train_path.write_bytes(
        canonical_json_bytes(
            {
                **train_doc,
                "wall_duration_ns": 240 * _NS_PER_SECOND,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "points": [
                            {
                                "point_id": "network_2_batch16384_adamw32",
                                "status": "completed",
                                "attempt_number": 2,
                                "wall_duration_ns": 180 * _NS_PER_SECOND,
                                "prior_attempt": {
                                    "attempt_number": 1,
                                    "wall_duration_ns": 60 * _NS_PER_SECOND,
                                },
                            }
                        ],
                    }
                ],
            }
        )
    )
    retry_train = summarize_run_durations_from_summaries(ROOT, [retry_train_path])
    assert retry_train.engine_durations[0].elapsed_ns == 240 * _NS_PER_SECOND
    assert retry_train.engine_durations[0].record_count == _TWO_ATTEMPTS


def test_should_deduplicate_by_run_identity_when_counting_retried_summaries(
    tmp_path: Path,
) -> None:
    # Given: canonical run_routes + training_run summaries with output-path copies and envelopes.
    fwd_doc, train_doc = sample_summary_docs()
    fwd_summary = tmp_path / "fwd-summary.json"
    fwd_copy = tmp_path / "fwd-output-copy.json"
    fwd_summary.write_bytes(canonical_json_bytes(fwd_doc) + b"\n")
    fwd_copy.write_bytes(
        canonical_json_bytes(
            {**fwd_doc, "output_path": "/abs/fwd-out.json", "summary_path": "other/summary.json"}
        )
        + b"\n"
    )
    train_summary = tmp_path / "train-summary.json"
    train_env = tmp_path / "train-envelope.json"
    train_with_id: JsonObject = {**train_doc, "run_id": "run-abc"}
    train_summary.write_bytes(canonical_json_bytes(train_with_id) + b"\n")
    train_env.write_bytes(
        canonical_json_bytes(
            {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": "train",
                "status": "success",
                "errors": [],
                "data": {**train_with_id, "summary": {"path": "/abs/train-out.json"}},
            }
        )
        + b"\n"
    )
    # When: summarizing store copy + --output copy + CLI envelope together.
    summary = summarize_run_durations_from_summaries(
        ROOT, [fwd_summary, fwd_copy, fwd_summary, train_summary, train_env]
    )
    # Then: duplicates collapse by run identity and each executed attempt counts once.
    assert summary.total_elapsed_ns == 350 * _NS_PER_SECOND
    by_route = {item.route_id: item for item in summary.engine_durations}
    assert by_route["cpp-hip"].elapsed_ns == 280 * _NS_PER_SECOND
    assert by_route["cpp-hip"].record_count == _THREE_ATTEMPTS
    assert by_route["rust-educational"].elapsed_ns == 50 * _NS_PER_SECOND
    assert format_elapsed_duration(350 * _NS_PER_SECOND) == "5 min 50 s"
    assert format_elapsed_duration(3_665 * _NS_PER_SECOND) == "1 h 1 min 5 s"
    _assert_retried_attempt_counts(tmp_path, fwd_doc, train_doc)


def _invalid_route_and_prior_cases(
    fwd_doc: JsonObject, train_doc: JsonObject
) -> list[tuple[str, JsonObject]]:
    return [
        ("dry.json", {**fwd_doc, "dry_run": True}),
        ("small-total.json", {**fwd_doc, "wall_duration_ns": 10 * _NS_PER_SECOND}),
        (
            "missing-train-wall.json",
            {
                **train_doc,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "points": [{"point_id": "p1", "status": "failed"}],
                    }
                ],
            },
        ),
        (
            "prior-no-wall.json",
            {
                **fwd_doc,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 60 * _NS_PER_SECOND,
                        "prior_attempt": {"attempt_number": 1},
                    }
                ],
            },
        ),
        (
            "nested-prior.json",
            {
                **fwd_doc,
                "wall_duration_ns": 100 * _NS_PER_SECOND,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 30 * _NS_PER_SECOND,
                        "prior_attempt": {
                            "attempt_number": 1,
                            "wall_duration_ns": 20 * _NS_PER_SECOND,
                            "prior_attempt": {"wall_duration_ns": 40 * _NS_PER_SECOND},
                        },
                    }
                ],
            },
        ),
    ]


def _invalid_attempt_and_utc_cases(fwd_doc: JsonObject) -> list[tuple[str, JsonObject]]:
    return [
        (
            "bad-attempt-number.json",
            {
                **fwd_doc,
                "wall_duration_ns": 60 * _NS_PER_SECOND,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "attempt_number": 3,
                        "wall_duration_ns": 30 * _NS_PER_SECOND,
                        "prior_attempt": {
                            "attempt_number": 1,
                            "wall_duration_ns": 20 * _NS_PER_SECOND,
                        },
                    }
                ],
            },
        ),
        (
            "utc-clock-backward.json",
            {
                **fwd_doc,
                "wall_duration_ns": 30 * _NS_PER_SECOND,
                "started_at_utc": "2026-12-08T10:00:00Z",
                "finished_at_utc": "2026-12-08T10:00:01Z",
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 30 * _NS_PER_SECOND,
                    }
                ],
            },
        ),
        (
            "utc-clock-forward-12h.json",
            {
                **fwd_doc,
                "wall_duration_ns": 30 * _NS_PER_SECOND,
                "started_at_utc": "2026-12-08T10:00:00Z",
                "finished_at_utc": "2026-12-08T22:00:30Z",
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 30 * _NS_PER_SECOND,
                    }
                ],
            },
        ),
    ]


def _invalid_summary_cases() -> list[tuple[str, JsonObject]]:
    fwd_doc, train_doc = sample_summary_docs()
    return [
        *_invalid_route_and_prior_cases(fwd_doc, train_doc),
        *_invalid_attempt_and_utc_cases(fwd_doc),
    ]


def test_should_exclude_waits_and_refuse_invalid_docs_when_summarizing_utc_runs(
    tmp_path: Path,
) -> None:
    # Given: UTC-timestamped summaries with a 60 s inter-run wait plus invalid summary mutations.
    utc_fwd, utc_train = sample_summary_docs(with_utc=True)
    utc_fwd_path, utc_train_path = tmp_path / "utc-fwd.json", tmp_path / "utc-train.json"
    utc_fwd_path.write_bytes(canonical_json_bytes(utc_fwd) + b"\n")
    utc_train_path.write_bytes(canonical_json_bytes(utc_train) + b"\n")
    # When: the UTC summaries are aggregated and rendered alongside invalid mutations.
    utc_summary = summarize_run_durations_from_summaries(ROOT, [utc_fwd_path, utc_train_path])
    # Then: total sums the summaries' own walls (350 s) and invalid summary mutations fail.
    assert utc_summary.total_elapsed_ns == 350 * _NS_PER_SECOND
    assert utc_summary.active_attempt_elapsed_ns == 330 * _NS_PER_SECOND
    rendered = format_run_durations_markdown(utc_summary)
    assert "waits between separate runs are not counted" in rendered
    assert "5 min 50 s" in rendered and "5 min 30 s" in rendered
    for name, bad_doc in _invalid_summary_cases():
        bad_path = tmp_path / name
        bad_path.write_bytes(canonical_json_bytes(bad_doc))
        with pytest.raises((ValueError, BenchmarkError)):
            summarize_run_durations_from_summaries(ROOT, [bad_path])


def test_should_sum_walls_and_refuse_clock_jump_when_rerun_spans_next_day(
    tmp_path: Path,
) -> None:
    # Given: a 1 h run and a 10 min rerun on the next day, plus a single summary with a +12 h jump.
    fwd_doc, _train_doc = sample_summary_docs()
    main_run: JsonObject = {
        **fwd_doc,
        "wall_duration_ns": 3600 * _NS_PER_SECOND,
        "started_at_utc": "2026-12-10T10:00:00Z",
        "finished_at_utc": "2026-12-10T11:00:00Z",
        "routes": [
            {
                "route_id": "cpp-hip",
                "status": "succeeded",
                "wall_duration_ns": 3600 * _NS_PER_SECOND,
            }
        ],
    }
    next_day: JsonObject = {
        **fwd_doc,
        "wall_duration_ns": 600 * _NS_PER_SECOND,
        "started_at_utc": "2026-12-11T10:00:00Z",
        "finished_at_utc": "2026-12-11T10:10:00Z",
        "routes": [
            {
                "route_id": "julia-gpu",
                "status": "succeeded",
                "wall_duration_ns": 600 * _NS_PER_SECOND,
            }
        ],
    }
    main_path, rerun_path = tmp_path / "main.json", tmp_path / "rerun.json"
    main_path.write_bytes(canonical_json_bytes(main_run) + b"\n")
    rerun_path.write_bytes(canonical_json_bytes(next_day) + b"\n")
    # When: the next-day summaries are combined and a single-summary +12 h jump is tested.
    combined = summarize_run_durations_from_summaries(ROOT, [main_path, rerun_path])
    # Then: total is 1 h 10 min 0 s (excluding overnight wait) and the +12 h jump fails.
    assert combined.total_elapsed_ns == 4200 * _NS_PER_SECOND
    assert combined.active_attempt_elapsed_ns == 4200 * _NS_PER_SECOND
    rendered = format_run_durations_markdown(combined)
    assert (
        "1 h 10 min 0 s" in rendered and "waits between separate runs are not counted" in rendered
    )
    jump_path = tmp_path / "jump.json"
    jump_path.write_bytes(
        canonical_json_bytes({**next_day, "finished_at_utc": "2026-12-11T22:10:00Z"}) + b"\n"
    )
    with pytest.raises(ValueError, match="contradicts its recorded monotonic wall_duration_ns"):
        summarize_run_durations_from_summaries(ROOT, [jump_path])

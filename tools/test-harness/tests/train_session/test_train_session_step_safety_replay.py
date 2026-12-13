"""Planted replay metadata, terminal-record, and sample-custody tests for step safety stops."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_replay import ReplayContext
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.step_safety import (
    verify_step_safety_stop,
    verify_step_safety_stop_metadata,
)

from train_session.test_train_session_policy import valid_train_parameters

_EXPECTED_REASON = "stopped at the step safety limit"
_TERMINATED_STATUS = "linux_subreaper_procfs_survivors_terminated"
_FAILED_CLEANUP_STATUS = "linux_subreaper_procfs_cleanup_failed"


def _valid_stop_fixture(
    bundle: Path,
) -> tuple[TrainTimeBudget, JsonObject, JsonObject, dict[str, JsonObject], Path]:
    params = valid_train_parameters(cycle_length=2)
    require_object(params["session_time_budget"], "budget")["step_safety_limit_seconds"] = 60
    budget = TrainTimeBudget.from_parameters(params)
    raw_scope: JsonObject = {
        "job_id": "job-unit",
        "attempt_id": "att-unit",
        "campaign_id": "camp-unit",
        "plan_id": "plan-unit",
        "plan_sha256": "1" * 64,
        "binding_sha256": "2" * 64,
        "requested_execution_sha256": "3" * 64,
        "result_identity": "4" * 64,
        "cell_id": "cell-unit",
        "measurement_parameters": params,
    }
    position: JsonObject = {"stage": "calibration", "ordinal": 0}
    sample_id = derived_sample_id(raw_scope, position)
    sample_dir = bundle / "samples" / sample_id
    sample_dir.mkdir(parents=True)
    terminal_path = sample_dir / "session-terminal.json"
    terminal_doc: JsonObject = {
        "kind": "session_terminal",
        "status": "failed",
        "code": "BENCH_SESSION_TIMEOUT",
        "descendant_cleanup_status": _TERMINATED_STATUS,
    }
    terminal_path.write_bytes(canonical_json_bytes(terminal_doc))
    terminal_ref = file_record(bundle, terminal_path)
    state_doc: JsonObject = {
        "status": "interrupted",
        "position": position,
        "cleanup": "eligible_after_record",
    }
    state_path = sample_dir / "state-record.json"
    state_path.write_bytes(canonical_json_bytes(state_doc))
    state_ref = file_record(bundle, state_path)
    metadata: JsonObject = {
        "outcome": "unmeasurable_within_plan_limits",
        "limit_reason": "step_safety_limit",
        "calibration": None,
        "finish_reference": None,
        "intervals": [],
        "step_safety_stop": {
            "stage": "calibration",
            "ordinal": 0,
            "sample_id": sample_id,
            "limit_seconds": 60,
            "reason": _EXPECTED_REASON,
            "terminal_record": terminal_ref,
            "artifact_files": [state_ref, terminal_ref],
        },
    }
    raw: JsonObject = {**raw_scope, "train_session": metadata}
    inventory = {str(state_ref["path"]): state_ref, str(terminal_ref["path"]): terminal_ref}
    return budget, metadata, raw, inventory, sample_dir


def _assert_terminal_document_defects_refused(
    bundle: Path, metadata: JsonObject, budget: TrainTimeBudget, sample_dir: Path, tmp_path: Path
) -> None:
    terminal_path = sample_dir / "session-terminal.json"
    term_cases: tuple[tuple[JsonObject, str, str], ...] = (
        (
            {
                "kind": "session_terminal",
                "status": "failed",
                "code": "BENCH_SESSION_EOF",
                "descendant_cleanup_status": _TERMINATED_STATUS,
            },
            "BENCH_SESSION_REPLAY",
            "not a session timeout",
        ),
        (
            {
                "kind": "session_terminal",
                "status": "failed",
                "code": "BENCH_SESSION_TIMEOUT",
                "descendant_cleanup_status": _FAILED_CLEANUP_STATUS,
            },
            "BENCH_DESCENDANT_CLEANUP",
            "lacks joined descendant cleanup",
        ),
    )
    for bad_doc, code, pattern in term_cases:
        terminal_path.write_bytes(canonical_json_bytes(bad_doc))
        refreshed = deepcopy(metadata)
        require_object(refreshed["step_safety_stop"], "stop")["terminal_record"] = file_record(
            bundle, terminal_path
        )
        with pytest.raises(BenchmarkError, match=pattern) as err_term:
            verify_step_safety_stop_metadata(bundle, refreshed, budget)
        assert err_term.value.code == code

    outside = tmp_path / "external-terminal.json"
    outside.write_bytes(terminal_path.read_bytes())
    terminal_path.unlink()
    terminal_path.symlink_to(outside)
    with pytest.raises(BenchmarkError, match="terminal_record differs") as err_symlink:
        verify_step_safety_stop_metadata(bundle, metadata, budget)
    assert err_symlink.value.code == "BENCH_SESSION_REPLAY"


def _assert_field_exclusivity_and_single_call_replay(
    monkeypatch: pytest.MonkeyPatch,
    paths: tuple[Path, Path],
    docs: tuple[JsonObject, JsonObject, dict[str, JsonObject]],
) -> None:
    bundle, sample_dir = paths
    metadata, raw, inventory = docs
    full_meta: JsonObject = {
        "policy": "session_time_budget",
        "scope_sha256": "5" * 64,
        "started_ns": 1,
        "completed_ns": 2,
        "scored_set_started": False,
        "training_inputs": {},
        "frozen": None,
        "finish_growth_check": {},
        "repeatability_observation": {},
        **metadata,
    }
    for bad_meta in (
        {**full_meta, "limit_reason": "scored_run_budget_seconds"},
        {key: val for key, val in full_meta.items() if key != "step_safety_stop"},
    ):
        with pytest.raises(BenchmarkError, match="train_session metadata") as err_fields:
            verify_train_session_metadata(bundle, {**raw, "train_session": bad_meta})
        assert err_fields.value.code == "BENCH_SCHEMA_FIELDS"

    call_count = 0
    original_verify = verify_step_safety_stop_metadata

    def counting_verify(root: Path, doc: JsonObject, doc_budget: TrainTimeBudget) -> JsonObject:
        nonlocal call_count
        call_count += 1
        return original_verify(root, doc, doc_budget)

    monkeypatch.setattr(
        "kamerton_benchmark.train_session.replay.verify_step_safety_stop_metadata", counting_verify
    )
    monkeypatch.setattr(
        "kamerton_benchmark.train_session.replay.training_input_summary", lambda _p: {}
    )
    monkeypatch.setattr("kamerton_benchmark.train_session.replay.source_projection", lambda _b: {})
    monkeypatch.setattr(
        "kamerton_benchmark.train_session.replay.authenticated_route_repeatability",
        lambda *_a: True,
    )
    (bundle / "profile.json").write_bytes(b"{}")
    verify_train_session_metadata(
        bundle,
        {
            **raw,
            "report_kind": "other",
            "requested_execution": {},
            "binding": {},
            "train_session": full_meta,
        },
    )
    monkeypatch.setattr(
        "kamerton_benchmark.train_session.step_safety.verify_step_safety_sample_record",
        lambda *_a: None,
    )
    (sample_dir / "request.json").write_bytes(b"{}")
    verify_step_safety_stop(ReplayContext(bundle, raw, {}, {}, inventory, set()))
    assert call_count == 1


def test_should_refuse_planted_step_safety_metadata_defects_when_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid synthetic step_safety_stop metadata + terminal fixture on disk
    bundle = tmp_path / "bundle"
    budget, metadata, raw, inventory, sample_dir = _valid_stop_fixture(bundle)
    assert (
        verify_step_safety_stop_metadata(bundle, metadata, budget) == metadata["step_safety_stop"]
    )

    # When: checking field-set exclusivity, single-call replay, and planted stop defects
    _assert_field_exclusivity_and_single_call_replay(
        monkeypatch, (bundle, sample_dir), (metadata, raw, inventory)
    )
    base_stop = require_object(metadata["step_safety_stop"], "stop")
    stop_patches: tuple[tuple[JsonObject, str, str], ...] = (
        ({"stage": "warmup"}, "BENCH_SESSION_REPLAY", "stage is unsupported"),
        ({"stage": "score", "ordinal": 2}, "BENCH_SESSION_REPLAY", "progression"),
        ({"limit_seconds": 120}, "BENCH_SESSION_REPLAY", "limit_seconds differs"),
        ({"reason": "timed out"}, "BENCH_SESSION_REPLAY", "reason differs"),
        (
            {
                "terminal_record": {
                    **require_object(base_stop["terminal_record"], "t"),
                    "path": "samples/x/session-terminal.json",
                }
            },
            "BENCH_SESSION_REPLAY",
            "terminal_record path differs",
        ),
        (
            {
                "terminal_record": {
                    **require_object(base_stop["terminal_record"], "t"),
                    "sha256": "0" * 64,
                }
            },
            "BENCH_SESSION_REPLAY",
            "terminal_record differs",
        ),
    )
    cases: list[tuple[JsonObject, str, str]] = [
        ({**metadata, "step_safety_stop": {**base_stop, **patch}}, code, pattern)
        for patch, code, pattern in stop_patches
    ]
    cases.append(({**metadata, "outcome": "scored"}, "BENCH_SESSION_REPLAY", "outcome is invalid"))
    # Then: every planted single defect refuses with its exact error code and message
    for mutated, expected_code, pattern in cases:
        with pytest.raises(BenchmarkError, match=pattern) as err:
            verify_step_safety_stop_metadata(bundle, mutated, budget)
        assert err.value.code == expected_code

    _assert_terminal_document_defects_refused(bundle, metadata, budget, sample_dir, tmp_path)


def test_should_refuse_planted_sample_custody_defects_when_verifying_step_stop(
    tmp_path: Path,
) -> None:
    # Given: a synthetic stopped-sample ReplayContext fixture
    bundle = tmp_path / "bundle"
    _budget, _metadata, raw, inventory, sample_dir = _valid_stop_fixture(bundle)

    # When: tampering sample_id, artifact custody, or state-record fields
    bad_sample = deepcopy(raw)
    stop = require_object(
        require_object(bad_sample["train_session"], "ts")["step_safety_stop"], "s"
    )
    other_dir = bundle / "samples/sample-forged"
    other_dir.mkdir(parents=True)
    other_term = other_dir / "session-terminal.json"
    other_term.write_bytes((sample_dir / "session-terminal.json").read_bytes())
    stop["sample_id"] = "sample-forged"
    stop["terminal_record"] = file_record(bundle, other_term)
    # Then: verify_step_safety_stop refuses each single defect with exact error code and message
    with pytest.raises(BenchmarkError, match="sample_id differs") as err_sid:
        verify_step_safety_stop(ReplayContext(bundle, bad_sample, {}, {}, inventory, set()))
    assert err_sid.value.code == "BENCH_SESSION_REPLAY"

    # And: artifact custody defects (foreign path, duplicate seen path, inventory mismatch) refuse
    foreign_ref: JsonObject = {
        "path": "samples/other/file.json",
        "byte_count": 2,
        "sha256": "a" * 64,
    }
    bad_foreign = deepcopy(raw)
    require_array(
        require_object(require_object(bad_foreign["train_session"], "ts")["step_safety_stop"], "s")[
            "artifact_files"
        ],
        "files",
    ).append(foreign_ref)
    with pytest.raises(BenchmarkError, match="artifact custody differs") as err_foreign:
        verify_step_safety_stop(
            ReplayContext(
                bundle,
                bad_foreign,
                {},
                {},
                {**inventory, "samples/other/file.json": foreign_ref},
                set(),
            )
        )
    assert err_foreign.value.code == "BENCH_SESSION_REPLAY"

    with pytest.raises(BenchmarkError, match="artifact custody differs") as err_seen:
        verify_step_safety_stop(ReplayContext(bundle, raw, {}, {}, inventory, set(inventory)))
    assert err_seen.value.code == "BENCH_SESSION_REPLAY"

    with pytest.raises(BenchmarkError, match="artifact custody differs") as err_inv:
        verify_step_safety_stop(ReplayContext(bundle, raw, {}, {}, {}, set()))
    assert err_inv.value.code == "BENCH_SESSION_REPLAY"

    # And: state-record status, position, and cleanup mismatches refuse with BENCH_STATE_RECORD
    state_path = sample_dir / "state-record.json"
    base_state = require_object(json.loads(state_path.read_bytes()), "state")
    state_patches: tuple[tuple[JsonObject, str], ...] = (
        ({"status": "succeeded"}, "status or position differs"),
        ({"position": {"stage": "score", "ordinal": 0}}, "status or position differs"),
        ({"cleanup": "retained_for_recovery"}, "lacks completed cleanup"),
    )
    for patch, pattern in state_patches:
        state_path.write_bytes(canonical_json_bytes({**base_state, **patch}))
        new_ref = file_record(bundle, state_path)
        mutated_raw = deepcopy(raw)
        m_stop = require_object(
            require_object(mutated_raw["train_session"], "ts")["step_safety_stop"], "s"
        )
        m_stop["artifact_files"] = [new_ref, m_stop["terminal_record"]]
        new_inv = {**inventory, str(new_ref["path"]): new_ref}
        with pytest.raises(BenchmarkError, match=pattern) as err_state:
            verify_step_safety_stop(ReplayContext(bundle, mutated_raw, {}, {}, new_inv, set()))
        assert err_state.value.code == "BENCH_STATE_RECORD"

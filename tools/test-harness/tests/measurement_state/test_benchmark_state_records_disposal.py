"""Each session-count shape publishes and replays its real point disposal."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from forward_session.session_repo_support import measured_bundle, restore_forward_preparation
from forward_session.time_budget.test_time_budget_report import _session_raw
from kamerton_benchmark.forward_session.time_budget import Exchange, SessionPlan, TimeBudget
from kamerton_benchmark.forward_session.time_budget_collection import CALIBRATION_COUNTS
from kamerton_benchmark.forward_session.time_budget_session import derive_session_record
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement import measurement_state_records
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.measurement.measurement_state_replay import (
    verify_point_record,
)
from kamerton_benchmark.storage.store import FileStore

__all__ = ["measured_bundle"]

_PILOT_MEASURED_WORK = 1024


@pytest.mark.parametrize(
    "policy",
    ["scored", "calibration_limit", "failed_calibration"],
    ids=["scored", "calibration-limit", "failed-calibration"],
)
def test_should_publish_and_replay_real_point_disposal_when_session_count_shape_varies(
    tmp_path: Path, measured_bundle: Path, policy: str
) -> None:
    # Given: Existing full synthetic preparation receipts, not mocked state-record owners.
    raw = _session_raw(measured_bundle, policy)
    if policy == "failed_calibration":
        _stop_point_calibration(raw)
    # This boundary fixture has no ordinary memory invocation; the existing records replay does.
    raw.pop("memory_run", None)
    profile = load_json(measured_bundle / "profile.json", "profile")
    with closing(FileStore(tmp_path / "point-state")) as store:
        bundle = store.create_directory(Path("work/session-point"))
        restore_forward_preparation(store, measured_bundle, bundle)
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                store=store,
                bundle=bundle,
                profile=profile,
                binding=raw["binding"],
                plan=SimpleNamespace(measurement_parameters=raw["measurement_parameters"]),
                session_start=raw["session_start"],
                adaptive_context=None,
            ),
        )
        measurement_state_records.record_point(context)
        # When: The real finalizer publishes counts before removing its owned initial states.
        measurement_state_records.finish_point(store, bundle, raw)
        finished = load_json(bundle / "state-point-finished.json", "finished", canonical=True)
        _assert_session_point_counts(require_object(finished["step_counts"], "counts"), raw, policy)
        verify_point_record(bundle, raw, profile)
        report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
        store.create_once_json(bundle / "raw.json", raw)
        store.create_once_json(bundle / "report.json", report)
        assert (
            load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
            == report
        )
        validate_public_document(
            Path(__file__).resolve().parents[4],
            "command-envelope.schema.json",
            {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": "report",
                "status": "success",
                "data": measurement_campaign([report]),
                "errors": [],
            },
        )
        # Then: The same replay refuses a forged count rather than trusting the new branch.
        require_object(finished["step_counts"], "counts")["starting"] = {"invented": 1}
        (bundle / "state-point-finished.json").write_bytes(canonical_json_bytes(finished))
        with pytest.raises(BenchmarkError, match="initial-state disposition differs"):
            verify_point_record(bundle, raw, profile)


def _stop_point_calibration(raw: JsonObject) -> None:
    """A real derived prefix stopped by evidence never invents a calibrated or frozen N."""
    metadata = require_object(raw["forward_session"], "session")
    observation = require_object(metadata["calibration"], "calibration")
    plan = SessionPlan(
        "calibration",
        TimeBudget.from_parameters(require_object(raw["measurement_parameters"], "parameters")),
    )
    record = derive_session_record(
        plan, [Exchange("ramp", 1, 10)], ("retained_evidence", False, None), (2_147_483_647, 100)
    )
    require_object(observation["sample"], "sample")["session_time_budget"] = record
    metadata.update(
        frozen=None,
        intervals=[],
        scored_set_started=False,
        outcome="unmeasurable_within_plan_limits",
        limit_reason="retained_evidence",
    )


def _assert_session_point_counts(counts: JsonObject, raw: JsonObject, policy: str) -> None:
    metadata = require_object(raw["forward_session"], "session")
    assert counts["starting"] == CALIBRATION_COUNTS
    assert counts["calibrations"] == (
        [] if metadata["calibration"] is None else [CALIBRATION_COUNTS]
    )
    if policy == "scored":
        assert counts["frozen"] == require_object(metadata["frozen"], "frozen")["counts"]
        assert (
            require_object(counts["frozen"], "counts")["measured_work_count"]
            == _PILOT_MEASURED_WORK
        )
    else:
        assert counts["frozen"] is None

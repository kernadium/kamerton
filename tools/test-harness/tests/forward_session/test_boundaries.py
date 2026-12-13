"""Build/untimed and actual retained-budget boundaries, with no native timing evidence."""

import copy
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import healthy_boundary
from benchmark_support import run_git
from kamerton_benchmark.adaptive.adaptive_budget import verify_actual_budget
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session.parameters import (
    session_settings,
)
from kamerton_benchmark.forward_session.time_budget_collection import TimeBudgetCollector
from kamerton_benchmark.forward_session.time_budget_replay import verify_time_budget_metadata
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement import (
    measurement_execution,
    measurement_routes,
)
from kamerton_benchmark.measurement.measurement_execution import (
    CellWork,
    publish_measurement_documents,
)
from kamerton_benchmark.measurement.measurement_parameters import validate_measurement_parameters
from kamerton_benchmark.measurement.measurement_report import measurement_campaign
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan, load_plan
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient

from .session_repo_support import forward_session_repository
from .support import time_budget_parameters
from .test_collection import _context


def test_should_refuse_unknown_forward_basis_when_measurement_parameters_are_validated() -> None:
    # Given: Forward measurement parameters carrying an unknown measurement basis.
    declared = time_budget_parameters()
    declared["measurement_basis"] = "unknown_forward_basis_v0"
    # When: Parameter validation inspects the declaration.
    with pytest.raises(BenchmarkError) as caught:
        validate_measurement_parameters(declared)
    # Then: The unknown measurement basis fails closed.
    assert caught.value.code


def test_should_execute_no_engine_when_admitted_session_plan_is_build_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A real admitted plan over an explicitly synthetic build route, without state retention.
    fake = forward_session_repository(tmp_path)
    document = load_json(fake.plan, "plan")
    document["report_kind"] = "build"
    require_object(document["measurement_parameters"], "parameters").pop("state_retention", None)
    fake.plan.write_bytes(canonical_json_bytes(document))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "-m", "Declare actual synthetic forward build inputs")
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)

    def no_worker(*_args: object, **_options: object) -> NoReturn:
        pytest.fail("build-only must not create an ordinary engine worker")

    monkeypatch.setattr(WorkerClient, "for_route", no_worker)
    # When: The existing production queue/runner publishes and replays that build-only result.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="session-build"
        )
        result = run_queued_job(fake.root, store)
        bundle = store.root / str(require_array(result["result_bundles"], "bundles")[0])
        raw = load_json(bundle / "raw.json", "raw")
        report = load_json(bundle / "report.json", "report")
        # Then: No clock, probe, session metadata, initialization or sample is fabricated.
        assert report["reason"] == "build_only_no_engine_execution"
        assert raw["timing_scope"] == report["timing_scope"] == "not_measured"
        assert not {"forward_session", "resident_forward_sequence"} & raw.keys()
        assert raw["correctness_samples"] == raw["pairs"] == raw["warmup"] == []
        assert not (bundle / "preparation").exists() and not (bundle / "samples").exists()
        assert verify_result_bundle(bundle)["sample_count"] == 0
        validate_public_document(
            Path(__file__).resolve().parents[4],
            "command-envelope.schema.json",
            {
                "schema": COMMAND_SCHEMA,
                "command": "report",
                "status": "success",
                "data": measurement_campaign([report]),
                "errors": [],
            },
        )


@pytest.mark.parametrize("kind", ["build", "correctness"], ids=["build", "correctness"])
@pytest.mark.parametrize(
    "limit",
    ["evidence_file_limit", "evidence_byte_limit"],
    ids=["evidence_file_limit", "evidence_byte_limit"],
)
def test_should_refuse_untimed_publication_without_scored_metadata_when_evidence_exceeds_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    limit: str,
) -> None:
    # Given: Real final-document accounting, with an authored smaller untimed budget.
    declared = time_budget_parameters()
    session_settings(declared)[limit] = 1
    raw: JsonObject = {"report_kind": kind, "measurement_parameters": declared}
    if kind == "correctness":
        raw["forward_session"] = {"outcome": "correctness_only", "work_count": 16}
    original = copy.deepcopy(raw)
    plan = cast(BenchmarkPlan, SimpleNamespace(measurement_parameters=declared))
    cell = cast(BenchmarkCell, None)
    monkeypatch.setattr(
        measurement_execution, "derive_measurement_report", lambda *_args, **_options: {}
    )
    monkeypatch.setattr(measurement_execution, "create_manifest", lambda *_args: {"files": []})
    with closing(FileStore(tmp_path / "state")) as store:
        bundle = store.create_directory(Path("work/untimed"))
        store.create_once_bytes(bundle / "retained-control", b"actual retained bytes")
        # When: The production publisher accounts all final bytes before create-once publication.
        with pytest.raises(BenchmarkError, match="untimed result exceeds") as caught:
            publish_measurement_documents(tmp_path, store, bundle, CellWork(plan, cell), raw)
        # Then: Refusal is explicit; metadata and existing evidence remain, no score is invented.
        assert caught.value.code == "BENCH_ARTIFACT_BUDGET" and raw == original
        assert (bundle / "retained-control").read_bytes() == b"actual retained bytes"
        assert not (bundle / "raw.json").exists() and not (bundle / "report.json").exists()


@pytest.mark.parametrize(
    "limit",
    ["evidence_file_limit", "evidence_byte_limit"],
    ids=["evidence_file_limit", "evidence_byte_limit"],
)
def test_should_reject_scored_replay_but_retain_out_of_plan_when_actual_evidence_exceeds_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
) -> None:
    # Given: Real durable checkpoints and an honest pre-launch capacity refusal.
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store)
        declared = require_object(context.plan.measurement_parameters, "parameters")
        session_settings(declared)[limit] = 1
        monkeypatch.setattr(TimeBudgetCollector, "_room_for_session", lambda *_args: False)

        def no_engine(*_args: object) -> NoReturn:
            pytest.fail("capacity refusal must not execute an engine")

        observations = TimeBudgetCollector(
            context, {}, no_engine, lambda *_args: healthy_boundary()
        ).collect()
        store.create_once_bytes(context.bundle / "retained-control", b"actual retained bytes")
        raw: JsonObject = {
            **observations,
            "report_kind": "benchmark",
            "measurement_parameters": declared,
            "binding": context.binding,
            "requested_execution": context.cell.requested_execution,
            "result_identity": context.expected["result_identity"],
        }
        # When: Replay uses actual retained files, not the declared limits or an earlier estimate.
        verify_time_budget_metadata(context.bundle, raw, context.profile)
        metadata = require_object(raw["forward_session"], "metadata")
        metadata.update(outcome="scored", limit_reason=None, scored_set_started=True)
        with pytest.raises(BenchmarkError) as caught:
            verify_time_budget_metadata(context.bundle, raw, context.profile)
        # Then: Honest out-of-plan custody replays, but a scored label cannot conceal that overage.
        assert caught.value.code == "BENCH_UNMEASURABLE_PLAN_LIMITS"
        verify_actual_budget(context.bundle, time_budget_parameters(), metadata)

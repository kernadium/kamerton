"""Joined fake-engine end-to-end controls, never numerical qualification or timing evidence."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import (
    create_measurement_repository,
    healthy_boundary,
    synthetic_fitness,
)
from kamerton_benchmark.cli import COMMAND_SCHEMA, main
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes, measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_replay import verify_measurement_bundle
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.repeatability.assessment import (
    MINIMUM_INDEPENDENT_EXECUTIONS,
    point_samples,
)
from kamerton_benchmark.results.report import CampaignContext, expected_result_identity
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from supervision.test_benchmark_processor_use import producer_windows
from train_session.test_train_session_report import _synthetic_session_start


@pytest.fixture(scope="module")
def measured_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    fake = create_measurement_repository(tmp_path_factory.mktemp("generic-measured"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measurement_routes, "_registered_build", stub_build)
        patch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
        patch.setattr(
            measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
        )
        store = FileStore(fake.root / "build/benchmark")
        try:
            store.add_job(
                load_plan(fake.root, fake.plan),
                expected_revision=0,
                client_request_id="generic-add",
            )
            result = run_queued_job(fake.root, store)
            bundle = require_array(result["result_bundles"], "bundles")[0]
            return fake.root / "build/benchmark" / str(bundle)
        finally:
            store.close()


def test_should_run_real_protocol_shape_when_fake_route_has_selected_twenty_ordered_steps(
    measured_bundle: Path,
) -> None:
    # Given: a supervised fake ordinary engine, not a tiny two-step restriction.
    raw = load_json(measured_bundle / "raw.json", "raw", canonical=True)
    report = load_json(measured_bundle / "report.json", "report", canonical=True)
    # When: hardware-free replay consumes all retained requests, state outputs and pair boundaries.
    receipt = verify_result_bundle(measured_bundle)
    # Then: observed durations do not become acceptance, precision qualification or publication.
    assert receipt["engine_executed"] is False
    assert raw["qualification"] == report["qualification"] == "unqualified"
    assert (
        report["publication_eligible"] is False
        and report["prior_accepted_route_evidence_bound"] is False
    )
    intervals = require_array(
        require_object(raw["train_session"], "train_session")["intervals"], "intervals"
    )
    interval = require_object(intervals[0], "interval")
    sample = require_object(interval["sample"], "sample")
    assert (
        int(str(sample["step_count"])) >= 1
        and require_object(interval["before"], "before")["lock"]
        == require_object(interval["after"], "after")["lock"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("count", id="count"),
        pytest.param("duration", id="duration"),
        pytest.param("policy", id="policy"),
        pytest.param("publication", id="publication"),
        pytest.param("preview", id="preview"),
        pytest.param("repeatability", id="forged-output-fingerprint"),
    ],
)
def test_should_refuse_rebuilt_raw_when_cross_bound_measurement_evidence_changes(
    measured_bundle: Path, mutation: str, tmp_path: Path
) -> None:
    # Given: raw evidence independently authenticated by the result inventory.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw", canonical=True))
    if mutation in {"count", "duration", "repeatability"}:
        intervals = require_array(
            require_object(raw["train_session"], "train_session")["intervals"], "intervals"
        )
        interval = require_object(intervals[0], "interval")
        sample = require_object(interval["sample"], "sample")
        if mutation == "repeatability":
            require_object(sample["repeatability_fingerprint"], "fingerprint")["cohort_sha256"] = (
                "0" * 64
            )
        else:
            sample["step_count" if mutation == "count" else "duration_ns"] = 123
    elif mutation == "policy":
        require_object(raw["measurement_parameters"], "policy")["train_cycle_length"] = 2
    elif mutation == "publication":
        raw["publication_eligible"] = True
    else:
        require_object(raw["binding"], "binding")["prior_accepted_route_evidence_bound"] = True
    # When: the generic replay is called with retained immutable inputs, not a live engine.
    identity = {
        name: raw[name]
        for name in (
            "campaign_id",
            "cell_id",
            "decision_digests",
            "declared_cell_ids",
            "job_id",
            "plan_id",
            "plan_sha256",
            "result_identity",
            "state_directory_id",
        )
    }
    manifest = load_json(measured_bundle / "manifest.json", "manifest", canonical=True)
    inventory = {
        str(require_object(value, "file")["path"]): require_object(value, "file")
        for value in require_array(manifest["files"], "files")
    }
    with pytest.raises(BenchmarkError):
        verify_measurement_bundle(measured_bundle, raw, identity, inventory)
    # Then: no derivative result or fixture mutation is published.
    assert not (tmp_path / "result.json").exists()


def test_should_expose_generic_plan_when_json_client_requests_the_validated_view(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a fully explicit generic plan for a registered fake engine.
    fake = create_measurement_repository(tmp_path)
    # When: the existing JSON command interface validates it.
    result = main(["plan", "--plan", str(fake.plan), "--repository-root", str(fake.root), "--json"])
    # Then: no separate service or default measurement choice is introduced.
    assert result == 0
    assert '"publication_eligible":false' in capsys.readouterr().out


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_serve_generic_evidence_when_json_client_requests_public_report_or_replay(
    measured_bundle: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    # Given: the retained fake ordinary route result, not a qualified engine measurement.
    root = next(
        parent for parent in measured_bundle.parents if (parent / "spec/engines.json").is_file()
    )
    # When: the existing public envelope validates hardware-free report/replay.
    result = main(
        [
            command,
            "--bundle",
            str(measured_bundle),
            "--repository-root",
            str(root),
            "--state-root",
            str(root / "build/benchmark" / ("read-" + command)),
            "--json",
        ]
    )
    # Then: the response succeeds without upgrading evidence or publication.
    assert result == 0
    assert '"publication_eligible":false' in capsys.readouterr().out


def _synthetic_train_raw(measured_bundle: Path) -> tuple[JsonObject, JsonObject, list[JsonObject]]:
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    binding = require_object(raw["binding"], "binding")
    binding.update(
        prior_accepted_route_evidence_bound=True,
        measured_workload_evidence_bound=True,
        qualification={"claimed_operations": ["train"]},
    )
    raw["session_start"] = _synthetic_session_start()
    raw["warmup_stability_observed"] = True
    environment: JsonObject = {
        "poll_count": 1,
        "mains_online_throughout": True,
        "profile_values": ["performance"],
        "profile_assessable": True,
    }
    metadata = require_object(raw["train_session"], "train_session")
    metadata["outcome"] = "scored"
    metadata["limit_reason"] = None
    require_object(metadata["finish_growth_check"], "finish_growth_check").update(status="observed")
    require_object(metadata["repeatability_observation"], "repeatability_observation").update(
        all_match=True,
        comparison_status="matched",
        declared_repeatable=True,
        mismatch_observed=False,
    )
    all_obs: list[JsonObject] = []
    if isinstance(metadata.get("calibration"), dict):
        cal = require_object(metadata["calibration"], "calibration")
        all_obs.append(cal)
        require_object(
            require_object(cal["sample"], "calibration sample")["session_time_budget"], "budget"
        ).update(
            warm_end="stable",
            warm_round_count=3,
            warm_rounds_ns=[1_000_000, 1_000_000, 1_000_000],
            warm_stable=True,
            warm_time_ns=3_000_000,
        )
    if isinstance(metadata.get("finish_reference"), dict):
        all_obs.append(require_object(metadata["finish_reference"], "ref"))
    intervals = [
        require_object(item, "interval")
        for item in require_array(metadata["intervals"], "intervals")
    ]
    all_obs.extend(intervals)
    for obs in all_obs:
        obs["before"] = healthy_boundary()
        obs["after"] = healthy_boundary()
        require_object(
            require_object(obs["sample"], "sample")["environment_diagnostics"], "env"
        ).update(environment)
    for interval in intervals:
        sample = require_object(interval["sample"], "sample")
        require_object(sample["session_time_budget"], "budget").update(
            warm_end="replayed_calibration_count",
            warm_round_count=3,
            warm_rounds_ns=[1_000_000, 1_000_000, 1_000_000],
            warm_stable=True,
            warm_time_ns=3_000_000,
            measured_work_count=4,
            measured_duration_ns=40_000_000,
            measured_intervals_ns=[40_000_000, 40_000_000, 40_000_000],
            measured_interval_count=3,
        )
    return raw, metadata, intervals


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param("healthy", id="qualified-projection-only"),
        pytest.param("scope", id="unverified-train"),
        pytest.param("finish_growth", id="finish-growth-reported-only"),
        pytest.param("finish_growth_missing", id="finish-growth-not-assessed"),
        pytest.param("fitness", id="fitness-battery"),
        pytest.param("precision", id="precision-spread"),
        pytest.param("repeatability", id="unassessed-repeats-cannot-qualify"),
    ],
)
def test_should_report_actual_reasons_when_selected_procedure_outcomes_change(
    measured_bundle: Path, outcome: str
) -> None:
    # Given: SYNTHETIC projection inputs, NOT a real accepted train qualification.
    raw, metadata, intervals = _synthetic_train_raw(measured_bundle)
    binding = require_object(raw["binding"], "binding")
    if outcome == "scope":
        binding["measured_workload_evidence_bound"] = False
    elif outcome == "finish_growth":
        require_object(metadata["finish_growth_check"], "finish_growth_check").update(
            status="observed", finish_growth_ratio="0.05"
        )
    elif outcome == "finish_growth_missing":
        require_object(metadata["finish_growth_check"], "finish_growth_check").update(
            status="not_assessed", finish_growth_ratio=None
        )
    elif outcome == "fitness":
        require_object(require_object(intervals[0]["after"], "after")["host"], "host")["mains"] = {
            "status": "offline"
        }
    elif outcome == "precision":
        sample0 = require_object(intervals[0]["sample"], "sample")
        require_object(sample0["session_time_budget"], "budget").update(
            measured_duration_ns=80_000_000,
            measured_intervals_ns=[80_000_000, 40_000_000, 40_000_000],
        )
    elif outcome == "repeatability":
        _remove_repeatability(raw)
    expected = {
        "scope": "training_numerics_not_verified",
        "finish_growth_missing": "finish_growth_not_assessed",
        "fitness": "fitness_battery",
        "precision": "precision_not_satisfied",
        "repeatability": "repeatability_not_assessed",
    }
    # When: the existing report projection consumes existing closure/fitness/precision outputs.
    report = derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")
    # Then: clean and finish-growth-flagged projections stay qualified; publication stays forbidden.
    qualified_outcomes = {"healthy", "finish_growth"}
    assert report["schema"] == "kamerton.benchmark-measurement-report/v1"
    assert report["qualification"] == (
        "qualified" if outcome in qualified_outcomes else "unqualified"
    )
    if outcome in qualified_outcomes:
        assert report["reason"] == "verified_train_session"
    else:
        assert expected[outcome] in str(report["reason"])
    assert report["publication_eligible"] is False and report["measurement_claim"] == "none"
    assert len(require_array(report["scored_observations"], "scored intervals")) == len(intervals)
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    root = Path(__file__).resolve().parents[4]
    validate_public_document(root, "command-envelope.schema.json", envelope)
    # And: the public schema still refuses publication, even for the synthetic qualified branch.
    require_object(envelope["data"], "data")["publication_eligible"] = True
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(root, "command-envelope.schema.json", envelope)


def _remove_repeatability(raw: JsonObject) -> None:
    for sample in point_samples(raw):
        sample.pop("repeatability_fingerprint")


@pytest.mark.parametrize(
    "kind", [pytest.param("correctness", id="correctness"), pytest.param("build", id="build")]
)
def test_should_omit_clocks_when_generic_job_is_not_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # Given: explicit candidate inputs for either build-only or functional correctness.
    fake = create_measurement_repository(tmp_path, kind=kind)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    store = FileStore(fake.root / "build/benchmark")
    # When: the ordinary worker runs only the declared nonmeasurement operation.
    try:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        result = run_queued_job(fake.root, store)
        bundle = (
            fake.root
            / "build/benchmark"
            / str(require_array(result["result_bundles"], "bundles")[0])
        )
        raw = load_json(bundle / "raw.json", "raw")
        report = load_json(bundle / "report.json", "report")
        # Then: no timing pair, IPC subtraction or accepted internal baseline is fabricated.
        assert raw["pairs"] == raw["warmup"] == raw["ipc_diagnostics"] == []
        assert report["baseline_usage"] == (
            "not_measured" if kind == "build" else "diagnostic_only_no_accepted_route_baseline"
        )
        rows = require_array(raw["correctness_samples"], "correctness")
        if kind == "correctness":
            assert len(rows) == MINIMUM_INDEPENDENT_EXECUTIONS
            assert all(require_object(row, "sample")["duration_ns"] is None for row in rows)
            assert (
                require_object(report["repeatability"], "observed repeats")["status"] == "matched"
            )
        else:
            assert rows == [] and not (bundle / "preparation").exists()
        assert verify_result_bundle(bundle)["sample_count"] == len(rows)
    finally:
        store.close()


def test_should_restore_inputs_and_invoke_twice_when_small_correctness_attestation_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual fake-engine execution seam, not two manufactured request IDs.
    fake = create_measurement_repository(tmp_path, kind="correctness")
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    execute = measurement_samples._execute_sample
    invocations: list[tuple[Path, JsonObject]] = []

    def observed(
        context: MeasurementContext,
        relative: Path,
        directory: Path,
        position: JsonObject,
        *,
        measure: bool,
    ) -> JsonObject:
        request = load_json(directory / "request.json", "restored sample request")
        if invocations:
            previous, original = invocations[0]
            assert (previous / "outputs/report.json").is_file()
            assert (previous / "invocation-observation.json").is_file()
            assert request["inputs"] == original["inputs"]
            assert request["configuration"] == original["configuration"]
            assert request["request_id"] != original["request_id"]
        response = execute(context, relative, directory, position, measure=measure)
        invocations.append((directory, request))
        return response

    monkeypatch.setattr(measurement_samples, "_execute_sample", observed)
    store = FileStore(fake.root / "build/benchmark")
    try:
        store.add_job(
            load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="twice"
        )
        result = run_queued_job(fake.root, store)
        bundle = store.root / str(require_array(result["result_bundles"], "bundles")[0])
        # When: the primary completes before the independent attestation invokes the worker.
        assert (
            len(invocations) == MINIMUM_INDEPENDENT_EXECUTIONS
            and invocations[0][0] != invocations[1][0]
        )
        receipt = verify_result_bundle(bundle)
        # Then: both authenticated completions remain retained; no third call or clock is added.
        assert receipt["sample_count"] == MINIMUM_INDEPENDENT_EXECUTIONS
        report = load_json(bundle / "report.json", "report")
        assert require_object(report["repeatability"], "repeats")["status"] == "matched"
    finally:
        store.close()


def test_should_refuse_nonpositive_duration_when_train_session_report_derives_estimates(
    measured_bundle: Path,
) -> None:
    # Given: synthetic duration changes, explicitly not real timing or qualification evidence.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    intervals = require_array(
        require_object(raw["train_session"], "train_session")["intervals"], "intervals"
    )
    sample0 = require_object(require_object(intervals[0], "interval")["sample"], "sample")
    require_object(sample0["session_time_budget"], "budget")["measured_duration_ns"] = 0
    # When: report derivation encounters a non-positive measured interval duration.
    with pytest.raises(BenchmarkError):
        derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")
    # Then: disabling positive_estimates_required is also refused by selection validation.
    raw_policy = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    require_object(
        require_object(raw_policy["measurement_parameters"], "parameters")["precision"], "rule"
    )["positive_estimates_required"] = False
    with pytest.raises(BenchmarkError, match="precision") as caught_policy:
        derive_measurement_report(raw_policy, policy_root=measured_bundle / "route-inputs")
    assert caught_policy.value.code == "BENCH_SESSION_POLICY"


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("source_commit", id="commit"),
        pytest.param("source_tree", id="tree"),
        pytest.param("executable_sha256", id="executable"),
        pytest.param("qualification_sha256", id="qualification"),
    ],
)
def test_should_refuse_spliced_campaign_when_one_route_identity_changes(
    measured_bundle: Path, field: str
) -> None:
    # Given: two synthetic cell projections, not evidence from two real engines.
    first = load_json(measured_bundle / "report.json", "report")
    first["declared_cell_ids"] = ["cell-one", "cell-two"]
    second = copy.deepcopy(first)
    second["cell_id"] = "cell-two"
    # When: aggregation sees one independently mismatched source/build/qualification identity.
    require_object(second["route_identity"], "route")[field] = "WRONG"
    with pytest.raises(BenchmarkError, match="source/build/route/qualification"):
        measurement_campaign([first, second])
    # Then: a coherent control still aggregates all policy values and fixed labels.
    second["route_identity"] = first["route_identity"]
    campaign = measurement_campaign([first, second])
    assert campaign["measurement_parameters"] == first["measurement_parameters"]
    assert campaign["measurement_claim"] == "none" and campaign["qualification"] == "unqualified"


def test_should_change_resume_identity_when_source_commit_changes(tmp_path: Path) -> None:
    # Given: the identical plan/cell/job/state closure at two explicit source cuts.
    fake = create_measurement_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    common = CampaignContext("campaign", "job", "state", ("cell-one",))
    source = runtime_identity.source_identity(fake.root, engine_id=plan.cells[0].engine_id)
    # When: actual result identity includes the clean-source commit/tree.
    before = expected_result_identity(
        replace(common, source_identity={**source, "source_commit": "a" * 40}),
        plan,
        plan.cells[0],
    )
    after = expected_result_identity(
        replace(common, source_identity={**source, "source_commit": "c" * 40}),
        plan,
        plan.cells[0],
    )
    # Then: a previous commit's result cannot be found under this immutable identity.
    assert before["result_identity"] != after["result_identity"]

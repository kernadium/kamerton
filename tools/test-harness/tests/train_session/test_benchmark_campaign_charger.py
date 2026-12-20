"""End-to-end checks for default deferred retries and CLI retry/budget flags."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli as benchmark_cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.results.busy_retries import MACHINE_BUSY
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
)
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.route_runner.summary import build_route_entry
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import runner as training_runner
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from publication.test_public_result_bundle_export import ROOT
from results.test_point_retries import _setup_two_point_training_index

_TRIAL_SCORED_BUDGET = 300


def _install_fake_campaign_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[str, str | None]], list[str]]:
    route_calls: list[tuple[str, str | None]] = []

    def fake_run_one(
        target: route_runner._RouteRunTarget,
        plan: route_runner._RoutePlan,
        _options: RouteRunOptions,
    ) -> JsonObject:
        route_calls.append((plan.descriptor.route_id, target.state_name))
        name = target.state_name or plan.descriptor.route_id
        bundle_dir = target.parent_store.root / name / "bundle"
        bundle_dir.mkdir(parents=True)
        rep: JsonObject = (
            {"scaling_check": {"status": "below_band"}}
            if target.state_name is None and len(route_calls) == 1
            else {"precision": {"satisfies_precision_rule": True, "all_estimates_positive": True}}
        )
        (bundle_dir / "report.json").write_bytes(canonical_json_bytes(rep))
        resolved_store = target.parent_store.root.resolve(strict=True)
        return build_route_entry(
            plan,
            status="succeeded",
            state_directory=(resolved_store / name).relative_to(target.root).as_posix(),
            tuning_fill_status="not_applicable",
            details={
                "result_bundle": (resolved_store / name / "bundle")
                .relative_to(target.root)
                .as_posix(),
                "median_ns": "500",
            },
        )

    selected = route_runner.select_routes(
        ROOT, route_selectors=("rust-educational", "dotnet-educational")
    )
    monkeypatch.setattr(route_runner, "_run_one_route", fake_run_one)
    monkeypatch.setattr(route_runner, "select_routes", lambda _root, **_kwargs: selected)

    train_calls: list[str] = []

    def fake_train_exec(
        _root: Path, active_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        _ = retry_when_busy
        train_calls.append(plan_path.name)
        if plan_path.name == "p1.json" and train_calls.count("p1.json") == 1:
            raise BenchmarkError(MACHINE_BUSY, "cpu_busy_exceeded")
        rel = f"results/b-{len(train_calls)}"
        bdir = active_store.root / rel
        bdir.mkdir(parents=True)
        (bdir / "report.json").write_bytes(
            canonical_json_bytes(
                {
                    "train_session": {"outcome": "scored", "limit_reason": None},
                    "precision": {
                        "satisfies_precision_rule": True,
                        "all_estimates_positive": True,
                    },
                }
            )
        )
        return {"result_bundles": [rel]}

    monkeypatch.setattr(training_runner, "execute_plan_in_store", fake_train_exec)
    return route_calls, train_calls


def test_should_enable_deferred_retries_when_forward_and_training_use_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: forward and training runners sharing one state root with default deferred retries.
    campaign_state = tmp_path / "campaign-state"
    empty_sys = tmp_path / "empty-sys"
    empty_sys.mkdir()
    route_calls, train_calls = _install_fake_campaign_runners(monkeypatch)
    # When: running forward and training in the same state root with default options.
    with closing(FileStore(campaign_state)) as shared_store:
        fwd_summary = run_routes(
            tmp_path,
            shared_store,
            RouteRunOptions(
                lock_path=tmp_path / "machine.lock",
                run_reference_check=False,
                sysfs_drm_root=empty_sys / "class/drm",
            ),
        )
        index_path = _setup_two_point_training_index(tmp_path, monkeypatch)
        trn_summary = run_training_plans(
            tmp_path,
            shared_store,
            index_path,
            TrainingRunOptions(
                routes=(),
                retry_when_busy=False,
                dry_run=False,
                output_path=None,
            ),
        )
    # Then: deferred retries run by default and envelopes validate without charger rating fields.
    assert [state for _route, state in route_calls] == [
        None,
        None,
        f"{route_calls[0][0]}-attempt-2",
    ]
    assert train_calls == ["p1.json", "p2.json", "p1.json"]
    fwd_routes = [
        require_object(item, "route") for item in require_array(fwd_summary["routes"], "routes")
    ]
    assert fwd_routes[0]["retry_trigger"] == RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND
    trn_route = require_object(require_array(trn_summary["routes"], "routes")[0], "route")
    trn_pts = [require_object(pt, "pt") for pt in require_array(trn_route["points"], "pts")]
    assert trn_pts[0]["retry_trigger"] == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    for command, payload in (("run-routes", fwd_summary), ("run-training-plans", trn_summary)):
        validate_public_document(
            ROOT,
            "command-envelope.schema.json",
            {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": command,
                "status": "success",
                "errors": [],
                "data": payload,
            },
        )


def test_should_reject_removed_flags_and_accept_scored_budget_when_parsing_cli(
    tmp_path: Path,
) -> None:
    # Given: the real CLI argument parser and forward-session-settings.json.
    parser = benchmark_cli._create_parser()
    settings = load_json(ROOT / "benchmarks/forward-session-settings.json", "forward settings")
    lock_arg = str(tmp_path / "lock")
    charger_arg = str(tmp_path / "charger.json")
    # When: parsing valid public commands and rejected retry/legacy-flag invocations.
    parser.parse_args(["run-routes", "--dry-run"])
    parser.parse_args(["run-training-plans", "--plans", "p.json"])
    prep = parser.parse_args(
        [
            "prepare-training-plans",
            "--output-directory",
            "out",
            "--lock",
            lock_arg,
            "--scored-run-budget-seconds",
            "300",
        ]
    )
    rejected_commands = (
        ["run-routes", "--dry-run", "--no-deferred-retries"],
        ["run-routes", "--dry-run", "--deferred-retries"],
        ["run-routes", "--dry-run", "--charger-watts", "140"],
        ["run-routes", "--dry-run", "--campaign-charger", charger_arg],
        ["run-training-plans", "--plans", "p.json", "--no-deferred-retries"],
        ["run-training-plans", "--plans", "p.json", "--deferred-retries"],
        ["run-training-plans", "--plans", "p.json", "--charger-watts", "140"],
        ["run-training-plans", "--plans", "p.json", "--campaign-charger", charger_arg],
        [
            "prepare-training-plans",
            "--output-directory",
            "out",
            "--lock",
            lock_arg,
            "--wall-time-seconds",
            "300",
        ],
    )
    # Then: public CLIs reject retry opt-outs and --wall-time-seconds; test seams default True.
    for argv in rejected_commands:
        with pytest.raises(BenchmarkError, match="unrecognized arguments") as err:
            parser.parse_args(argv)
        assert err.value.code == "BENCH_ARGUMENTS"
    assert RouteRunOptions().deferred_retries is True
    assert RouteRunOptions(deferred_retries=False).deferred_retries is False
    assert TrainingRunOptions((), False, False, None).deferred_retries is True
    assert (
        TrainingRunOptions((), False, False, None, deferred_retries=False).deferred_retries is False
    )
    assert prep.scored_run_budget_seconds == _TRIAL_SCORED_BUDGET
    desc = str(require_object(settings["change"], "change")["description"])
    assert "eight fresh sessions" not in desc and "three fresh starts" in desc

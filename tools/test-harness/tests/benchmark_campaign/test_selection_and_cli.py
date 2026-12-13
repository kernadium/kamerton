"""Route selection, option validation, CLI help inventory, and command-envelope tests."""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark import cli as bench_cli
from kamerton_benchmark.benchmark_campaign.coordinator import (
    CampaignOptions,
    run_benchmark_campaign,
)
from kamerton_benchmark.benchmark_campaign.selection import (
    ALL_BENCHMARK_ANCHORS,
    select_campaign_routes,
    validate_campaign_options,
)
from kamerton_benchmark.benchmark_campaign.training_stage import TrainingStageHooks
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    make_campaign_hooks,
    make_forward_entry,
    make_training_entry,
)

_EXPECTED_TOTAL_ROUTES = 21
_DIAGNOSTIC_SENTENCE = "Standalone output is diagnostic, not a benchmark result."
_FORBIDDEN_RUN_BENCHMARK_FLAGS = (
    "--fitness-check",
    "--dry-run",
    "--no-reference-check",
    "--tuning-fill",
    "--no-deferred-retries",
    "--scored-run-budget-seconds",
    "--answer-wait-limit-seconds",
)
_STANDALONE_DIAGNOSTIC_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("run",),
    ("run-routes",),
    ("run-training-plans",),
    ("comparison", "run"),
    ("reference-answer",),
    ("report",),
    ("comparison", "report"),
    ("batch-trial",),
    ("training-report",),
    ("preview-page",),
    ("export-public-result",),
    ("export-run-durations",),
    ("verify-report",),
    ("diagnose-forward",),
    ("observe-session-runtime",),
    ("learning", "check"),
    ("learning", "run"),
    ("reference-check",),
    ("probe-gpu-memory",),
    ("wrong-answer-census",),
    ("check-route-attestation",),
)
_UNLABELLED_UTILITY_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("plan",),
    ("prepare-session-plan",),
    ("prepare-training-plans",),
    ("queue", "add"),
    ("queue", "list"),
    ("queue", "remove"),
    ("queue", "pause"),
    ("queue", "resume"),
    ("queue", "cancel"),
    ("watch",),
    ("readiness",),
    ("verify",),
    ("comparison", "judgement"),
    ("learning", "download"),
    ("learning", "prepare"),
)


def _extract_subparser_helps(
    parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()
) -> dict[tuple[str, ...], str]:
    found: dict[tuple[str, ...], str] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            help_by_name = {choice.dest: choice.help or "" for choice in action._choices_actions}
            for name, subparser in action.choices.items():
                path = (*prefix, name)
                found[path] = help_by_name.get(name, "")
                found.update(_extract_subparser_helps(subparser, path))
    return found


def test_should_select_all_routes_and_reject_conflicts_when_filtering_campaign_routes(
    tmp_path: Path,
) -> None:
    # Given: a campaign fixture repository containing all 21 benchmark routes and anchors.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    # When: selecting all routes, device subsets, explicit routes, and conflicting selectors.
    all_routes, all_devices = select_campaign_routes(repo_root)
    all_ids = {route.route_id for route in all_routes}
    # Then: expected routes and anchors return while device or unknown conflicts raise.
    assert len(all_routes) == _EXPECTED_TOTAL_ROUTES
    assert all_devices == frozenset({"cpu", "gpu"})
    for anchor in ALL_BENCHMARK_ANCHORS:
        assert anchor in all_ids

    cpu_routes, cpu_devices = select_campaign_routes(repo_root, device="cpu")
    assert cpu_devices == frozenset({"cpu"})
    assert "pytorch_cpu_bf16" in {route.route_id for route in cpu_routes}
    assert all(route.target == "cpu" for route in cpu_routes)

    gpu_routes, gpu_devices = select_campaign_routes(repo_root, device="gpu")
    assert gpu_devices == frozenset({"gpu"})
    assert "pytorch_rocm_bf16" in {route.route_id for route in gpu_routes}
    assert all(route.target == "gpu" for route in gpu_routes)
    assert len(cpu_routes) + len(gpu_routes) == _EXPECTED_TOTAL_ROUTES

    picked, picked_devices = select_campaign_routes(
        repo_root, routes=("dotnet-optimized", "pytorch_cpu_bf16")
    )
    assert [route.route_id for route in picked] == ["dotnet-optimized", "pytorch_cpu_bf16"]
    assert picked_devices == frozenset({"cpu"})

    with pytest.raises(BenchmarkError):
        select_campaign_routes(repo_root, device="cpu", routes=("cpp-hip",))
    with pytest.raises(BenchmarkError):
        select_campaign_routes(repo_root, routes=("nonexistent-route",))


def test_should_fail_closed_when_campaign_options_are_invalid(tmp_path: Path) -> None:
    # Given: a fixture repository and a valid absolute campaign lock path.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    valid_lock = tmp_path / "common.lock"
    # When: validating valid options and six invalid campaign option combinations.
    validate_campaign_options(repo_root, CampaignOptions(lock_path=valid_lock))

    # Then: valid options pass while every invalid option combination raises BenchmarkError.
    with pytest.raises(BenchmarkError, match="clean absolute path"):
        validate_campaign_options(repo_root, CampaignOptions(lock_path=Path("relative.lock")))
    with pytest.raises(BenchmarkError, match="provided together"):
        validate_campaign_options(
            repo_root, CampaignOptions(lock_path=valid_lock, machine_class="laptop")
        )
    with pytest.raises(BenchmarkError, match="outside the repository checkout"):
        validate_campaign_options(
            repo_root, CampaignOptions(lock_path=valid_lock, output_directory=repo_root / "out")
        )
    with pytest.raises(BenchmarkError, match="requires --known-defects-reviewed"):
        validate_campaign_options(
            repo_root,
            CampaignOptions(lock_path=valid_lock, known_defects=("mojo_cpu_unpacked_8byte_slots",)),
        )
    with pytest.raises(BenchmarkError, match="unknown --known-defect"):
        validate_campaign_options(
            repo_root,
            CampaignOptions(
                lock_path=valid_lock,
                known_defects_reviewed=True,
                known_defects=("made_up_defect",),
            ),
        )
    with pytest.raises(BenchmarkError, match="40-character lowercase hex Git SHA-1"):
        validate_campaign_options(
            repo_root,
            CampaignOptions(lock_path=valid_lock, results_commit="a" * 64),
        )


def test_should_match_diagnostic_help_inventory_when_inspecting_cli_subparsers() -> None:
    # Given: the benchmark CLI argument parser and its registered subparsers.
    parser = bench_cli._create_parser()
    # When: extracting subparser help strings and run-benchmark formatted help text.
    helps = _extract_subparser_helps(parser)
    # Then: run-benchmark omits forbidden flags and only standalone commands carry diagnostic copy.
    assert ("run-benchmark",) in helps
    assert _DIAGNOSTIC_SENTENCE not in helps[("run-benchmark",)]

    run_bench_parser = next(
        action.choices["run-benchmark"]
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    help_text = run_bench_parser.format_help()
    for forbidden in _FORBIDDEN_RUN_BENCHMARK_FLAGS:
        assert forbidden not in help_text

    expected_standalone_count = 21
    assert len(_STANDALONE_DIAGNOSTIC_COMMANDS) == expected_standalone_count
    for cmd_path in _STANDALONE_DIAGNOSTIC_COMMANDS:
        assert cmd_path in helps, f"missing command {cmd_path}"
        assert _DIAGNOSTIC_SENTENCE in helps[cmd_path], (
            f"command {cmd_path} help lacks diagnostic sentence: {helps[cmd_path]!r}"
        )
    ref_help = helps[("reference-answer",)].casefold()
    assert "diagnostic costs" in ref_help and "library reference" in ref_help

    for cmd_path in _UNLABELLED_UTILITY_COMMANDS:
        assert cmd_path in helps, f"missing utility command {cmd_path}"
        assert _DIAGNOSTIC_SENTENCE not in helps[cmd_path], (
            f"utility command {cmd_path} should not carry diagnostic sentence"
        )


def test_should_emit_valid_json_envelopes_when_running_cli_run_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a fixture repository and monkeypatched run_benchmark_campaign CLI hook.
    repo_root, _head, sys_root, blas = create_campaign_fixture_repo(tmp_path)
    state_root = repo_root / "build/benchmark/cli-state"
    lock_path = tmp_path / "common.lock"

    def _patched_run(root: Path, store: FileStore, options: CampaignOptions) -> JsonObject:
        return run_benchmark_campaign(
            root,
            store,
            CampaignOptions(
                lock_path=options.lock_path,
                routes=options.routes,
                device=options.device,
                sys_root=sys_root,
            ),
            hooks=make_campaign_hooks(
                repo_root,
                blas,
                [],
                forward_exec=lambda route, attempt: make_forward_entry(
                    route, store, bundle_rel=f"b/{route.route_id}-{attempt}"
                ),
                training_hooks=TrainingStageHooks(
                    execute_plan=lambda route, _plan, attempt: make_training_entry(
                        route.route_id, store, bundle_rel=f"t/{route.route_id}-{attempt}"
                    )
                ),
            ),
        )

    monkeypatch.setattr(
        "kamerton_benchmark.benchmark_campaign.cli.run_benchmark_campaign",
        _patched_run,
    )
    # When: invoking CLI run-benchmark with valid arguments and an invalid relative lock.
    rc = bench_cli.main(
        [
            "run-benchmark",
            "--lock",
            str(lock_path),
            "--route",
            "dotnet-optimized",
            "--repository-root",
            str(repo_root),
            "--state-root",
            str(state_root),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    # Then: success and error calls emit valid JSON envelopes and persist campaign state.
    assert rc == 0, captured.out + captured.err
    envelope = cast(JsonObject, json.loads(captured.out))
    assert envelope["command"] == "run-benchmark" and envelope["status"] == "success"

    err_rc = bench_cli.main(
        [
            "run-benchmark",
            "--lock",
            "relative.lock",
            "--repository-root",
            str(repo_root),
            "--state-root",
            str(state_root),
            "--json",
        ]
    )
    err_captured = capsys.readouterr()
    assert err_rc != 0
    err_env = cast(JsonObject, json.loads(err_captured.out))
    assert err_env["command"] == "run-benchmark" and err_env["status"] == "error"
    with closing(FileStore(state_root)) as store:
        assert (store.root.resolve(strict=True) / "campaign-state.json").is_file()

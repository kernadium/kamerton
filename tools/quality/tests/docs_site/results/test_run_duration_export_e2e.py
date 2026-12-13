"""End-to-end tests for path-free run-duration export and pinned release discovery."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli as bench_cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.publication.run_duration_export import (
    RUN_DURATIONS_EXPORT_SCHEMA,
    export_run_duration_summaries,
)
from kamerton_benchmark.route_runner.summary import (
    SummaryContext,
    attach_prior_route_attempt,
    build_summary,
)
from kamerton_benchmark.runtime.git_runner import open_git_runner
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import runner as training_runner
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.results import (
    ResultsPin,
    read_preview_results,
    summarize_run_durations_from_summaries,
)
from kamerton_quality.docs_site.results.run_durations import (
    RunDurationDiscovery,
    discover_run_durations,
)

from tools.quality.tests.docs_site.results.test_preview_results import ROOT, _git, _pin, checkout
from tools.quality.tests.docs_site.results_test_support import (
    stage_cli_docs_release_fixture,
    write_probe_evidence,
)

__all__ = ["checkout"]

_NS_PER_SECOND = 1_000_000_000
_FORBIDDEN_PATH_KEYS = frozenset(
    {
        "output_path",
        "summary_path",
        "tuning_store",
        "workload_profile",
        "result_bundle",
        "state_directory",
        "training_plans",
        "summary",
        "error_message",
    }
)


def _walk_keys(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found.update(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_walk_keys(item))
    return found


def _build_real_route_summary_with_paths(
    source_commit: str, executed_routes: list[str], private_root: Path
) -> JsonObject:
    entries: list[JsonObject] = []
    for index, route_id in enumerate(executed_routes):
        entry: JsonObject = {
            "route_id": route_id,
            "status": "succeeded",
            "state_directory": str(private_root / "state" / route_id),
            "result_bundle": f"build/benchmark/results/{route_id}/bundle",
            "wall_duration_ns": 30 * _NS_PER_SECOND,
        }
        if index == 0:
            prior: JsonObject = {
                "status": "failed",
                "state_directory": str(private_root / "state" / f"{route_id}-attempt-1"),
                "result_bundle": None,
                "median_ns": None,
                "error_code": "BENCH_ENGINE_EXIT",
                "error_message": f"crashed at {private_root / 'secret/kernel.cpp'}",
                "wall_duration_ns": 15 * _NS_PER_SECOND,
            }
            entry = attach_prior_route_attempt(entry, prior, trigger="crash")
        entries.append(entry)
    total_seconds = 30 * len(executed_routes) + 15
    ctx = SummaryContext(
        device_filter="all",
        tuning_fill="auto",
        store_path=private_root / "tuning-store",
        workload_profile=Path("benchmarks/profiles/network-2-batch1.json"),
        selected_count=len(executed_routes),
        source_commit=source_commit,
    )
    summary, _ = build_summary(
        ctx,
        entries,
        wall_duration_ns=total_seconds * _NS_PER_SECOND,
        started_at_utc="2026-12-08T10:00:00Z",
        finished_at_utc=f"2026-12-08T10:{total_seconds // 60:02d}:{total_seconds % 60:02d}Z",
    )
    summary["summary_path"] = "build/benchmark/routes-summary.json"
    summary["output_path"] = str(private_root / "routes-summary-copy.json")
    return summary


def _produce_real_training_summary(
    repository: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route_id: str,
    expected_source_commit: str,
) -> Path:
    plans_dir = repository / "build/train-plans"
    plans_dir.mkdir(parents=True)
    (plans_dir / "p1.json").write_text("{}", encoding="utf-8")
    plans_path = plans_dir / "training-plans.json"
    plans_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        training_runner,
        "load_training_plans_index",
        lambda _path: (
            {},
            [{"point_id": "pt1"}],
            {
                route_id: {
                    "points": [
                        {
                            "point_id": "pt1",
                            "status": "admitted",
                            "plan": {"path": "build/train-plans/p1.json"},
                        }
                    ]
                }
            },
        ),
    )
    monkeypatch.setattr(
        training_runner,
        "indexed_plan_hashes",
        lambda _root, _planned: {f"{route_id}-training-pt1": "a" * 64},
    )
    monkeypatch.setattr(training_runner, "ordered_training_profiles", lambda profiles: profiles)

    def _fake_exec(
        _root: Path, active_store: FileStore, _plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        del retry_when_busy
        rel = "results/private-bundle"
        bundle_dir = active_store.root / rel
        bundle_dir.mkdir(parents=True)
        (bundle_dir / "report.json").write_bytes(
            canonical_json_bytes(
                {
                    "train_session": {"outcome": "scored", "limit_reason": None},
                    "precision": {"satisfies_precision_rule": True, "all_estimates_positive": True},
                }
            )
        )
        return {"result_bundles": [rel]}

    monkeypatch.setattr(training_runner, "execute_plan_in_store", _fake_exec)
    out_summary = tmp_path / "raw-training-summary.json"
    with closing(FileStore(tmp_path / "train-store")) as store:
        summary = run_training_plans(
            repository,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(route_id,),
                retry_when_busy=False,
                dry_run=False,
                output_path=out_summary,
                deferred_retries=False,
            ),
        )
    assert summary["source_commit"] == expected_source_commit
    return out_summary


def _assert_path_free_receipts_and_release_mode(
    repository: Path,
    base_pin: ResultsPin,
    executed: list[str],
    expected_count: int,
    private_root: Path,
) -> None:
    checkout = base_pin.checkout
    assert base_pin.public_source_revision is not None
    exported_files = sorted((checkout / "run-durations").glob("*.json"))
    assert len(exported_files) == expected_count
    for receipt in exported_files:
        text = receipt.read_text(encoding="utf-8")
        doc = json.loads(text)
        assert not (_walk_keys(doc) & _FORBIDDEN_PATH_KEYS)
        for leaked in (str(private_root), "build/", "results/", "benchmarks/", "secret", "private"):
            assert leaked not in text

    _git(checkout, "add", "run-durations")
    _git(checkout, "commit", "-m", "Add path-free run durations")
    pinned_rev = _pin(checkout).revision
    assert base_pin.hardware_limits_path is not None
    write_probe_evidence(base_pin.hardware_limits_path, commit=pinned_rev)
    discovered = discover_run_durations(
        repository,
        open_git_runner(checkout),
        RunDurationDiscovery(
            revision=pinned_rev,
            checkout=checkout,
            expected_source_commits=(base_pin.public_source_revision,),
            expected_route_ids=tuple(executed),
            executed_route_ids=tuple(executed),
            require_campaign_binding=True,
        ),
    )
    assert discovered is not None
    assert {entry.route_id for entry in discovered.engine_durations} == set(executed)
    release_pin = ResultsPin(
        checkout,
        pinned_rev,
        base_pin.public_source_revision,
        hardware_limits_path=base_pin.hardware_limits_path,
    )
    released = read_preview_results(repository, release_pin, requirement="release")
    assert released.run_durations is not None
    built = products(repository, release_pin, results_requirement="release")
    assert "Run elapsed times" in built["method.html"].decode("utf-8")


def test_should_export_path_free_summaries_when_reading_pinned_release_commit(
    tmp_path: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a complete release fixture plus real build_summary and real training_run summaries
    # loaded with local/repo paths, plus a duplicate output copy.
    repository, data, source = stage_cli_docs_release_fixture(
        tmp_path, checkout, include_run_durations=False
    )
    assert data.hardware_limits_path is not None
    complete_only = read_preview_results(
        repository,
        ResultsPin(
            checkout, data.revision, source.revision, hardware_limits_path=data.hardware_limits_path
        ),
        requirement="complete",
    )
    executed = sorted(
        {
            row.reproduction.route
            for row in complete_only.rows
            if row.status in {"preview", "ran_unusable"}
        }
    )
    private_root = tmp_path / "private"
    raw_route_summary = _build_real_route_summary_with_paths(
        source.revision, executed, private_root
    )
    raw_route_path = tmp_path / "raw-routes-summary.json"
    raw_route_copy = tmp_path / "raw-routes-summary-copy.json"
    raw_route_path.write_bytes(canonical_json_bytes(raw_route_summary) + b"\n")
    raw_route_copy.write_bytes(
        canonical_json_bytes(
            {**raw_route_summary, "output_path": str(private_root / "other-copy.json")}
        )
        + b"\n"
    )
    raw_train_path = _produce_real_training_summary(
        repository, tmp_path, monkeypatch, executed[0], source.revision
    )

    # When: exporting via the real CLI subcommand into <results>/run-durations/ and committing.
    durations_dir = checkout / "run-durations"
    durations_dir.mkdir()
    exit_code = bench_cli.main(
        [
            "export-run-durations",
            "--repository-root",
            str(repository),
            "--summary",
            str(raw_route_path),
            "--summary",
            str(raw_route_copy),
            "--summary",
            str(raw_train_path),
            "--output-directory",
            str(durations_dir),
            "--json",
        ]
    )
    assert exit_code == 0
    envelope = json.loads(capsys.readouterr().out)
    validate_public_document(ROOT, "command-envelope.schema.json", envelope)
    export_data = require_object(envelope["data"], "export data")
    assert export_data["schema"] == RUN_DURATIONS_EXPORT_SCHEMA
    assert export_data["exported_count"] == len(require_array(export_data["exported"], "exported"))

    # Then: receipts are strictly path-free and satisfy pinned release mode without external flags.
    _assert_path_free_receipts_and_release_mode(
        repository,
        ResultsPin(
            checkout, data.revision, source.revision, hardware_limits_path=data.hardware_limits_path
        ),
        executed,
        expected_count=len({raw_route_path.name, raw_train_path.name}),
        private_root=private_root,
    )
    with pytest.raises(BenchmarkError, match="outside the repository checkout"):
        export_run_duration_summaries(
            repository, [raw_route_path], repository / "build/forbidden-durations"
        )


@pytest.mark.parametrize("source_commit", [None, "f" * 40], ids=["missing-commit", "wrong-commit"])
def test_should_refuse_pinned_git_receipt_when_source_commit_is_missing_or_wrong(
    tmp_path: Path,
    checkout: Path,
    source_commit: str | None,
) -> None:
    # Given: a release fixture whose pinned Git run-durations receipt lacks or mismatches commit.
    repository, data, source = stage_cli_docs_release_fixture(
        tmp_path, checkout, include_run_durations=False
    )
    assert data.hardware_limits_path is not None
    executed = ["python-jax-gpu"]
    raw_summary = _build_real_route_summary_with_paths(
        source_commit or source.revision, executed, tmp_path / "private"
    )
    if source_commit is None:
        raw_summary.pop("source_commit", None)
    raw_path = tmp_path / "pinned-bad-commit.json"
    raw_path.write_bytes(canonical_json_bytes(raw_summary) + b"\n")
    durations_dir = checkout / "run-durations"
    durations_dir.mkdir()
    export_run_duration_summaries(repository, [raw_path], durations_dir)
    _git(checkout, "add", "run-durations")
    _git(checkout, "commit", "-m", "Add unbound run duration receipt")
    pinned_rev = _pin(checkout).revision
    write_probe_evidence(data.hardware_limits_path, commit=pinned_rev)

    # When: discover_run_durations and release read_preview_results inspect the unbound receipt.
    pattern = "lacks a verified source_commit" if source_commit is None else "does not match"
    # Then: both discover_run_durations and release read_preview_results fail closed.
    with pytest.raises(ValueError, match=pattern):
        discover_run_durations(
            repository,
            open_git_runner(checkout),
            RunDurationDiscovery(
                revision=pinned_rev,
                checkout=checkout,
                expected_source_commits=(source.revision,),
                expected_route_ids=tuple(executed),
                executed_route_ids=tuple(executed),
                require_campaign_binding=True,
            ),
        )
    release_pin = ResultsPin(
        checkout, pinned_rev, source.revision, hardware_limits_path=data.hardware_limits_path
    )
    with pytest.raises(ValueError, match=pattern):
        read_preview_results(repository, release_pin, requirement="release")


def _invalid_export_string_cases(
    base_route: JsonObject, base_train: JsonObject
) -> list[tuple[str, JsonObject, bool]]:
    return [
        (
            "planted-route-status",
            {
                **base_route,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "invalid /private/example/log",
                        "wall_duration_ns": 30_000_000_000,
                    }
                ],
            },
            False,
        ),
        (
            "planted-training-status",
            {
                **base_train,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "points": [
                            {
                                "status": "invalid /private/example/log",
                                "wall_duration_ns": 30_000_000_000,
                            }
                        ],
                    }
                ],
            },
            False,
        ),
        (
            "path-bearing-route-id",
            {
                **base_route,
                "routes": [
                    {
                        "route_id": "../private/cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 30_000_000_000,
                    }
                ],
            },
            False,
        ),
        ("path-bearing-run-id", {**base_train, "run_id": "run:/private/log"}, False),
    ]


def _invalid_retry_number_cases(base_route: JsonObject) -> list[tuple[str, JsonObject, bool]]:
    return [
        (
            "missing-current-attempt-number",
            {
                **base_route,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "wall_duration_ns": 20_000_000_000,
                        "prior_attempt": {
                            "attempt_number": 1,
                            "wall_duration_ns": 10_000_000_000,
                        },
                    }
                ],
            },
            True,
        ),
        (
            "missing-prior-attempt-number",
            {
                **base_route,
                "routes": [
                    {
                        "route_id": "cpp-hip",
                        "status": "succeeded",
                        "attempt_number": 2,
                        "wall_duration_ns": 20_000_000_000,
                        "prior_attempt": {"wall_duration_ns": 10_000_000_000},
                    }
                ],
            },
            True,
        ),
    ]


def test_should_refuse_without_writing_receipts_when_strings_or_retry_numbers_invalid(
    tmp_path: Path,
) -> None:
    # Given: a valid summary plus invalid status strings, path-bearing IDs, and missing retries.
    base_route: JsonObject = {
        "schema": "kamerton.route-run-summary/v1",
        "kind": "run_routes",
        "dry_run": False,
        "source_commit": "a" * 40,
        "wall_duration_ns": 40_000_000_000,
        "routes": [
            {"route_id": "cpp-hip", "status": "succeeded", "wall_duration_ns": 30_000_000_000}
        ],
    }
    base_train: JsonObject = {
        "kind": "training_run",
        "dry_run": False,
        "source_commit": "a" * 40,
        "wall_duration_ns": 40_000_000_000,
        "routes": [
            {
                "route_id": "cpp-hip",
                "points": [{"status": "completed", "wall_duration_ns": 30_000_000_000}],
            }
        ],
    }
    valid_path = tmp_path / "valid.json"
    valid_path.write_bytes(canonical_json_bytes(base_route) + b"\n")
    cases = [
        *_invalid_export_string_cases(base_route, base_train),
        *_invalid_retry_number_cases(base_route),
    ]
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    for case_id, bad_doc, check_reader in cases:
        summary_path = tmp_path / f"{case_id}.json"
        summary_path.write_bytes(canonical_json_bytes(bad_doc) + b"\n")
        out_dir = tmp_path / f"out-{case_id}"
        out_dir.mkdir()
        # When: the exporter validates all inputs before writing receipts.
        with pytest.raises(BenchmarkError) as exc_info:
            export_run_duration_summaries(repo_root, [valid_path, summary_path], out_dir)
        # Then: no receipt file is written and invalid retry summaries are refused by the reader.
        assert exc_info.value.code != "BENCH_EXPORT_LOCATION"
        assert list(out_dir.iterdir()) == []
        if check_reader:
            with pytest.raises((ValueError, BenchmarkError)):
                summarize_run_durations_from_summaries(ROOT, [summary_path])

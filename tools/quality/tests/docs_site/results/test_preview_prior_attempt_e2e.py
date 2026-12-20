"""End-to-end export-public-result and docs-site rendering tests for prior-attempt evidence."""

from __future__ import annotations

import json
import shutil
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli as bench_cli
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.measurement.measurement_work import require_successful_completion
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.prior_attempt import (
    PriorAttemptLookup,
    resolve_public_prior_attempt,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.results.point_retries import ExitEvidence, classify_retry_trigger
from kamerton_benchmark.route_runner.summary import (
    SummaryContext,
    attach_prior_route_attempt,
    build_summary,
    write_output_copy,
    write_store_summary,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing.route_stops import (
    ROUTE_RUN_SCHEMA,
    ROUTE_STOP_DIRECTORY,
    route_run_filename,
)

from tools.quality.tests.docs_site.results.test_preview_budget_wording import (
    ROOT,
    _base_row,
    _commit_rows_to_preview,
)
from tools.quality.tests.docs_site.results_test_support import git as _git
from tools.quality.tests.native_toolchains.fixture_host_support import stage_fixture_git


def _write_e2e_forward_retry_summary(tmp_path: Path, fwd_bundle: Path) -> tuple[Path, Path]:
    with pytest.raises(BenchmarkError) as crash_err:
        require_successful_completion({"status": "failed", "exit_code": 139})
    trigger = classify_retry_trigger(
        None,
        error_code=crash_err.value.code,
        error_message=str(crash_err.value),
        exit_evidence=ExitEvidence(
            crash_err.value.exit_status, crash_err.value.has_valid_failed_report
        ),
    )
    assert trigger == "crash"
    failed_fields: JsonObject = {
        "status": "failed",
        "result_bundle": None,
        "median_ns": None,
        "error_code": crash_err.value.code,
        "exit_status": crash_err.value.exit_status,
    }
    private_root = tmp_path / "private"
    first_rust: JsonObject = {
        **failed_fields,
        "route_id": "rust-educational",
        "plan_id": "rust-educational-forward-session",
        "state_directory": str(private_root / "host/attempt-1"),
        "error_message": f"{crash_err.value} at {private_root / 'secret/path'}",
    }
    second_rust: JsonObject = {
        "route_id": "rust-educational",
        "plan_id": "rust-educational-forward-session",
        "status": "succeeded",
        "state_directory": "state/rust-educational-attempt-2",
        "result_bundle": str(fwd_bundle),
        "median_ns": "5000000",
        "error_code": None,
    }
    dotnet_fail: JsonObject = {
        **failed_fields,
        "route_id": "dotnet-educational",
        "plan_id": "dotnet-educational-forward-session",
        "state_directory": None,
        "error_message": str(crash_err.value),
    }
    route_entries = [
        attach_prior_route_attempt(second_rust, first_rust, trigger=trigger),
        attach_prior_route_attempt(dict(dotnet_fail), dotnet_fail, trigger=trigger),
    ]
    ctx = SummaryContext(
        device_filter="cpu",
        tuning_fill="reuse",
        store_path=None,
        workload_profile=Path("benchmarks/profiles/network-2-batch1.json"),
        selected_count=2,
    )
    summary_doc, _failed = build_summary(ctx, route_entries)
    store_dir = tmp_path / "routes-store"
    output_copy = tmp_path / "routes-summary-copy.json"
    with closing(FileStore(store_dir)) as store:
        _rel, payload = write_store_summary(tmp_path, store, summary_doc, output_copy)
        write_output_copy(output_copy, payload)
    fwd_summary = store_dir / "routes-summary.json"
    assert fwd_summary.read_bytes().endswith(b"\n")
    return fwd_summary, output_copy


def _write_e2e_training_retry_summary(tmp_path: Path, trn_store_a: Path) -> Path:
    index_sha = "a" * 64
    run_id = "training-run-a"
    run_dir = trn_store_a / ROUTE_STOP_DIRECTORY / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / route_run_filename("rust-educational")).write_bytes(
        canonical_json_bytes(
            {
                "schema": ROUTE_RUN_SCHEMA,
                "run_id": run_id,
                "route_id": "rust-educational",
                "index_sha256": index_sha,
                "ended_at_second_step_safety_stop": False,
                "point_bundles": {"network_2_batch16384_adamw32": "results/cell"},
                "skipped_point_ids": [],
            }
        )
    )
    trn_summary_copy = tmp_path / "copies/training-run-summary.json"
    trn_summary_copy.parent.mkdir(parents=True, exist_ok=True)
    trn_summary_copy.write_bytes(
        canonical_json_bytes(
            {
                "kind": "training_run",
                "run_id": run_id,
                "training_plans": {"sha256": index_sha},
                "routes": [
                    {
                        "route_id": "rust-educational",
                        "points": [
                            {
                                "point_id": "network_2_batch16384_adamw32",
                                "plan_id": "rust-educational-training-network_2_batch16384_adamw32",
                                "status": "completed",
                                "outcome": "scored",
                                "reason": None,
                                "result_bundle": "results/cell",
                                "error_code": None,
                                "attempt_number": 2,
                                "retry_trigger": "hang_limit",
                                "prior_attempt": {
                                    "attempt_number": 1,
                                    "status": "stopped_at_step_safety_limit",
                                    "outcome": "unmeasurable_within_plan_limits",
                                    "reason": "step_safety_limit",
                                    "result_bundle": "results/bundle-1",
                                    "error_code": None,
                                },
                            }
                        ],
                    }
                ],
            }
        )
    )
    return trn_summary_copy


def _write_e2e_retry_summaries(
    tmp_path: Path, fwd_bundle: Path, trn_store_a: Path
) -> tuple[Path, Path, Path]:
    fwd_summary, output_copy = _write_e2e_forward_retry_summary(tmp_path, fwd_bundle)
    trn_summary_copy = _write_e2e_training_retry_summary(tmp_path, trn_store_a)
    return fwd_summary, output_copy, trn_summary_copy


def _install_e2e_retry_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    export_repo = tmp_path / "export-repo"
    export_repo.mkdir()
    (export_repo / "VERSION").write_text("0.1.0\n", encoding="ascii")
    shutil.copytree(ROOT / "benchmarks", export_repo / "benchmarks")
    shutil.copytree(ROOT / "spec", export_repo / "spec")
    _git(export_repo, "init", "--object-format=sha1", "-q")
    stage_fixture_git(export_repo)
    _git(export_repo, "add", "VERSION")
    _git(export_repo, "commit", "-q", "-m", "init")
    base_fwd = _base_row("diagnostic_network_2_batch1_existing_2a_streams", "forward", 600)
    base_fwd["outcome"] = "preview"
    base_fwd["measurements"] = {
        "median": "5000000",
        "unit": "ns/forward",
        "spread_range_over_median": "0.02",
        "repeat_count": 9,
    }
    base_trn = _base_row(
        "network_2_batch16384_adamw32", "ordinary_train_session_completed_work_v1", 900
    )
    base_trn["outcome"] = "preview"
    base_trn["measurements"] = {
        "median": "8000000",
        "unit": "ns/training-step",
        "spread_range_over_median": "0.03",
        "repeat_count": 9,
    }

    def _fake_fwd(request: ForwardResultRequest) -> JsonObject:
        if request.bundle is None:
            return public_forward_result_row(request)
        extra: JsonObject = (
            {"prior_attempt": request.prior_attempt} if request.prior_attempt is not None else {}
        )
        return {**base_fwd, **extra}

    def _fake_trn(request: object) -> JsonObject:
        prior = getattr(request, "prior_attempt", None)
        return {**base_trn, **({"prior_attempt": prior} if prior is not None else {})}

    monkeypatch.setattr("kamerton_benchmark.publication.cli.public_forward_result_row", _fake_fwd)
    monkeypatch.setattr("kamerton_benchmark.publication.cli.public_training_result_row", _fake_trn)
    monkeypatch.setattr(
        "kamerton_benchmark.cli._resolve_roots",
        lambda args: (export_repo, FileStore(args.state_root or tmp_path / "default-store")),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.publication.cli.write_public_result",
        lambda path, row, **_k: path.write_bytes(canonical_json_bytes(row)),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.publication.cli.load_public_result",
        lambda path, **_k: json.loads(path.read_text(encoding="utf-8")),
    )
    return export_repo


def _export_e2e_retry_rows(
    paths: tuple[Path, Path, Path, Path],
    summaries: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> list[JsonObject]:
    export_repo, out_dir, fwd_bundle, trn_store_a = paths
    fwd_summary, fwd_copy, trn_summary_copy = summaries
    trn_bundle_a = trn_store_a / "results/cell"
    outputs = (out_dir / "fwd.json", out_dir / "trn.json", out_dir / "nobundle.json")
    commands = (
        [
            "--route",
            "rust-educational",
            "--profile",
            "diagnostic_network_2_batch1_existing_2a_streams",
            "--bundle",
            str(fwd_bundle),
            "--run-summary",
            str(fwd_summary),
            "--output-file",
            str(outputs[0]),
        ],
        [
            "--state-root",
            str(trn_store_a),
            "--route",
            "rust-educational",
            "--profile",
            "network_2_batch16384_adamw32",
            "--bundle",
            str(trn_bundle_a),
            "--run-summary",
            str(trn_summary_copy),
            "--output-file",
            str(outputs[1]),
        ],
        [
            "--route",
            "dotnet-educational",
            "--profile",
            "diagnostic_network_2_batch1_existing_2a_streams",
            "--no-bundle-reason",
            "measurement_unavailable",
            "--run-summary",
            str(fwd_copy),
            "--output-file",
            str(outputs[2]),
        ],
    )
    for extra in commands:
        assert (
            bench_cli.main(["export-public-result", "--repository-root", str(export_repo), *extra])
            == 0
        )
        capsys.readouterr()
    return [json.loads(path.read_text(encoding="utf-8")) for path in outputs]


def _assert_retry_summary_binding_refusals(
    tmp_path: Path, fwd_summary: Path, fwd_copy: Path, trn_summary_copy: Path
) -> None:
    # Sibling-run same-suffix bundle, run-A training summary paired with run-B bundle & store,
    # wrong workload_profile on no-bundle crash, and double-LF summary ALL fail closed.
    sibling_bundle = tmp_path / "run-2/results/cell"
    sibling_bundle.mkdir(parents=True)
    trn_store_b = tmp_path / "trn-store-b"
    trn_bundle_b = trn_store_b / "results/cell"
    trn_bundle_b.mkdir(parents=True)
    rust_route = resolve_public_route(ROOT, "rust-educational", accept_route_id=True)
    dotnet_route = resolve_public_route(ROOT, "dotnet-educational", accept_route_id=True)
    with pytest.raises(BenchmarkError, match="differs from exported bundle"):
        resolve_public_prior_attempt(
            fwd_summary,
            ROOT,
            PriorAttemptLookup(
                "forward",
                rust_route,
                "diagnostic_network_2_batch1_existing_2a_streams",
                sibling_bundle,
            ),
        )
    with pytest.raises(BenchmarkError, match="persisted route-run record"):
        resolve_public_prior_attempt(
            trn_summary_copy,
            ROOT,
            PriorAttemptLookup(
                "ordinary_train_session_completed_work_v1",
                rust_route,
                "network_2_batch16384_adamw32",
                trn_bundle_b,
                state_root=trn_store_b,
            ),
        )
    with pytest.raises(BenchmarkError, match="workload_profile differs"):
        resolve_public_prior_attempt(
            fwd_copy,
            ROOT,
            PriorAttemptLookup(
                "forward",
                dotnet_route,
                "diagnostic_network_2_batch16384_existing_2a_streams",
                None,
            ),
        )
    bad_lf = tmp_path / "double-lf-summary.json"
    bad_lf.write_bytes(fwd_summary.read_bytes() + b"\n")
    with pytest.raises(BenchmarkError) as bad_lf_err:
        resolve_public_prior_attempt(
            bad_lf,
            ROOT,
            PriorAttemptLookup(
                "forward",
                dotnet_route,
                "diagnostic_network_2_batch1_existing_2a_streams",
                None,
            ),
        )
    assert bad_lf_err.value.code == "BENCH_JSON_CANONICAL"


def test_should_export_and_render_prior_attempt_when_runner_retries_end_to_end(
    tmp_path: Path,
    v010_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: real runner summaries for forward crash, training hang-limit copy, and no-bundle fail.
    out_dir = tmp_path / "exported"
    out_dir.mkdir()
    fwd_bundle = tmp_path / "run-1/results/cell"
    fwd_bundle.mkdir(parents=True)
    trn_store_a = tmp_path / "trn-store-a"
    (trn_store_a / "results/cell").mkdir(parents=True)
    summaries = _write_e2e_retry_summaries(tmp_path, fwd_bundle, trn_store_a)
    export_repo = _install_e2e_retry_stubs(tmp_path, monkeypatch)
    # When: exporting forward, training (from external output copy + store A), and no-bundle rows.
    exported = _export_e2e_retry_rows(
        (export_repo, out_dir, fwd_bundle, trn_store_a), summaries, capsys
    )
    # Then: privacy-safe causes attach (no raw paths!) and render cleanly on the docs results page.
    assert exported[0]["prior_attempt"] == {
        "retry_trigger": "crash",
        "cause": "stopped by signal 11",
    }
    assert str(tmp_path / "private") not in json.dumps(exported[0])
    assert exported[1]["prior_attempt"] == {
        "retry_trigger": "hang_limit",
        "cause": "stopped at the single-step hang limit",
    }
    assert exported[2]["outcome"] == "did_not_run"
    assert exported[2]["prior_attempt"] == {
        "retry_trigger": "crash",
        "cause": "stopped by signal 11",
    }
    page = _commit_rows_to_preview(tmp_path, "e2e-retry-site", exported, repo_root=v010_root)
    assert "first attempt failed (crash: stopped by signal 11)" in page
    assert "first attempt failed (hang limit: stopped at the single-step hang limit)" in page
    assert (
        "Did not run: no usable measurement; first attempt failed (crash: stopped by signal 11)"
    ) in page
    _assert_retry_summary_binding_refusals(tmp_path, *summaries)

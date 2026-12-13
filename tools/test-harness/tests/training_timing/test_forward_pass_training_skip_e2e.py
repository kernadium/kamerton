"""Staged-plan, copied-summary, and public-export tests for forward-pass training skips."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.public_rows.export import (
    PublicResultValues,
    TrainingResultRequest,
    public_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.prior_attempt import (
    PriorAttemptLookup,
    resolve_public_run_summary_context,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.publication.public_rows.validation import (
    NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity
from kamerton_benchmark.training_timing.forward_skip import (
    FORWARD_SKIP_ROW_TEXT,
    UNAVAILABLE_ANSWER_CHECK,
    UNAVAILABLE_NO_SUMMARY,
    UNAVAILABLE_POINT_MISSING,
    forward_skip_filename,
)
from kamerton_benchmark.training_timing.plan_writer import TrainingPlanOptions
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.test_forward_pass_training_skip import (
    _LIMIT_SECONDS,
    _OVER_LIMIT_NS,
    _SIX_HUNDRED_S_NS,
    _TWO_POINTS,
    _route_entry,
    _write_forward_bundle,
    _write_forward_summary,
)
from training_timing.test_training_runner import (
    ORDERED_FOUR_POINTS,
    ROUTE_A,
    four_point_checkout,
    install_fake_executor,
)
from training_timing.training_plan_support import (
    OUTPUT,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
)


def _write_over_limit_b64_summary(root: Path) -> Path:
    b64_rel = "build/benchmark/fwd-b64/results/bundle-b64"
    _write_forward_bundle(
        root / b64_rel,
        plan_id=f"{ROUTE_A}-forward-session-diagnostic_network_1_batch64_existing_2a_streams",
        median_ns=str(_OVER_LIMIT_NS),
        check_outcome="within_tolerance",
    )
    return _write_forward_summary(
        root,
        root / "build/benchmark/fwd-b64/routes-summary.json",
        workload_profile="benchmarks/profiles/network-1-batch64.json",
        routes=[
            _route_entry(
                ROUTE_A,
                status="succeeded",
                bundle_rel=b64_rel,
                median_ns=str(_OVER_LIMIT_NS),
                check_outcome="within_tolerance",
            )
        ],
    )


def _assert_staged_public_export(root: Path, summary_file: Path) -> None:
    route_desc = resolve_public_route(REPOSITORY_ROOT, ROUTE_A, accept_route_id=True)
    staged_meta = resolve_public_run_summary_context(
        summary_file,
        root,
        PriorAttemptLookup(
            "ordinary_train_session_completed_work_v1",
            route_desc,
            ORDERED_FOUR_POINTS[2],
            None,
            state_root=root / STATE,
        ),
    )
    assert staged_meta.forward_evidence is not None
    assert staged_meta.forward_evidence["forward_pass_median_ns"] == str(_OVER_LIMIT_NS)
    assert "path" not in staged_meta.forward_evidence
    exported_staged = public_training_result_row(
        TrainingResultRequest(
            root=REPOSITORY_ROOT,
            bundle=None,
            route_id=ROUTE_A,
            profile_id="network_2_batch16384_adamw32",
            no_bundle_reason=NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
            forward_evidence={
                **staged_meta.forward_evidence,
                "forward_profile_id": "diagnostic_network_2_batch16384_existing_2a_streams",
            },
        )
    )
    assert exported_staged["outcome"] == "did_not_run"
    assert (
        require_object(exported_staged["measurements"], "m")["reason_code"]
        == NOT_ATTEMPTED_AT_THIS_SIZE_REASON
    )


def test_should_skip_over_limit_points_when_training_plan_uses_forward_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a completed answer-checked > 600 s forward point at batch 64 before training planning.
    root = four_point_checkout(tmp_path, monkeypatch)
    sum_b64 = _write_over_limit_b64_summary(root)
    base_opts = plan_options(root, ROUTE_A)
    staged_opts = TrainingPlanOptions(
        output_directory=base_opts.output_directory,
        binding=base_opts.binding,
        forward_summaries=(sum_b64,),
    )
    # When: preparing the staged training index and executing the resulting training plans.
    index = prepared_index(root, staged_opts)
    pts = {str(pt["point_id"]): pt for pt in route_points(index)[ROUTE_A]}
    assert pts[ORDERED_FOUR_POINTS[2]]["status"] == NOT_ATTEMPTED_AT_THIS_SIZE
    assert pts[ORDERED_FOUR_POINTS[2]]["plan"] is None
    assert pts[ORDERED_FOUR_POINTS[2]]["reason"] == FORWARD_SKIP_ROW_TEXT
    assert pts[ORDERED_FOUR_POINTS[0]]["status"] == "admitted"
    assert (
        require_object(pts[ORDERED_FOUR_POINTS[0]]["forward_comparison"], "comp")["reason_code"]
        == UNAVAILABLE_POINT_MISSING
    )
    launched: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched)
    plans_path = root / OUTPUT / "training-plans.json"
    summary_file = root / "build/benchmark/staged-train-summary.json"
    with closing(FileStore(root / STATE)) as store:
        summary = run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,), retry_when_busy=False, dry_run=False, output_path=summary_file
            ),
        )
        report_doc = training_report(root, store, plans_path)
    # Then: batch 1 runs, batch 64 points stay skipped, and staged public export succeeds.
    assert launched == [
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]),
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]),
    ]
    assert summary["not_attempted_at_this_size_count"] == _TWO_POINTS
    rows_a = {
        str(require_object(row, "row")["point_id"]): require_object(row, "row")
        for row in require_array(report_doc["rows"], "rows")
        if require_object(row, "row")["route_id"] == ROUTE_A
    }
    assert rows_a[ORDERED_FOUR_POINTS[2]]["status"] == NOT_ATTEMPTED_AT_THIS_SIZE
    assert rows_a[ORDERED_FOUR_POINTS[2]]["reason"] == FORWARD_SKIP_ROW_TEXT
    _assert_staged_public_export(root, summary_file)


def _assert_forged_plan_digest_refused(
    root: Path,
    plans_path: Path,
    summary_file: Path,
    lookup: PriorAttemptLookup,
) -> None:
    run_id = str(json.loads(summary_file.read_bytes())["run_id"])
    skip_dir = root / STATE / "training-route-stops" / run_id
    skip_plan = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2])
    orig_skip_file = next(skip_dir.glob(f"forward-skip-{skip_plan}-*.json"))
    orig_skip_bytes = orig_skip_file.read_bytes()
    forged_sha = "e" * 64
    forged_doc = json.loads(orig_skip_bytes)
    forged_doc["plan_sha256"] = forged_sha
    forged_file = skip_dir / forward_skip_filename(skip_plan, forged_sha)
    orig_skip_file.unlink()
    forged_file.write_bytes(canonical_json_bytes(forged_doc))
    with closing(FileStore(root / STATE)) as store, pytest.raises(BenchmarkError):
        training_report(root, store, plans_path)
    with pytest.raises(
        BenchmarkError, match="verified persisted forward-skip record for this plan"
    ):
        resolve_public_run_summary_context(summary_file, root, lookup)
    forged_file.unlink()
    orig_skip_file.write_bytes(orig_skip_bytes)


def _stage_copied_forward_summary_with_skip_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, Path, PriorAttemptLookup, JsonObject, list[str]]:
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_A))
    in_repo_sum = _write_over_limit_b64_summary(root)
    copied_dir = tmp_path / "external-copied-summary"
    copied_dir.mkdir()
    copied_sum = copied_dir / "fwd-b64-output-copy.json"
    copied_sum.write_bytes(in_repo_sum.read_bytes())

    launched_copy: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched_copy)
    plans_path = root / OUTPUT / "training-plans.json"
    copy_summary_file = root / "build/benchmark/copy-train-summary.json"
    with closing(FileStore(root / STATE)) as store:
        run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,),
                retry_when_busy=False,
                dry_run=False,
                output_path=copy_summary_file,
                forward_summaries=(copied_sum,),
            ),
        )
        copy_report = training_report(root, store, plans_path)
    route_desc = resolve_public_route(REPOSITORY_ROOT, ROUTE_A, accept_route_id=True)
    copy_lookup = PriorAttemptLookup(
        "ordinary_train_session_completed_work_v1",
        route_desc,
        ORDERED_FOUR_POINTS[2],
        None,
        state_root=root / STATE,
    )
    return root, plans_path, copy_summary_file, copied_sum, copy_lookup, copy_report, launched_copy


def test_should_verify_copied_summary_and_reject_tampering_when_resolving_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a genuine copied forward summary placed outside the repo root.
    root, plans_path, copy_summary_file, copied_sum, copy_lookup, copy_report, launched_copy = (
        _stage_copied_forward_summary_with_skip_records(tmp_path, monkeypatch)
    )
    assert launched_copy == [
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]),
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]),
    ]
    # When: resolving public summary context from the external copy and tampering with records.
    copy_meta = resolve_public_run_summary_context(copy_summary_file, root, copy_lookup)
    # Then: genuine evidence resolves while forged plan digests and tampered summaries fail closed.
    assert copy_meta.forward_evidence is not None
    assert copy_meta.forward_evidence["forward_pass_median_ns"] == str(_OVER_LIMIT_NS)
    assert any(
        require_object(row, "row")["point_id"] == ORDERED_FOUR_POINTS[2]
        and require_object(row, "row")["status"] == NOT_ATTEMPTED_AT_THIS_SIZE
        for row in require_array(copy_report["rows"], "rows")
    )
    _assert_forged_plan_digest_refused(root, plans_path, copy_summary_file, copy_lookup)
    tampered_doc = json.loads(copied_sum.read_bytes())
    tampered_doc["device_filter"] = "cpu"
    copied_sum.write_bytes(canonical_json_bytes(tampered_doc) + b"\n")
    with pytest.raises(BenchmarkError, match="digest or size differs"):
        resolve_public_run_summary_context(copy_summary_file, root, copy_lookup)


def test_should_record_no_summary_reason_when_no_forward_summary_supplied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a root already holding an in-repo forward summary, external copy, and skip records,
    # executed with NO --forward-summary supplied (must NOT auto-discover any summary).
    root, plans_path, _copy_file, _copied_sum, _lookup, _report, _launched = (
        _stage_copied_forward_summary_with_skip_records(tmp_path, monkeypatch)
    )
    no_sum_state = root / "build/benchmark/no-summary-state"
    no_sum_file = root / "build/benchmark/no-summary-train.json"
    launched_plain: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched_plain)
    # When: running training plans and resolving public export without any forward summary.
    with closing(FileStore(no_sum_state)) as plain_store:
        plain_summary = run_training_plans(
            root,
            plain_store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,),
                retry_when_busy=False,
                dry_run=False,
                output_path=no_sum_file,
                forward_summaries=(),
            ),
        )
        plain_report = training_report(root, plain_store, plans_path)
    # Then: all points run and export UNAVAILABLE_NO_SUMMARY rather than auto-discovering summaries.
    assert len(launched_plain) == len(ORDERED_FOUR_POINTS)
    assert "too slow" not in json.dumps(plain_summary).casefold()
    assert "too slow" not in json.dumps(plain_report).casefold()
    first_pt = require_object(
        require_array(
            require_object(require_array(plain_summary["routes"], "routes")[0], "r")["points"],
            "pts",
        )[0],
        "pt0",
    )
    route_desc = resolve_public_route(REPOSITORY_ROOT, ROUTE_A, accept_route_id=True)
    plain_meta = resolve_public_run_summary_context(
        no_sum_file,
        root,
        PriorAttemptLookup(
            "ordinary_train_session_completed_work_v1",
            route_desc,
            ORDERED_FOUR_POINTS[0],
            no_sum_state / str(first_pt["result_bundle"]),
            state_root=no_sum_state,
        ),
    )
    assert plain_meta.forward_comparison is not None
    assert plain_meta.forward_comparison["status"] == "unavailable"
    assert plain_meta.forward_comparison["reason_code"] == UNAVAILABLE_NO_SUMMARY
    version = (REPOSITORY_ROOT / "VERSION").read_text(encoding="ascii").strip()
    exported_plain = public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id="network_2_batch16384_adamw32",
            route_plan_id=route_desc.plan_id,
            operation="ordinary_train_session_completed_work_v1",
            median="5000000",
            spread_range_over_median="0.02",
            repeat_count=9,
            unit="ns/training-step",
            output_check=training_output_check(),
            forward_comparison=plain_meta.forward_comparison,
        ),
        root=REPOSITORY_ROOT,
    )
    assert (
        require_object(exported_plain["forward_comparison"], "fc")["reason_code"]
        == UNAVAILABLE_NO_SUMMARY
    )


def _assert_invalid_forward_skip_exports(version: str, valid_fwd_ev: JsonObject) -> None:
    with pytest.raises(BenchmarkError, match="training-only"):
        public_result_row(
            PublicResultValues(
                kamerton_version=version,
                profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
                route_plan_id="rust-educational-forward-session",
                operation="forward",
                median=None,
                spread_range_over_median=None,
                repeat_count=0,
                output_check=forward_output_check(
                    outcome="not_checked", reason_code="did_not_run", tolerance_status=None
                ),
                not_run_reason=NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
                forward_evidence=valid_fwd_ev,
            ),
            root=REPOSITORY_ROOT,
        )
    for bad_ev, pattern in (
        (
            {**valid_fwd_ev, "forward_pass_median_ns": str(_SIX_HUNDRED_S_NS)},
            "strictly above limit",
        ),
        (None, None),
    ):
        with pytest.raises(BenchmarkError, match=pattern):
            public_training_result_row(
                TrainingResultRequest(
                    root=REPOSITORY_ROOT,
                    bundle=None,
                    route_id="rust-educational",
                    profile_id="network_2_batch16384_adamw32",
                    no_bundle_reason=NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
                    forward_evidence=bad_ev,
                )
            )


def test_should_export_valid_skip_and_unavailable_rows_when_building_public_rows() -> None:
    # Given: the repository version and valid over-limit forward evidence.
    version = (REPOSITORY_ROOT / "VERSION").read_text(encoding="ascii").strip()
    valid_fwd_ev: JsonObject = {
        "forward_profile_id": "diagnostic_network_2_batch16384_existing_2a_streams",
        "forward_pass_median_ns": str(_OVER_LIMIT_NS),
        "forward_pass_limit_seconds": _LIMIT_SECONDS,
        "forward_report_sha256": "c" * 64,
    }
    # When: exporting skipped, invalid, and unavailable-comparison public rows.
    skipped_row = public_training_result_row(
        TrainingResultRequest(
            root=REPOSITORY_ROOT,
            bundle=None,
            route_id="rust-educational",
            profile_id="network_2_batch16384_adamw32",
            no_bundle_reason=NOT_ATTEMPTED_AT_THIS_SIZE_REASON,
            forward_evidence=valid_fwd_ev,
        )
    )
    # Then: valid skip and unavailable rows pass validation and invalid exports fail closed.
    assert skipped_row["outcome"] == "did_not_run"
    measurements = require_object(skipped_row["measurements"], "m")
    assert measurements["reason_code"] == NOT_ATTEMPTED_AT_THIS_SIZE_REASON
    assert measurements["forward_evidence"] == valid_fwd_ev
    _assert_invalid_forward_skip_exports(version, valid_fwd_ev)
    comp_row = public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id="network_2_batch16384_adamw32",
            route_plan_id="rust-educational-forward-session",
            operation="ordinary_train_session_completed_work_v1",
            median="5000000",
            spread_range_over_median="0.02",
            repeat_count=9,
            unit="ns/training-step",
            output_check=training_output_check(),
            forward_comparison={
                "status": "unavailable",
                "reason_code": UNAVAILABLE_ANSWER_CHECK,
                "forward_profile_id": "diagnostic_network_2_batch16384_existing_2a_streams",
            },
        ),
        root=REPOSITORY_ROOT,
    )
    assert require_object(comp_row["forward_comparison"], "fc")["reason_code"] == (
        UNAVAILABLE_ANSWER_CHECK
    )


def test_should_resolve_store_skip_context_and_cli_flag_when_forward_summary_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a checkout with an over-limit batch 1 forward summary and training plans.
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_A))
    b1_rel = "build/benchmark/fwd-b1/results/bundle-b1"
    _write_forward_bundle(
        root / b1_rel,
        plan_id=f"{ROUTE_A}-forward-session-diagnostic_network_1_batch1_existing_2a_streams",
        median_ns=str(_OVER_LIMIT_NS),
        check_outcome="within_tolerance",
    )
    sum_b1 = _write_forward_summary(
        root,
        root / "build/benchmark/fwd-b1/routes-summary.json",
        workload_profile="benchmarks/profiles/network-1-batch1.json",
        routes=[
            _route_entry(
                ROUTE_A,
                status="succeeded",
                bundle_rel=b1_rel,
                median_ns=str(_OVER_LIMIT_NS),
                check_outcome="within_tolerance",
            )
        ],
    )
    launched: list[str] = []
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    install_fake_executor(monkeypatch, outcomes, launched)
    summary_file = root / "build/benchmark/train-summary.json"
    # When: running training plans, resolving public context, and invoking the CLI dry-run.
    with closing(FileStore(root / STATE)) as store:
        run_training_plans(
            root,
            store,
            root / OUTPUT / "training-plans.json",
            TrainingRunOptions(
                routes=(ROUTE_A,),
                retry_when_busy=False,
                dry_run=False,
                output_path=summary_file,
                forward_summaries=(sum_b1,),
            ),
        )
    route_desc = resolve_public_route(REPOSITORY_ROOT, ROUTE_A, accept_route_id=True)
    meta = resolve_public_run_summary_context(
        summary_file,
        root,
        PriorAttemptLookup(
            "ordinary_train_session_completed_work_v1",
            route_desc,
            ORDERED_FOUR_POINTS[0],
            None,
            state_root=root / STATE,
        ),
    )
    # Then: store-verified forward evidence resolves without host path and CLI dry-run exits 0.
    assert meta.forward_evidence is not None
    assert meta.forward_evidence["forward_pass_median_ns"] == str(_OVER_LIMIT_NS)
    assert "path" not in meta.forward_evidence
    rc = cli.main(
        [
            "run-training-plans",
            "--repository-root",
            str(root),
            "--state-root",
            str(root / STATE),
            "--plans",
            str(root / OUTPUT / "training-plans.json"),
            "--route",
            ROUTE_A,
            "--forward-summary",
            str(sum_b1),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0

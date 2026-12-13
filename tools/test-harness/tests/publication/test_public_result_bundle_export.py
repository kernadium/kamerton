"""Verified bundle projection controls: execution match, assessment gates, source and VERSION."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from benchmark_support import run_git, stage_fixture_git
from kamerton_benchmark.cli import main as benchmark_cli_main
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    read_regular_file,
    require_object,
    sha256_bytes,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA, REPORT_SCHEMA
from kamerton_benchmark.publication.assessment import assess_documents
from kamerton_benchmark.publication.public_rows import export as public_result
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    RunContextInput,
    TrainingResultRequest,
    build_run_context,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.routes import resolve_public_route
from kamerton_benchmark.runtime.git_runner import open_git_runner

ROOT = Path(__file__).resolve().parents[4]
_ROOT_HEAD = open_git_runner(ROOT).execute("rev-parse", "HEAD").decode("ascii").strip()


def _decision_digests(root: Path) -> JsonObject:
    return {
        name: sha256_bytes(read_regular_file(root / "spec/decisions" / f"{name}.json"))
        for name in ("MEAS-001", "SCEN-001")
    }


def _controlled_bundle_documents(
    *,
    root: Path,
    training: bool,
    field: str | None = None,
    substitute: str | None = None,
    commit: str | None = _ROOT_HEAD,
) -> tuple[str, str, JsonObject, JsonObject]:
    plan_id = "cpp-hip-forward-session"
    plan = load_json(root / f"benchmarks/plans/{plan_id}.json", "registered plan")
    execution = {
        **require_object(plan["requested_execution"], "execution"),
        "hostname": "not-exported",
    }
    if field is not None:
        execution[field] = substitute
    profile = (
        "network_1_batch1_adamw32"
        if training
        else "diagnostic_network_1_batch1_existing_2a_streams"
    )
    raw: JsonObject = {
        "schema": RAW_SCHEMA,
        "decision_digests": _decision_digests(root),
        "binding": {"source_commit": commit, "source_tree": "b" * 40},
        "measurement_parameters": {
            "measurement_basis": (
                "ordinary_train_session_completed_work_v1"
                if training
                else "ordinary_forward_session_completed_work_v1"
            ),
            "fitness": {
                "gpu_busy_percent_max": "5",
                "load_average_1m_max": "1.5",
                "competing_accelerator_processes_max": "0",
                "mains_required": True,
                "power_profile": "performance",
            },
        },
        "measurements": [],
    }
    report: JsonObject = {
        "schema": REPORT_SCHEMA,
        "report_kind": "benchmark",
        "qualification": "unqualified",
        "reason": (
            "training_numerics_not_verified" if training else "inference_numerics_not_verified"
        ),
        "plan_id": f"cpp-hip-training-{profile}" if training else f"{plan_id}-{profile}",
        "requested_execution": execution,
        "repeatability": {"status": "not_applicable"},
        "inference_speed": {"status": "observed", "median_ns": "3456"},
        "precision": {"range_over_median": "0.02"},
        "interval_estimates_ns_per_forward": ["3400", "3500"],
    }
    if commit is not None:
        report["source_checkout"] = {"commit": commit, "commit_matches_bound_source": True}
    return plan_id, profile, raw, report


def _install_bundle_fixture(
    monkeypatch: pytest.MonkeyPatch,
    bundle: Path,
    raw: JsonObject,
    report: JsonObject,
) -> None:
    def load_fixture(
        path: Path,
        description: str,
        *,
        canonical: bool = False,
        document_kind: str | None = None,
    ) -> JsonObject:
        if path == bundle / "raw.json":
            return raw
        if path == bundle / "report.json":
            return report
        if document_kind is None:
            return load_json(path, description, canonical=canonical)
        return load_json(path, description, canonical=canonical, document_kind=document_kind)

    monkeypatch.setattr(public_result, "verify_result_bundle", lambda _bundle: {})
    monkeypatch.setattr(public_result, "load_json", load_fixture)
    monkeypatch.setattr(
        public_result,
        "assess_result_bundle",
        lambda _bundle, repo: assess_documents(raw, report, _decision_digests(repo)),
    )
    monkeypatch.setattr(
        public_result,
        "extract_training_step_times",
        lambda _report: {
            "median_step_ns": "3456",
            "spread": {"range_over_median": "0.02"},
            "step_estimates_ns": ["3400", "3500"],
        },
    )


@pytest.mark.parametrize("training", [False, True], ids=["forward", "training"])
@pytest.mark.parametrize(
    ("field", "substitute"),
    [
        pytest.param(None, None, id="matching-execution"),
        pytest.param("configuration_id", "other_config", id="mismatched-configuration"),
        pytest.param("provider_id", "other_provider", id="mismatched-provider"),
        pytest.param("device_id", "cpu", id="mismatched-device"),
        pytest.param("target_id", "cpu", id="mismatched-target"),
        pytest.param("compute_dtype", "fp32", id="mismatched-dtype"),
    ],
)
def test_should_match_registered_execution_when_bundle_is_projected(
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    field: str | None,
    substitute: str | None,
) -> None:
    # Given: a verified report whose requested_execution either matches or substitutes one field.
    bundle = ROOT / "private-controlled-bundle-fixture"
    plan_id, profile, raw, report = _controlled_bundle_documents(
        root=ROOT, training=training, field=field, substitute=substitute
    )
    _install_bundle_fixture(monkeypatch, bundle, raw, report)

    def project() -> JsonObject:
        if training:
            return public_training_result_row(
                TrainingResultRequest(ROOT, bundle, "cpp-hip", profile)
            )
        return public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))

    # When: the bundle is projected into a public row.
    # Then: mismatched execution fields fail closed and matching rows omit private fields.
    if field is not None:
        with pytest.raises(BenchmarkError, match="identity differs") as caught:
            project()
        assert caught.value.code == "BENCH_PUBLIC_RESULT"
        return
    row = project()
    assert row["outcome"] == "preview"
    assert row["measurements"] == {
        "median": "3456",
        "unit": "ns/training-step" if training else "ns/forward",
        "spread_range_over_median": "0.02",
        "repeat_count": 2,
    }
    assert "hostname" not in json.dumps(row)
    assert "training_label" not in row


_REASON_DEFECTS = {
    "fitness-check": "fitness_load_average_exceeded",
    "warmup-stability": "warmup_stability_not_observed",
    "precision": "precision_not_satisfied",
    "adaptive-outcome": "scored_outside_plan_limits",
    "calibration-complaint": "calibration_competing_gpu_process",
}


def _plant_bundle_defect(raw: JsonObject, report: JsonObject, defect: str) -> None:
    if defect in _REASON_DEFECTS:
        report["reason"] = f"{report['reason']}; {_REASON_DEFECTS[defect]}"
    elif defect == "missing-reason":
        report["reason"] = ""
    elif defect == "fitness-override":
        params = require_object(raw["measurement_parameters"], "params")
        require_object(params["fitness"], "fitness")["fitness_overrides"] = {
            "gpu_busy_percent_max": {"default": "5", "value": "99"}
        }
    elif defect == "repeatability-mismatch":
        report["repeatability"] = {"status": "mismatched"}
    elif defect == "decision-drift":
        require_object(raw["decision_digests"], "digests")["MEAS-001"] = "0" * 64
    elif defect == "non-benchmark-report":
        report["report_kind"] = "tuning"


@pytest.mark.parametrize("training", [False, True], ids=["forward", "training"])
@pytest.mark.parametrize(
    ("defect", "expected_pattern"),
    [
        pytest.param(
            "fitness-override", "machine fitness checks were changed", id="relaxed-fitness"
        ),
        pytest.param("fitness-check", "failed machine fitness check", id="machine-fitness-failure"),
        pytest.param(
            "warmup-stability", "warmup_stability_not_observed", id="warmup-stability-failure"
        ),
        pytest.param("precision", "precision_not_satisfied", id="precision-failure"),
        pytest.param("adaptive-outcome", "scored_outside_plan_limits", id="adaptive-failure"),
        pytest.param(
            "calibration-complaint", "calibration_competing_gpu_process", id="calibration-failure"
        ),
        pytest.param("missing-reason", "missing_unqualified_reason", id="missing-reason"),
        pytest.param(
            "repeatability-mismatch",
            "PUB-13:BENCH_REPEATABILITY_MISMATCHED",
            id="repeatability-mismatch",
        ),
        pytest.param("decision-drift", "PUB-01:BENCH_DECISION_DRIFT", id="decision-digest-drift"),
        pytest.param(
            "non-benchmark-report", "PUB-04:BENCH_NOT_MEASUREMENT_REPORT", id="non-benchmark-kind"
        ),
    ],
)
def test_should_refuse_export_when_bundle_assessment_fails_non_preview_criterion(
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    defect: str,
    expected_pattern: str,
) -> None:
    # Given: a forward or training bundle with one non-preview assessment or check defect planted.
    bundle = ROOT / "private-controlled-bundle-fixture"
    plan_id, profile, raw, report = _controlled_bundle_documents(root=ROOT, training=training)
    _plant_bundle_defect(raw, report, defect)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: the defective bundle is projected into a public row without --allow-failed-checks.
    # Then: export refuses with BENCH_PUBLICATION_INELIGIBLE naming the failed criterion or check.
    with pytest.raises(BenchmarkError, match=expected_pattern) as caught:
        if training:
            public_training_result_row(TrainingResultRequest(ROOT, bundle, "cpp-hip", profile))
        else:
            public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    assert caught.value.code == "BENCH_PUBLICATION_INELIGIBLE"


@pytest.mark.parametrize("training", [False, True], ids=["forward", "training"])
@pytest.mark.parametrize(
    ("defect", "expected_reason"),
    [
        pytest.param("warmup-stability", "failed_warmup_stability", id="warmup"),
        pytest.param("precision", "failed_precision", id="precision"),
        pytest.param("adaptive-outcome", "failed_plan_limits", id="adaptive"),
        pytest.param("fitness-check", "failed_machine_fitness", id="fitness-check"),
        pytest.param("calibration-complaint", "failed_checks", id="calibration"),
        pytest.param("repeatability-mismatch", "failed_checks", id="repeatability"),
    ],
)
def test_should_export_number_free_failed_checks_row_when_allow_failed_checks_is_set(
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    defect: str,
    expected_reason: str,
) -> None:
    # Given: a verified bundle carrying an observed median whose checks failed.
    bundle = ROOT / "private-controlled-bundle-fixture"
    plan_id, profile, raw, report = _controlled_bundle_documents(root=ROOT, training=training)
    _plant_bundle_defect(raw, report, defect)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: the bundle is projected with allow_failed_checks enabled.
    row = (
        public_training_result_row(
            TrainingResultRequest(ROOT, bundle, "cpp-hip", profile, allow_failed_checks=True)
        )
        if training
        else public_forward_result_row(
            ForwardResultRequest(ROOT, profile, plan_id, bundle, allow_failed_checks=True)
        )
    )
    # Then: a ran_unusable row is emitted with the closed reason code and zero numeric timings.
    assert row["outcome"] == "ran_unusable"
    assert row["measurements"] == {"reason_code": expected_reason}
    assert "3456" not in json.dumps(row)
    context = require_object(row["run_context"], "run context")
    assert require_object(context["source_revision"], "source revision")["value"] == _ROOT_HEAD
    assert require_object(context["source_tree"], "source tree")["status"] == "recorded"
    for hard_defect in ("decision-drift", "non-benchmark-report", "fitness-override"):
        hard_plan, hard_profile, hard_raw, hard_report = _controlled_bundle_documents(
            root=ROOT, training=training
        )
        _plant_bundle_defect(hard_raw, hard_report, hard_defect)
        _install_bundle_fixture(monkeypatch, bundle, hard_raw, hard_report)
        with pytest.raises(BenchmarkError) as hard_caught:
            if training:
                public_training_result_row(
                    TrainingResultRequest(
                        ROOT, bundle, "cpp-hip", hard_profile, allow_failed_checks=True
                    )
                )
            else:
                public_forward_result_row(
                    ForwardResultRequest(
                        ROOT, hard_profile, hard_plan, bundle, allow_failed_checks=True
                    )
                )
        assert hard_caught.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def _init_minimal_repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(ROOT / "spec", repo / "spec")
    shutil.copy2(ROOT / "VERSION", repo / "VERSION")
    for args in (
        ("init", "--object-format=sha1", "-q"),
        ("add", "."),
        ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "init"),
    ):
        run_git(repo, *args)
    stage_fixture_git(repo)
    runner = open_git_runner(repo)
    head = runner.execute("rev-parse", "HEAD").decode("ascii").strip()
    head_tree = runner.execute("rev-parse", "HEAD^{tree}").decode("ascii").strip()
    return repo, head, head_tree


def test_should_tie_source_revision_and_version_to_verified_bundle_when_projected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a minimal Git repository with committed VERSION and a verified forward bundle.
    repo, head, head_tree = _init_minimal_repo(tmp_path)
    bundle = tmp_path / "bundle"
    plan_id, profile, raw, report = _controlled_bundle_documents(
        root=repo, training=False, commit=head
    )
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    route = resolve_public_route(repo, plan_id)
    # When: exporting with omitted, matching, or wrong revision/tree, dirty checkout, or drift.
    auto = public_forward_result_row(ForwardResultRequest(repo, profile, plan_id, bundle))
    matching_tree_ctx = build_run_context(
        "forward",
        profile,
        route,
        RunContextInput(source_tree=head_tree, command_executed=True),
    )
    matched = public_forward_result_row(
        ForwardResultRequest(repo, profile, plan_id, bundle, run_context=matching_tree_ctx)
    )
    wrong_ctx = build_run_context(
        "forward",
        profile,
        route,
        RunContextInput(source_revision="f" * 40, command_executed=True),
    )
    wrong_tree_ctx = build_run_context(
        "forward",
        profile,
        route,
        RunContextInput(source_tree="e" * 40, command_executed=True),
    )
    # Then: omitted revision/tree take bundle commit and root tree; mismatches and drift fail.
    auto_context = require_object(auto["run_context"], "run context")
    assert auto_context["source_revision"] == {"status": "recorded", "value": head}
    assert auto_context["source_tree"] == {"status": "recorded", "value": head_tree}
    assert require_object(matched["run_context"], "run context")["source_tree"] == {
        "status": "recorded",
        "value": head_tree,
    }
    with pytest.raises(BenchmarkError, match="differs from verified bundle source commit"):
        public_forward_result_row(
            ForwardResultRequest(repo, profile, plan_id, bundle, run_context=wrong_ctx)
        )
    with pytest.raises(BenchmarkError, match="differs from verified bundle source tree"):
        public_forward_result_row(
            ForwardResultRequest(repo, profile, plan_id, bundle, run_context=wrong_tree_ctx)
        )
    report["source_checkout"] = {"commit": head, "commit_matches_bound_source": False}
    with pytest.raises(BenchmarkError, match="differs from its recorded checkout commit"):
        public_forward_result_row(ForwardResultRequest(repo, profile, plan_id, bundle))
    report["source_checkout"] = {"commit": head, "commit_matches_bound_source": True}
    (repo / "VERSION").write_text("9.9.9\n", encoding="ascii")
    with pytest.raises(BenchmarkError, match="VERSION differs from bundle source commit VERSION"):
        public_forward_result_row(ForwardResultRequest(repo, profile, plan_id, bundle))


def test_should_refuse_unrecorded_or_non_commit_source_tree_when_bundle_is_projected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a Git repo and verified forward bundles with no commit or a tree OID as commit.
    repo, _head, head_tree = _init_minimal_repo(tmp_path)
    bundle = tmp_path / "bundle"
    plan_id, profile, raw, report = _controlled_bundle_documents(
        root=repo, training=False, commit=None
    )
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting a bundle with no recorded commit or with a Git tree OID as commit.
    # Then: absent commit refuses instead of falling back to checkout VERSION, and non-commit fails.
    with pytest.raises(
        BenchmarkError, match="verified bundle does not record a source commit to verify VERSION"
    ) as no_commit_err:
        public_forward_result_row(ForwardResultRequest(repo, profile, plan_id, bundle))
    assert no_commit_err.value.code == "BENCH_PUBLIC_RESULT_VERSION"
    require_object(raw["binding"], "binding")["source_commit"] = head_tree
    with pytest.raises(BenchmarkError, match="source commit or its VERSION file is unavailable"):
        public_forward_result_row(ForwardResultRequest(repo, profile, plan_id, bundle))


def test_should_gate_failed_checks_bundle_behind_cli_flag_when_export_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a verified forward bundle whose precision check failed despite an observed median.
    repo, head, _head_tree = _init_minimal_repo(tmp_path)
    bundle = tmp_path / "failed-bundle"
    bundle.mkdir()
    plan_id, profile, raw, report = _controlled_bundle_documents(
        root=repo, training=False, commit=head
    )
    _plant_bundle_defect(raw, report, "precision")
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    refused_out = out_dir / "refused.json"
    allowed_out = out_dir / "failed-checks.json"
    base_args = [
        "export-public-result",
        "--repository-root",
        str(repo),
        "--route",
        plan_id,
        "--profile",
        profile,
        "--bundle",
        str(bundle),
        "--json",
    ]
    # When: export-public-result runs without and then with --allow-failed-checks.
    refused_code = benchmark_cli_main([*base_args, "--output-file", str(refused_out)])
    refused_env = json.loads(capsys.readouterr().out)
    allowed_code = benchmark_cli_main(
        [*base_args, "--output-file", str(allowed_out), "--allow-failed-checks"]
    )
    allowed_env = json.loads(capsys.readouterr().out)
    # Then: default refuses without writing; --allow-failed-checks writes a number-free row.
    assert refused_code == 1
    assert refused_env["errors"][0]["code"] == "BENCH_PUBLICATION_INELIGIBLE"
    assert not refused_out.exists()
    assert allowed_code == 0 and allowed_env["data"]["outcome"] == "ran_unusable"
    validate_public_document(repo, "command-envelope.schema.json", allowed_env)
    exported = load_json(allowed_out, "exported failed-checks row", canonical=True)
    assert exported["outcome"] == "ran_unusable"
    assert exported["measurements"] == {"reason_code": "failed_precision"}
    assert "3456" not in allowed_out.read_text(encoding="utf-8")

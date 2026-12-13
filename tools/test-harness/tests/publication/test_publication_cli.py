"""Closed command envelopes, create-once local sidecars, and public result export CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import measurement.test_benchmark_measurement_execution as measurement_fixtures
import pytest
from benchmark_support import run_git, stage_fixture_git
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.publication.assessment import assess_result_bundle
from kamerton_benchmark.publication.cli import create_file_once
from kamerton_benchmark.publication.public_rows.export import load_public_result
from kamerton_benchmark.runtime.git_runner import open_git_runner

from publication.publication_cli_support import build_real_bundle_with_planted_secrets

_ROOT = Path(__file__).resolve().parents[4]
measured_bundle = measurement_fixtures.measured_bundle


@pytest.mark.parametrize(
    "command",
    [
        pytest.param("verify-report", id="verify-report"),
        pytest.param("wrong-answer-census", id="wrong-answer-census"),
        pytest.param("check-route-attestation", id="check-route-attestation"),
        pytest.param("export-public-result", id="export-public-result"),
        pytest.param("learning.download", id="learning.download"),
        pytest.param("learning.check", id="learning.check"),
    ],
)
def test_should_admit_closed_error_envelope_when_a_new_explicit_command_refuses(
    command: str,
) -> None:
    # Given: a normal refusal from a registered explicit command.
    envelope: JsonObject = {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": command,
        "status": "error",
        "data": None,
        "errors": [{"code": "BENCH_ARGUMENTS", "message": "required input unavailable"}],
    }
    # When: the actual public command schema checks the refusal.
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    # Then: the schema recognizes the command without relaxing any other command's data contract.
    assert envelope["data"] is None


def test_should_preserve_existing_sidecar_when_create_once_is_repeated(tmp_path: Path) -> None:
    # Given: one explicitly requested local sidecar.
    path = tmp_path / "assessment.json"
    create_file_once(path, canonical_json_bytes({"test_only": "original"}))
    # When: a later invocation attempts to replace it.
    with pytest.raises(BenchmarkError, match="cannot create"):
        create_file_once(path, canonical_json_bytes({"test_only": "replacement"}))
    # Then: the original bytes remain intact.
    assert load_json(path, "sidecar") == {"test_only": "original"}


def test_should_refuse_symlink_parent_when_an_assessment_destination_escapes(
    tmp_path: Path,
) -> None:
    # Given: a redirecting parent and an otherwise writable target directory.
    target = tmp_path / "target"
    target.mkdir()
    redirect = tmp_path / "redirect"
    redirect.symlink_to(target, target_is_directory=True)
    # When: the nofollow writer opens the supplied destination.
    with pytest.raises((BenchmarkError, OSError)):
        create_file_once(
            redirect / "assessment.json", canonical_json_bytes({"test_only": "not_written"})
        )
    # Then: nothing is written through the redirect.
    assert not (target / "assessment.json").exists()


def test_should_replay_without_mutation_when_an_immutable_result_is_assessed_for_publication(
    measured_bundle: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a complete retained fake-engine bundle, not numerical or hardware evidence.
    raw_before = (measured_bundle / "raw.json").read_bytes()
    report_before = (measured_bundle / "report.json").read_bytes()
    # When: ordinary strict replay precedes the twenty publication checks.
    assessment = assess_result_bundle(measured_bundle, measured_bundle.parents[5])
    by_id = {
        require_object(row, "criterion")["id"]: require_object(row, "criterion")
        for row in require_array(assessment["criteria"], "criteria")
    }
    # Then: the bundle remains identical, its replay passes, and missing qualification is retained.
    assert (measured_bundle / "raw.json").read_bytes() == raw_before
    assert (measured_bundle / "report.json").read_bytes() == report_before
    assert by_id["PUB-03"]["status"] == "passed"
    assert by_id["PUB-06"]["status"] == "failed"
    assert assessment["publishable"] is False
    costs = require_object(
        require_object(assessment["disclosures"], "disclosures")["wall_time_breakdown"], "costs"
    )
    assert costs["status"] == "not_applicable"
    assert costs["measurement_basis"] == "ordinary_train_session_completed_work_v1"
    assert (
        main(
            [
                "verify-report",
                "--repository-root",
                str(measured_bundle.parents[5]),
                "--bundle",
                str(measured_bundle),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["data"]["publishable"] is False
    sidecar = tmp_path / "assessment.json"
    exit_code = main(
        [
            "verify-report",
            "--repository-root",
            str(measured_bundle.parents[5]),
            "--bundle",
            str(measured_bundle),
            "--assessment",
            str(sidecar),
            "--require-publishable",
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert envelope["errors"][0]["code"] == "BENCH_PUBLICATION_INELIGIBLE"
    assert load_json(sidecar, "assessment")["publishable"] is False


def test_should_export_privacy_safe_row_when_real_bundle_has_planted_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a real verified harness result bundle carrying planted host, user, serial, and path.
    repo_root, bundle, secrets, expected_commit, expected_tree = (
        build_real_bundle_with_planted_secrets(tmp_path, monkeypatch)
    )
    raw_doc = load_json(bundle / "raw.json", "raw", canonical=True)
    raw_text = (bundle / "raw.json").read_text(encoding="utf-8")
    assert all(secret in raw_text for secret in secrets)
    assert require_object(raw_doc["binding"], "binding")["source_tree"] != expected_tree
    out_dir = tmp_path / "exported"
    out_dir.mkdir()
    # When: export-public-result projects the verified bundle without --source-revision/tree.
    exit_code = main(
        [
            "export-public-result",
            "--repository-root",
            str(repo_root),
            "--route",
            "dotnet-educational",
            "--profile",
            "network_2_batch16384_adamw32",
            "--bundle",
            str(bundle),
            "--output-directory",
            str(out_dir),
            "--machine-class",
            "workstation",
            "--power-mode",
            "balanced",
            "--runtime-not-applicable",
            "--known-defects-reviewed",
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: envelope validates, commit and root tree come from the bundle, and no secrets leak.
    assert exit_code == 0, envelope
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    data = require_object(envelope["data"], "export data")
    assert data["output_check_outcome"] == "not_checked"
    assert str(data["output_check_display"]).startswith(
        "Training output was not compared with a numerical reference."
    )
    written = Path(str(data["output_path"]))
    assert written.parent == out_dir
    exported_bytes = written.read_bytes()
    assert hashlib.sha256(exported_bytes).hexdigest() == data["sha256"]
    assert written.name == f"{data['sha256']}.json"
    exported_text = exported_bytes.decode("utf-8")
    for secret in (*secrets, str(tmp_path)):
        assert secret not in exported_text
    row = load_public_result(written, root=repo_root)
    assert row["outcome"] == "preview"
    assert require_object(row["measurements"], "measurements")["unit"] == "ns/training-step"
    run_context = require_object(row["run_context"], "run context")
    assert require_object(run_context["source_revision"], "source revision") == {
        "status": "recorded",
        "value": expected_commit,
    }
    assert require_object(run_context["source_tree"], "source tree") == {
        "status": "recorded",
        "value": expected_tree,
    }
    assert require_object(run_context["machine"], "machine") == {
        "status": "recorded",
        "class": "workstation",
        "power_mode": "balanced",
    }
    assert require_object(run_context["command"], "command") == {
        "status": "recorded",
        "template_id": "preview_training_network2_batch16384_adamw32_v1",
    }
    assert require_object(run_context["runtime"], "runtime")["status"] == "not_applicable"
    assert "training_label" not in row


def _run_export_cli(
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
    *extra_args: str,
) -> tuple[int, JsonObject]:
    exit_code = main(
        [
            "export-public-result",
            "--repository-root",
            str(repo_root),
            "--route",
            "dotnet-educational",
            "--profile",
            "network_2_batch16384_adamw32",
            *extra_args,
            "--json",
        ]
    )
    return exit_code, require_object(json.loads(capsys.readouterr().out), "export envelope")


def test_should_refuse_unsafe_locations_and_drift_when_exporting_real_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a real verified bundle inside the repo checkout and an identical copy outside it.
    repo_root, bundle, _secrets, _commit, _tree = build_real_bundle_with_planted_secrets(
        tmp_path, monkeypatch
    )
    external_bundle = tmp_path / "external" / bundle.name
    shutil.copytree(bundle, external_bundle)
    # When: export targets the checkout or bundle, or mismatches revision, tree, or decisions.
    cases = (
        (
            repo_root,
            ("--bundle", str(bundle), "--output-file", str(repo_root / "results" / "leaked.json")),
            "BENCH_EXPORT_LOCATION",
            repo_root / "results" / "leaked.json",
        ),
        (
            repo_root,
            (
                "--bundle",
                str(external_bundle),
                "--output-file",
                str(external_bundle / "leaked.json"),
            ),
            "BENCH_ASSESSMENT_LOCATION",
            external_bundle / "leaked.json",
        ),
        (
            repo_root,
            (
                "--bundle",
                str(bundle),
                "--output-file",
                str(tmp_path / "wrong-rev.json"),
                "--source-revision",
                "b" * 40,
            ),
            "BENCH_PUBLIC_RESULT",
            tmp_path / "wrong-rev.json",
        ),
        (
            repo_root,
            (
                "--bundle",
                str(bundle),
                "--output-file",
                str(tmp_path / "wrong-tree.json"),
                "--source-tree",
                "c" * 40,
            ),
            "BENCH_PUBLIC_RESULT",
            tmp_path / "wrong-tree.json",
        ),
        (
            _ROOT,
            ("--bundle", str(bundle), "--output-file", str(tmp_path / "drift.json")),
            "BENCH_PUBLICATION_INELIGIBLE",
            tmp_path / "drift.json",
        ),
    )
    # Then: every unsafe export fails closed with its exact error code and creates no file.
    for root_arg, args, expected_code, output_path in cases:
        exit_code, envelope = _run_export_cli(capsys, root_arg, *args)
        errors = require_array(envelope["errors"], "errors")
        assert exit_code == 1 and require_object(errors[0], "error")["code"] == expected_code
        assert not output_path.exists()


def _stage_git_repo(repo: Path) -> None:
    shutil.copytree(_ROOT / "benchmarks", repo / "benchmarks")
    shutil.copytree(_ROOT / "spec", repo / "spec")
    shutil.copy2(_ROOT / "VERSION", repo / "VERSION")
    for args in (
        ("init", "--object-format=sha1", "-q"),
        ("add", "."),
        ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "init"),
    ):
        run_git(repo, *args)
    stage_fixture_git(repo)


def test_should_leave_command_unrecorded_and_refuse_local_version_when_exporting_no_bundle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: a sibling checkout with committed HEAD plus valid, mismatched, and invalid calls.
    repo = tmp_path / "repo"
    _stage_git_repo(repo)
    runner = open_git_runner(repo)
    head_commit = runner.execute("rev-parse", "HEAD").decode("ascii").strip()
    head_tree = runner.execute("rev-parse", "HEAD^{tree}").decode("ascii").strip()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    valid_out, matched_out = out_dir / "did-not-run.json", out_dir / "matched-head.json"
    # When: export-public-result runs with --no-bundle-reason, verified HEAD, and rejected flags.
    ok_exit, ok_envelope = _run_export_cli(
        capsys, repo, "--no-bundle-reason", "unsupported", "--output-file", str(valid_out)
    )
    matched_exit, matched_envelope = _run_export_cli(
        capsys,
        repo,
        "--no-bundle-reason",
        "unsupported",
        "--output-file",
        str(matched_out),
        "--source-revision",
        head_commit,
        "--source-tree",
        head_tree,
    )
    # Then: auto/matching HEAD succeeds with command not_recorded; arbitrary hex/flags fail closed.
    assert ok_exit == 0 and ok_envelope["status"] == "success"
    assert matched_exit == 0 and matched_envelope["status"] == "success"
    for path in (valid_out, matched_out):
        ctx = require_object(load_public_result(path, root=repo)["run_context"], "run context")
        assert ctx["command"] == {"status": "not_recorded", "template_id": None}
        assert ctx["source_revision"] == {"status": "recorded", "value": head_commit}
        assert ctx["source_tree"] == {"status": "recorded", "value": head_tree}
    bad_cases = (
        ("bad-rev.json", ("--source-revision", "a" * 40), "BENCH_PUBLIC_RESULT"),
        ("bad-tree.json", ("--source-tree", "a" * 40), "BENCH_PUBLIC_RESULT"),
        (
            "bad-ver.json",
            ("--runtime-version", "2.9.0+local", "--runtime-mode", "native"),
            "BENCH_PUBLIC_RESULT",
        ),
        ("bad-flag.json", ("--allow-failed-checks",), "BENCH_ARGUMENTS"),
    )
    for filename, extra_flags, expected_code in bad_cases:
        out = out_dir / filename
        code, env = _run_export_cli(
            capsys,
            repo,
            "--no-bundle-reason",
            "unsupported",
            "--output-file",
            str(out),
            *extra_flags,
        )
        errors = require_array(env["errors"], "errors")
        assert code == 1 and require_object(errors[0], "error")["code"] == expected_code
        assert not out.exists()


def _export_mode_case(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    route: str,
    runtime: tuple[str, str],
    out: Path,
) -> tuple[int, JsonObject]:
    version, mode = runtime
    code = main(
        [
            "export-public-result",
            "--repository-root",
            str(repo),
            "--route",
            route,
            "--profile",
            "diagnostic_network_2_batch1_existing_2a_streams",
            "--no-bundle-reason",
            "no_run",
            "--runtime-version",
            version,
            "--runtime-mode",
            mode,
            "--output-file",
            str(out),
            "--json",
        ]
    )
    return code, require_object(json.loads(capsys.readouterr().out), "mode envelope")


def test_should_export_marked_ranked_route_when_runtime_mode_matches_or_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a sibling checkout exporting marked ranked routes (compiled JAX, eager Burn CPU).
    repo = tmp_path / "repo-modes"
    _stage_git_repo(repo)
    out_dir = tmp_path / "out-modes"
    out_dir.mkdir()
    compiled_out = out_dir / "jax-compiled.json"
    eager_out = out_dir / "burn-eager.json"
    mismatch_out = out_dir / "jax-mismatch.json"
    # When: exporting with matching canonical runtime modes ("compiled", "eager") and a mismatch.
    ok_compiled, compiled_env = _export_mode_case(
        repo, capsys, "python-jax-cpu", ("0.4.35", "compiled"), compiled_out
    )
    ok_eager, eager_env = _export_mode_case(
        repo, capsys, "rust-burn-cpu", ("0.16.0", "eager"), eager_out
    )
    bad_mismatch, mismatch_env = _export_mode_case(
        repo, capsys, "python-jax-cpu", ("0.4.35", "eager"), mismatch_out
    )
    # Then: matching modes export with output-check summary; mismatched mode fails closed.
    assert ok_compiled == 0 and compiled_env["status"] == "success"
    assert ok_eager == 0 and eager_env["status"] == "success"
    validate_public_document(_ROOT, "command-envelope.schema.json", compiled_env)
    compiled_data = require_object(compiled_env["data"], "compiled data")
    assert compiled_data["output_check_outcome"] == "not_checked"
    assert compiled_data["output_check_display"] == "Output not checked: did not run."
    compiled_row = load_public_result(compiled_out, root=repo)
    assert (
        require_object(require_object(compiled_row["run_context"], "ctx")["runtime"], "rt")["mode"]
        == "compiled"
    )
    eager_row = load_public_result(eager_out, root=repo)
    assert (
        require_object(require_object(eager_row["run_context"], "ctx")["runtime"], "rt")["mode"]
        == "eager"
    )
    assert bad_mismatch == 1 and mismatch_env["status"] == "error"
    assert not mismatch_out.exists()

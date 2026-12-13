"""Batch-1 run-plan coverage, prepared-plan refusal, missing-folder, and symlink checks."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference import plan_coverage
from kamerton_benchmark.forward_session.reference.committed_answers import (
    audit_committed_reference_answers,
)
from kamerton_benchmark.forward_session.reference.plan_coverage import (
    RULE_DIRECTORY,
    RULE_IDENTITY,
    RULE_MISSING,
    RULE_PLAN_INVALID,
)
from kamerton_benchmark.forward_session.reference.source import reference_source_at
from kamerton_benchmark.forward_session.reference_answer import (
    COMMITTED_ANSWER_DIRECTORY,
)
from kamerton_benchmark.forward_session.workload_profile import (
    WorkloadProfile,
    load_workload_profile,
)
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, load_json, require_object
from kamerton_benchmark.models import PLAN_SCHEMA
from kamerton_benchmark.preview.preview_routes import PLANS_DIRECTORY
from kamerton_benchmark.training_timing.training_profiles import PROFILE_DIRECTORY
from kamerton_quality import gate_registry
from kamerton_quality.checker_controls.reference_answer_mutations import (
    AnswerFixtureOptions,
    stage_clean_fixture,
    write_committed_answer_fixture,
)
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
)
from kamerton_quality.manual_core.manual_core import ManualCoreResult

from .test_committed_reference_answers_check import (
    NETWORK_1_PROFILE,
    NETWORK_2_PROFILE,
    NETWORK_2_SHA,
    NETWORK_PROFILES,
    PLAN_PATH,
    SOURCE_ROOT,
    build_clean_repository,
)


def test_should_fail_when_batch1_settings_plan_targets_network_without_stored_answer(
    tmp_path: Path,
) -> None:
    # Given: a repository where Network 2 has a live answer and Network 1 has none.
    root = tmp_path / "repo"
    folders = stage_clean_fixture(SOURCE_ROOT, root, (PLAN_PATH, NETWORK_PROFILES))
    shutil.rmtree(folders[0])
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_MISSING refuses Network 1 naming both the profile and settings plan.
    missing = [item for item in findings if item.rule_id == RULE_MISSING]
    assert len(missing) == 1
    assert missing[0].subject == NETWORK_1_PROFILE.as_posix()
    assert "network_1" in missing[0].message
    assert PLAN_PATH.as_posix() in missing[0].message


def test_should_refuse_prepared_plan_under_committed_plans_directory_when_audited(
    tmp_path: Path,
) -> None:
    # Given: a clean repository with a machine-bound prepared plan planted under benchmarks/plans/.
    root = tmp_path / "repo"
    build_clean_repository(root)
    prepared = PLANS_DIRECTORY / "prepared-network-1-batch1.json"
    (root / prepared).write_bytes(
        canonical_json_bytes({"schema": PLAN_SCHEMA, "plan_id": "prepared-network-1", "cells": []})
    )
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_PLAN_INVALID refuses the committed prepared plan.
    invalid = [item for item in findings if item.rule_id == RULE_PLAN_INVALID]
    assert len(invalid) == 1
    assert invalid[0].subject == prepared.as_posix()
    assert "prepared run plans" in invalid[0].message
    assert "Why:" in invalid[0].render() and "Fix:" in invalid[0].render()


def test_should_scope_batch1_coverage_and_refuse_invalid_plans_when_plans_vary(
    tmp_path: Path,
) -> None:
    # Given: a repository where network_1 has only batch-16 and network_2 has batch-1 with answer.
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    folders = stage_clean_fixture(
        SOURCE_ROOT,
        root,
        (PLAN_PATH, (PROFILE_DIRECTORY / "network-1-batch16.json", NETWORK_2_PROFILE)),
    )
    shutil.rmtree(folders[0])
    # When: checked as-is, then with an fp32 plan, then with malformed and unknown plan JSON.
    clean_findings = audit_committed_reference_answers(root)
    fp32_plan = copy.deepcopy(load_json(root / PLAN_PATH, "plan"))
    require_object(fp32_plan["requested_execution"], "exec").update(
        compute_dtype="fp32", storage_dtype="fp32"
    )
    require_object(fp32_plan["workload_case"], "case")["numeric_mode"] = "fp32"
    (root / PLANS_DIRECTORY / "fp32-route.json").write_bytes(canonical_json_bytes(fp32_plan))
    fp32_findings = audit_committed_reference_answers(root)
    (root / PLANS_DIRECTORY / "unknown.json").write_text('{"schema": "unknown/v0"}\n')
    (root / PLANS_DIRECTORY / "malformed.json").write_text("{not-json", encoding="utf-8")
    invalid_findings = audit_committed_reference_answers(root)
    # Then: batch-16-only network passes, uncovered fp32 fails, and malformed/unknown plans fail.
    assert clean_findings == ()
    assert any(
        item.rule_id == RULE_MISSING and "network_2" in item.message and "fp32" in item.message
        for item in fp32_findings
    )
    invalid_subjects = {
        item.subject for item in invalid_findings if item.rule_id == RULE_PLAN_INVALID
    }
    assert (PLANS_DIRECTORY / "unknown.json").as_posix() in invalid_subjects
    assert (PLANS_DIRECTORY / "malformed.json").as_posix() in invalid_subjects


@pytest.mark.parametrize(
    ("missing_dir", "expected_rule", "expected_subject"),
    [
        pytest.param(
            COMMITTED_ANSWER_DIRECTORY,
            RULE_MISSING,
            NETWORK_1_PROFILE.as_posix(),
            id="missing-answers-folder",
        ),
        pytest.param(
            PROFILE_DIRECTORY,
            RULE_PLAN_INVALID,
            PROFILE_DIRECTORY.as_posix(),
            id="missing-profiles-folder",
        ),
        pytest.param(
            PLANS_DIRECTORY,
            RULE_PLAN_INVALID,
            PLANS_DIRECTORY.as_posix(),
            id="missing-plans-folder",
        ),
    ],
)
def test_should_fail_closed_when_required_benchmark_folder_is_missing(
    tmp_path: Path, missing_dir: Path, expected_rule: str, expected_subject: str
) -> None:
    # Given: a clean synthetic repository with one required benchmark folder removed.
    root = tmp_path / "repo"
    build_clean_repository(root)
    shutil.rmtree(root / missing_dir)
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: missing folders fail closed with the expected rule and subject.
    assert any(
        item.rule_id == expected_rule and item.subject == expected_subject for item in findings
    )


@pytest.mark.parametrize(
    ("symlink_case", "expected_subject"),
    [
        pytest.param("profiles-dir", PROFILE_DIRECTORY.as_posix(), id="symlink-profiles-dir"),
        pytest.param("profile-file", NETWORK_1_PROFILE.as_posix(), id="symlink-profile-file"),
        pytest.param("plans-dir", PLANS_DIRECTORY.as_posix(), id="symlink-plans-dir"),
        pytest.param("plan-file", PLAN_PATH.as_posix(), id="symlink-plan-file"),
    ],
)
def test_should_refuse_symlinks_when_profiles_or_plans_contain_links(
    tmp_path: Path, symlink_case: str, expected_subject: str
) -> None:
    # Given: a clean synthetic repository with one symlink planted in profiles or plans.
    root = tmp_path / "repo"
    build_clean_repository(root)
    target_path = root / expected_subject
    moved = root / f"external-{symlink_case}"
    target_path.rename(moved)
    target_path.symlink_to(moved, target_is_directory=moved.is_dir())
    # When: the committed-answer audit runs.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_PLAN_INVALID refuses the symlink at its exact relative path.
    assert any(
        item.rule_id == RULE_PLAN_INVALID and item.subject == expected_subject for item in findings
    )


def test_should_refuse_parent_and_nested_symlinks_when_benchmarks_or_plan_subdir_is_linked(
    tmp_path: Path,
) -> None:
    # Given: one repo with a symlinked nested plan folder and one with a symlinked benchmarks root.
    nested_root = tmp_path / "nested"
    build_clean_repository(nested_root)
    external_plans = tmp_path / "external-plans"
    external_plans.mkdir()
    shutil.copyfile(nested_root / PLAN_PATH, external_plans / "linked-plan.json")
    linked_subdir = nested_root / PLANS_DIRECTORY / "linked-subdir"
    linked_subdir.symlink_to(external_plans, target_is_directory=True)
    parent_root = tmp_path / "parent"
    build_clean_repository(parent_root)
    moved_benchmarks = parent_root / "external-benchmarks"
    (parent_root / "benchmarks").rename(moved_benchmarks)
    (parent_root / "benchmarks").symlink_to(moved_benchmarks, target_is_directory=True)
    # When: both repositories are audited.
    nested_findings = audit_committed_reference_answers(nested_root)
    parent_findings = audit_committed_reference_answers(parent_root)
    # Then: both nested and parent-directory symlinks fail closed on answers and plans.
    assert any(
        item.rule_id == RULE_PLAN_INVALID
        and item.subject == (PLANS_DIRECTORY / "linked-subdir").as_posix()
        for item in nested_findings
    )
    assert any(
        item.rule_id == RULE_DIRECTORY and item.subject == "benchmarks" for item in parent_findings
    )
    assert any(
        item.rule_id == RULE_PLAN_INVALID and item.subject == "benchmarks"
        for item in parent_findings
    )


def test_should_refuse_plan_when_compute_and_storage_dtypes_differ(tmp_path: Path) -> None:
    # Given: a clean repository with a settings plan whose compute_dtype differs from storage_dtype.
    root = tmp_path / "repo"
    build_clean_repository(root)
    mismatched = copy.deepcopy(load_json(root / PLAN_PATH, "plan"))
    require_object(mismatched["requested_execution"], "execution").update(
        compute_dtype="fp32", storage_dtype="bf16"
    )
    bad_plan = PLANS_DIRECTORY / "mismatched-dtype.json"
    (root / bad_plan).write_bytes(canonical_json_bytes(mismatched))
    # When: the committed-answer audit checks committed plans.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_PLAN_INVALID refuses the mismatched compute/storage plan.
    assert any(
        item.rule_id == RULE_PLAN_INVALID
        and item.subject == bad_plan.as_posix()
        and "compute and storage types differ" in item.message
        for item in findings
    )


def test_should_refuse_profile_conflict_and_read_each_profile_once_when_profiles_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two profiles for network_1 where the second reports a conflicting model_configuration.
    root = tmp_path / "repo"
    build_clean_repository(root)
    second_profile = PROFILE_DIRECTORY / "network-1-batch16.json"
    shutil.copyfile(SOURCE_ROOT / second_profile, root / second_profile)
    loaded_profiles: list[Path] = []
    json_paths: list[Path] = []

    def conflict_loader(repo_root: Path, path: Path) -> WorkloadProfile:
        loaded_profiles.append(path)
        profile = load_workload_profile(repo_root, path)
        if path == second_profile:
            altered = {**profile.model_configuration, "block_count": 2}
            return replace(profile, model_configuration=altered)
        return profile

    def tracked_load_json(path: Path, description: str, *, canonical: bool = False) -> JsonObject:
        json_paths.append(path)
        return load_json(path, description, canonical=canonical)

    monkeypatch.setattr(plan_coverage, "load_workload_profile", conflict_loader)
    monkeypatch.setattr(plan_coverage, "load_json", tracked_load_json)
    # When: committed network specs are loaded during the audit.
    findings = audit_committed_reference_answers(root)
    # Then: REF_ANSWER_PLAN_INVALID flags the conflict and no profile is re-read via load_json.
    assert any(
        item.rule_id == RULE_PLAN_INVALID
        and item.subject == second_profile.as_posix()
        and "model_configuration conflicts with earlier profile for network_1" in item.message
        for item in findings
    )
    assert len(loaded_profiles) == len(set(loaded_profiles))
    assert not any(path.parent == root / PROFILE_DIRECTORY for path in json_paths)


def _git(root: Path, *arguments: str) -> str:
    git_bin = selected_test_executable(SOURCE_ROOT, "git")
    result = subprocess.run(
        (git_bin, "--no-optional-locks", "-C", str(root), *arguments),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _init_git_fixture(root: Path) -> str:
    tools_path = root / "build/coverage/tmp/test-tools.json"
    tools_path.parent.mkdir(parents=True, exist_ok=True)
    git_path = str(Path(selected_test_executable(SOURCE_ROOT, "git")).resolve(strict=True))
    tools_path.write_text(
        json.dumps({"git_executable": git_path, "schema": "kamerton.coverage-test-tools/v1"}),
        encoding="utf-8",
    )
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "clean fixture")
    return _git(root, "rev-parse", "HEAD")


def _passing_manual(_root: Path) -> ManualCoreResult:
    return ManualCoreResult("passed", (), (), 0, "0" * 64)


def test_should_fail_standard_source_tree_checks_when_planted_answer_is_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a git-tracked synthetic repository with clean committed answers, then a stale one.
    root = tmp_path / "repo"
    folders = build_clean_repository(root)
    base_commit = _init_git_fixture(root)
    # When: gate_registry.run_source_tree_checks runs on clean state and then with a stale answer.
    clean_ok = gate_registry.run_source_tree_checks(root, _passing_manual, base_commit)
    shutil.rmtree(folders["network_2"])
    stale_source = {**reference_source_at(root), "file_count": 106}
    write_committed_answer_fixture(
        root,
        NETWORK_2_PROFILE,
        AnswerFixtureOptions(
            weights_seed_hex=NETWORK_2_SHA,
            identity_overrides={"reference_source": stale_source},
            document_overrides={"reference_source": stale_source},
        ),
    )
    stale_ok = gate_registry.run_source_tree_checks(root, _passing_manual, base_commit)
    stderr_text = capsys.readouterr().err
    # Then: standard check passes on live answers and refuses the planted stale answer with Fix.
    assert clean_ok is True
    assert stale_ok is False
    assert RULE_IDENTITY in stderr_text
    assert "file_count=106" in stderr_text
    assert "--cross-check-initialization" in stderr_text

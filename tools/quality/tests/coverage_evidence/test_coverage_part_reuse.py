"""Successful collector projections retain their own authenticated source attempts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_quality.coverage_core.coverage_artifacts import CoverageArtifactError
from kamerton_quality.coverage_core.coverage_source import (
    CensusFile,
    CoverageCounts,
    counts_document,
)
from kamerton_quality.coverage_evidence import coverage_part_replay
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_execution import coverage_execution_dependencies as dependencies
from kamerton_quality.coverage_execution import coverage_execution_parallel as execution
from kamerton_quality.coverage_part_data import records
from kamerton_quality.coverage_rust import coverage_rust
from kamerton_quality.development import development_selection as selection
from kamerton_quality.gate_execution import component_baselines_from_log
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)
from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_git as _git,
)

_IDENTITY = selection.RuntimeIdentity(
    "sha256:" + "1" * 64, {"python": "observed"}, "kernel", "driver"
)
_COMPONENTS = tuple(
    QualityComponent(
        identifier,
        "interpreted",
        Path(path),
        {"test": (("test",),)},
        SourceBudgets(450, 80, 300, 10),
    )
    for identifier, path in (
        ("rust_burn", "src/rust/burn"),
        ("dotnet_educational", "src/dotnet"),
        ("quality_tools", "tools/quality"),
    )
)
_RUST_TOOL = "tools/quality/src/kamerton_quality/coverage_rust/coverage_rust_environment.py"


@pytest.fixture
def source_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    install_decision(root)
    monkeypatch.setattr(
        dependencies,
        "registered_part_commands",
        lambda _root, _part, **_kwargs: ({"id": "collector", "argv": ["collector"]},),
    )
    monkeypatch.setattr(
        coverage_part_replay, "replay_part", lambda part, _root, **_kwargs: part.projection
    )
    monkeypatch.setattr(coverage_part_replay, "authenticated_commands", lambda part: part.commands)
    monkeypatch.setattr(coverage_part_replay, "_source_proof", lambda _part: _IDENTITY)
    monkeypatch.setattr(records, "source_proof", lambda _part: _IDENTITY)
    monkeypatch.setattr(
        coverage_part_replay, "part_inputs", lambda part, _root, **_kwargs: part.input_digests
    )
    monkeypatch.setattr(coverage_part_replay, "authenticate_join_request", lambda _request: None)
    monkeypatch.setattr(coverage_part_replay, "require_part_policy", lambda _root: None)
    for relative in (
        "src/rust/burn/engine.rs",
        _RUST_TOOL,
        "canonical-reference/src/kamerton_canonical/value.py",
        "tools/test-harness/src/kamerton_benchmark/value.py",
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("value = 1\n")
    _git(root, "init", "--quiet")
    stage_fixture_git(root)
    _git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "add", ".")
    _git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    return root


@pytest.mark.parametrize(
    "ambient",
    ("absent", "matching", "stale"),
    ids=("missing-caller", "matched-caller", "stale-caller"),
)
def test_should_bind_actual_worktree_when_source_context_is_requested(
    source_repository: Path,
    ambient: str,
) -> None:
    # Given: A real clean worktree and an absent, correct or stale caller claim.
    runner = {"PATH": str(fixture_executable().parent)}
    expected = {
        "KAMERTON_SOURCE_COMMIT": _git(source_repository, "rev-parse", "HEAD"),
        "KAMERTON_SOURCE_TREE": _git(source_repository, "rev-parse", "HEAD^{tree}"),
    }
    if ambient != "absent":
        runner.update(expected)
    if ambient == "stale":
        runner["KAMERTON_SOURCE_TREE"] = "a" * 40
    # When: Source binding reads Git instead of accepting the caller's identity.
    if ambient == "stale":
        with pytest.raises(CoverageArtifactError, match="caller source identity differs"):
            reuse.source_environment(source_repository, runner)
    else:
        assert reuse.source_environment(source_repository, runner) == expected
    # Then: Neither absent context nor a stale value can become an unauthenticated producer.
    assert expected["KAMERTON_SOURCE_COMMIT"] != expected["KAMERTON_SOURCE_TREE"]


def test_should_keep_untracked_inputs_when_only_registered_tool_caches_are_generated(
    source_repository: Path,
) -> None:
    # Given: Registered cache roots beside lookalikes and an ignored real fixture input.
    cache_roots = (".mypy_cache", ".ruff_cache", "canonical-reference/.ruff_cache")
    input_roots = (".mypy_cache-extra", "src/.ruff_cache")
    for name in (*cache_roots, *input_roots):
        directory = source_repository / name
        directory.mkdir(parents=True)
        (directory / "state.json").write_text("{}")
    (source_repository / "unknown-input.bin").write_bytes(b"real input")
    (source_repository / ".git/info/exclude").write_text("unknown-input.bin\n")
    # When: The shared development selector examines untracked files, not general gitignore rules.
    inputs = selection._untracked(source_repository)
    # Then: Only registered caches are excluded; similar names and ignored inputs remain bound.
    assert "unknown-input.bin" in inputs
    assert {name + "/state.json" for name in input_roots} <= set(inputs)
    assert not {name + "/state.json" for name in cache_roots}.intersection(inputs)


def test_should_refuse_binding_when_source_is_missing_or_dirty(source_repository: Path) -> None:
    # Given: An untracked input in an otherwise valid worktree.
    (source_repository / "unknown-input").write_text("changed")
    # When: Source capture checks both the worktree envelope and the exact repository root.
    with pytest.raises(CoverageArtifactError, match="not clean"):
        reuse.source_environment(source_repository, {"PATH": str(fixture_executable().parent)})
    with pytest.raises(CoverageArtifactError, match="unavailable"):
        reuse.source_environment(
            source_repository / "src", {"PATH": str(fixture_executable().parent)}
        )
    # Then: Missing and dirty identities cannot be inferred from the containing checkout.
    assert (source_repository / "unknown-input").read_text() == "changed"


def _part(root: Path, artifact: Path, identifier: str = "rust") -> reuse.CoveragePart:
    artifact.write_text("captured successful collector output\n")
    return reuse.record_part(
        root,
        identifier,
        "attempt-1",
        reuse.PartCapture(
            {"input": "a" * 64},
            ({"id": "collector", "argv": ["collector"], "observed_exit": 0},),
            (artifact,),
            {"status": "passed"},
        ),
    )


@pytest.mark.parametrize(
    "mutation",
    ("changed", "failed", "missing", "tampered"),
    ids=("changed-input", "failed-command", "missing-part", "tampered-log"),
)
def test_should_select_collector_when_its_earlier_part_cannot_carry(
    source_repository: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: One independently successful part from a mixed-result source attempt.
    artifact = tmp_path / "collector.log"
    part = _part(source_repository, artifact)
    inputs = {"rust": {"input": "a" * 64}}
    if mutation == "changed":
        inputs["rust"]["input"] = "b" * 64
    if mutation == "failed":
        part = replace(
            part, commands=({"id": "collector", "argv": ["collector"], "observed_exit": 1},)
        )
    if mutation == "tampered":
        artifact.write_text("different output")
    # When: Carry-forward authenticates the complete input mapping and retained artifacts.
    selected = reuse.select_reusable_parts(
        () if mutation == "missing" else (part,), inputs, root=source_repository
    )
    # Then: The affected part reruns; no failed or missing contribution earns a pass.
    assert selected.run == {"rust"} and not selected.kept and selected.refusals["rust"]


def test_should_select_only_real_consumers_when_native_collector_input_changes(
    source_repository: Path,
) -> None:
    # Given: Genuine baselines and exact per-part input closures on one candidate line.
    baseline = _git(source_repository, "rev-parse", "HEAD")
    before = {
        name: selection.component_input_digests(
            source_repository, _COMPONENTS, frozenset({name}), _IDENTITY
        )
        for name in ("rust_burn", "dotnet_educational")
    }
    (source_repository / _RUST_TOOL).write_text("value = 2\n")
    # When: A collector-scoped non-src path changes in its actual collector read set.
    selected = selection.select_components(
        source_repository,
        _COMPONENTS,
        dict.fromkeys((row.component_id for row in _COMPONENTS), baseline),
        (_IDENTITY, _IDENTITY),
    )
    after = {
        name: selection.component_input_digests(
            source_repository, _COMPONENTS, frozenset({name}), _IDENTITY
        )
        for name in before
    }
    # Then: Rust and the tooling tests run, while unrelated native inputs remain byte-identical.
    assert selected.run == {"rust_burn", "quality_tools"}
    assert before["rust_burn"] != after["rust_burn"]
    assert before["dotnet_educational"] == after["dotnet_educational"]


def test_should_close_only_unproven_dependencies_when_registered_collector_is_selected(
    source_repository: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: All original integrity commands passed even though a later collector failed.
    identifiers = ("integrity_check_tests", "integrity_mutate_checkers", "coverage_census")
    commands = tuple(
        {"id": name, "argv": [name], "expected_exit": 0}
        for name in (*identifiers, "rust_llvm_cov_json")
    )
    part = _part(source_repository, tmp_path / "integrity.log", "integrity")
    part = replace(
        part,
        commands=tuple({**row, "observed_exit": 0} for row in commands[:3]),
        command_ids=tuple(sorted(identifiers)),
    )
    monkeypatch.setattr(
        dependencies, "registered_part_commands", lambda *_args, **_kwargs: commands[:3]
    )
    # When: The existing registered dependency graph filters the selected command sequence.
    selected = execution.select_part_commands(
        commands,
        frozenset({"rust_llvm_cov_json"}),
        ((part, part.input_digests),),
        dotnet_active=False,
        root=source_repository,
    )
    # Then: Already proven prerequisites are not launched again.
    assert [row["id"] for row in selected] == ["rust_llvm_cov_json"]


@pytest.mark.parametrize("failure", ("exit", "status"), ids=("exit", "status"))
def test_should_keep_successful_component_when_its_round_failed_elsewhere(
    source_repository: Path,
    tmp_path: Path,
    failure: str,
) -> None:
    # Given: Captured complete command rows for one success and an independent failure.
    rows = [
        {
            "component_id": row.component_id,
            "gate_id": "test",
            "command_index": 0,
            "argv": ["test"],
            "observed_exit": 1 if row.component_id == "rust_burn" else 0,
        }
        for row in _COMPONENTS
    ]
    if failure == "status":
        rows[0].update(observed_exit=0, status="failed")
    log = tmp_path / "ordinary.log"
    log.write_text("\n".join(json.dumps(row) for row in rows))
    # When: The existing component census authenticates the captured log and stable runtime.
    kept = component_baselines_from_log(
        source_repository,
        _COMPONENTS,
        log,
        hashlib.sha256(log.read_bytes()).hexdigest(),
        (_IDENTITY, _IDENTITY),
    )
    # Then: Only fully successful components retain their actual original source commit.
    assert set(kept) == {"dotnet_educational", "quality_tools"}
    assert set(kept.values()) == {_git(source_repository, "rev-parse", "HEAD")}


def _native_projection(source: CensusFile) -> dict[str, object]:
    counts = CoverageCounts(1, 1, 0, 0)
    report = coverage_rust.RustCoverageReport(
        (coverage_rust.RustFileCoverage(source, counts),), counts
    )
    built = coverage_rust.project_rust_coverage(
        report, ("rust_educational",), include_in_aggregate=True
    )
    assert built.files[0]["counts"] == counts_document(counts)
    return {
        "status": "passed",
        "language_id": built.language_id,
        "include_in_aggregate": built.include_in_aggregate,
        "files": [{**row, "source_sha256": source.sha256} for row in built.files],
        "language_total": built.language_total,
    }


def test_should_keep_engine_passes_when_only_coverage_policy_changes(
    source_repository: Path,
) -> None:
    # Given: An existing policy and genuine per-component source baselines.
    path = source_repository / "spec/decisions/COV-001.json"
    values: dict[str, str] = {}
    execution_policy: dict[str, object] = {
        "environment": {"rust_coverage_child": {"authenticated_local_values": values}}
    }
    evidence: dict[str, object] = {}
    policy: dict[str, object] = {
        "revision": 40,
        "evidence": evidence,
        "execution": execution_policy,
    }
    path.write_text(json.dumps(policy))
    _git(source_repository, "add", ".")
    _git(
        source_repository,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "policy",
    )
    baseline = _git(source_repository, "rev-parse", "HEAD")
    previous = selection.component_input_digests(
        source_repository, _COMPONENTS, frozenset({"dotnet_educational"}), _IDENTITY
    )
    # When: Source-authentication and verification-only metadata change, not collector mathematics.
    policy["revision"] = 41
    values.update(KAMERTON_SOURCE_COMMIT="clean HEAD", KAMERTON_SOURCE_TREE="clean tree")
    execution_policy["part_reuse"] = {"scope": "development"}
    evidence["part_projection_report"] = {"schema": "part-report"}
    path.write_text(json.dumps(policy))
    chosen = selection.select_components(
        source_repository,
        _COMPONENTS,
        dict.fromkeys((row.component_id for row in _COMPONENTS), baseline),
        (_IDENTITY, _IDENTITY),
    )
    # Then: it keeps ordinary engines independent of coverage judging-policy bytes.
    assert chosen.run == {"quality_tools"}
    assert chosen.kept == {"rust_burn": baseline, "dotnet_educational": baseline}
    assert (
        selection.component_input_digests(
            source_repository, _COMPONENTS, frozenset({"dotnet_educational"}), _IDENTITY
        )
        == previous
    )


def test_should_reject_subset_when_part_omits_a_required_registered_command(
    source_repository: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A collector with two registered commands but only its successful first command.
    monkeypatch.setattr(
        dependencies,
        "registered_part_commands",
        lambda _root, _part, **_kwargs: (
            {"id": "collector", "argv": ["collector"]},
            {"id": "required", "argv": ["required"]},
        ),
    )
    # When: A captured part attempts to omit the missing command.
    with pytest.raises(ValueError, match="command denominator differs"):
        _part(source_repository, tmp_path / "subset.log")
    # Then: An incomplete unit cannot become a carry-forward baseline.
    assert (tmp_path / "subset.log").is_file()

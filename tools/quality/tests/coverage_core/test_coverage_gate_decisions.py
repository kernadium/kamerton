"""Live and candidate decision-binding tests for the COV-001 gate."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import kamerton_quality.coverage_core.coverage_gate as subject
import pytest
from kamerton_quality import bootstrap
from kamerton_quality.coverage_core.coverage_components import verify_component_floors
from kamerton_quality.coverage_core.coverage_gate import CoveragePaths, coverage_input, sha256_bytes
from kamerton_quality.coverage_core.coverage_language_inputs import verify_python_configuration
from kamerton_quality.coverage_dotnet import (
    coverage_dotnet,
    coverage_dotnet_build,
    coverage_dotnet_build_inputs,
)
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution.coverage_execution_commands import default_coverage_paths
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.csharp.audit import registered_csharp_test_roots

_SHA256_HEX_LENGTH = 64


def _capture_paths(root: Path, monkeypatch: pytest.MonkeyPatch) -> CoveragePaths:
    files = tuple(root / str(index) for index in range(7))
    for path in files:
        path.write_text("{}", encoding="utf-8")
    paths = CoveragePaths(*files)
    registry = json.loads(
        (Path(__file__).resolve().parents[4] / "spec/quality-gates.json").read_bytes()
    )
    registry["shared_component_minimums"] = {}
    subject.write_canonical_json(paths.quality_registry_path, registry)
    monkeypatch.setattr(
        subject, "load_coverage_decision", lambda _paths: {"execution": {"test_reuse": {}}}
    )
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    monkeypatch.setattr(subject, "load_engine_ids", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(subject, "build_census", lambda *_args: ((), ()))
    return paths


def test_should_preserve_collection_hash_when_only_component_judgment_minimum_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: real registry bytes and a fixed per-file report, with only unrelated IO isolated.
    paths = _capture_paths(tmp_path, monkeypatch)
    registry = json.loads(paths.quality_registry_path.read_bytes())
    first, first_fields, *_ = coverage_input(tmp_path, paths)
    assert first_fields["quality_registry_sha256"] == sha256_bytes(
        subject.canonical_json_bytes(
            {key: value for key, value in registry.items() if key != "shared_component_minimums"}
        )
    )
    source = {
        "path": "tools/quality/src/kamerton_quality/source.py",
        "owner": "shared",
        "counts": {
            "covered_statements": 90,
            "total_statements": 100,
            "covered_branches": 0,
            "total_branches": 0,
        },
    }
    statuses = []
    # When: the same captured raw counts are judged with two different authored component minima.
    for minimum in (9000, 9100):
        registry["shared_component_minimums"] = {"quality_tools": minimum}
        subject.write_canonical_json(paths.quality_registry_path, registry)
        current, fields, *_ = coverage_input(tmp_path, paths)
        subject.write_canonical_json(tmp_path / "spec/quality-gates.json", registry)
        result: dict[str, object] = {"engines": [], "files": [source], "status": "passed"}
        verify_component_floors(
            tmp_path, {"thresholds": {"protected_source_subfloors": []}}, result
        )
        statuses.append(result["status"])
        assert current == first
        assert fields == first_fields
    # Then: collection identity is stable, but the unchanged raw report's judgment really changes.
    assert statuses == ["passed", "failed"]
    assert first_fields["quality_registry_sha256"] != subject.sha256_file(
        paths.quality_registry_path
    )


@pytest.mark.parametrize(
    "field",
    (
        "components",
        "frontdoor",
        "required_compiled_gates",
        "required_interpreted_gates",
        "complexity_semantics",
    ),
    ids=("component-recipes", "frontdoor", "compiled-gates", "interpreted-gates", "complexity"),
)
def test_should_change_collection_hash_when_nonfloor_registry_field_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    # Given: actual current registry fields and the real collection hash composition.
    paths = _capture_paths(tmp_path, monkeypatch)
    registry = json.loads(paths.quality_registry_path.read_bytes())
    assert field in registry
    first, first_fields, *_ = coverage_input(tmp_path, paths)
    # When: one nonfloor field's bytes change, independently of minimum publication.
    registry[field] = {"planted": registry[field]}
    subject.write_canonical_json(paths.quality_registry_path, registry)
    second, second_fields, *_ = coverage_input(tmp_path, paths)
    # Then: only the floor map is omitted; unrelated recipe and source-policy fields remain bound.
    assert second != first
    assert second_fields["quality_registry_sha256"] != first_fields["quality_registry_sha256"]


def _isolate_live_local_build_artifacts(
    monkeypatch: pytest.MonkeyPatch, repository_root: Path
) -> None:
    """Bind COV-001's pinned records without reading live local build/ artifacts."""
    original_static = coverage_dotnet_build.static_input_fields
    original_identity = coverage_dotnet_build_inputs._identity
    offline_feed = repository_root / coverage_dotnet_build.OFFLINE_FEED_ROOT

    def checked_identity(root: Path, path: Path) -> Mapping[str, object]:
        assert not path.is_relative_to(offline_feed), f"read live .NET offline feed: {path}"
        return original_identity(root, path)

    def without_staged_feed(
        root: Path,
        census: coverage_dotnet.DotnetCoverageCensus,
        execution: Mapping[str, object],
        *,
        require_staged: bool = True,
    ) -> Mapping[str, object]:
        del require_staged
        return original_static(root, census, execution, require_staged=False)

    monkeypatch.setattr(coverage_dotnet_build_inputs, "_identity", checked_identity)
    monkeypatch.setattr(coverage_dotnet_build, "static_input_fields", without_staged_feed)
    monkeypatch.setattr(
        bootstrap,
        "require_engine_runtime",
        lambda root, _engine: root / "requirements/quality.lock.txt",
    )
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            "source_commit": "a" * 40,
            "source_tree": "b" * 40,
            "runtime_sha256": "c" * 64,
            "execution_environment_sha256": "d" * 64,
            "local_environment_sha256": "e" * 64,
        },
    )


def test_should_bind_input_when_approved_repository_census_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the approved live repository and all coverage input paths, without local build state
    repository_root = Path(__file__).resolve().parents[4]
    _isolate_live_local_build_artifacts(monkeypatch, repository_root)
    paths = CoveragePaths(
        checker_registry_path=repository_root / "spec/checker-registry.json",
        configuration_path=repository_root / "spec/coverage/python.coveragerc",
        decision_path=repository_root / "spec/decisions/COV-001.json",
        engine_registry_path=repository_root / "spec/engines.json",
        quality_lock_path=repository_root / "requirements/quality.lock.txt",
        quality_registry_path=repository_root / "spec/quality-gates.json",
        source_ownership_path=repository_root / "spec/source-ownership.json",
    )
    decision = json.loads(paths.decision_path.read_bytes())
    staging = decision["execution"]["artifact_staging"]
    staging_identity = staging["identity"]

    # When: the prebuild coverage input is resolved
    input_sha256, digests, production, tests = coverage_input(repository_root, paths, prebuild=True)

    # Then: the digest binds complete production, test, and .NET inputs without live build/ files
    assert len(input_sha256) == _SHA256_HEX_LENGTH
    assert digests["cov_001_decision_sha256"] == sha256_bytes(paths.decision_path.read_bytes())
    assert digests["dotnet_staged_coverlet"] == {
        "byte_count": staging_identity["byte_count"],
        "path": staging["destination"],
        "sha256": staging_identity["sha256"],
    }
    assert {
        "active_arch_001_sha256",
        "architecture_conformance_artifact_set_sha256",
        "dotnet_coverage_nonreportable_manifest",
        "dotnet_prebuild_files",
        "dotnet_source_census_sha256",
        "dotnet_staged_coverlet",
        "dotnet_test_census_sha256",
    } <= set(digests)
    assert "dotnet_package_layout_sha256" not in digests
    assert not any("raw" in key for key in digests)
    assert production
    assert tests


@pytest.mark.parametrize(
    ("change", "guard"),
    (
        ("aggregate", "per-component-only"),
        ("per_engine", "floor"),
        ("canonical", "floor"),
        ("benchmark", "floor"),
        ("generated", "exclusions"),
        ("vendor", "exclusions"),
        ("algorithm", "evidence validity"),
        ("zero", "PASS meaning"),
    ),
    ids=(
        "forbidden-overall-floor",
        "engine-floor",
        "canonical-floor",
        "benchmark-floor",
        "generated-exclusion",
        "vendor-exclusion",
        "unauthenticated-evidence",
        "empty-is-not-pass",
    ),
)
def test_should_refuse_guarantee_change_when_ordinary_cov_loader_reads_planted_input(
    tmp_path: Path,
    change: str,
    guard: str,
) -> None:
    # Given: Real current COV metadata with exactly one semantic guarantee changed.
    root = Path(__file__).resolve().parents[4]
    paths = default_coverage_paths(tmp_path)
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    thresholds = decision["thresholds"]
    if change == "aggregate":
        thresholds["aggregate"] = {"minimum_basis_points": 8800}
    elif change == "per_engine":
        thresholds[change]["minimum_basis_points"] -= 1
    elif change in {"canonical", "benchmark"}:
        thresholds["protected_source_subfloors"][change == "benchmark"]["minimum_basis_points"] -= 1
    elif change in {"generated", "vendor"}:
        decision["denominator"][f"{change}_source_exclusions"].append("new/source.py")
    elif change == "algorithm":
        decision["evidence"]["coverage_input_sha256"]["algorithm"] = "unverified input"
    else:
        thresholds["per_engine"]["requires_total_units_greater_than_zero"] = False
    subject.write_canonical_json(paths.decision_path, decision)
    paths.configuration_path.parent.mkdir(parents=True, exist_ok=True)
    paths.configuration_path.write_bytes((root / "spec/coverage/python.coveragerc").read_bytes())
    # When: The production reader sees ordinary bytes rather than a fixed whole-file digest.
    with pytest.raises(subject.CoverageError, match=f"COV-001.*{guard}"):
        subject.load_coverage_decision(paths)
    # Then: Meaning/floor/exclusion/eligibility changes need the maintainer, not just a new hash.
    assert paths.decision_path.is_file()


@pytest.mark.parametrize(
    "change", ("path", "command", "ownership"), ids=("locator", "argv", "owner-registry")
)
def test_should_allow_maintenance_when_cov_guarantees_and_configuration_are_unchanged(
    tmp_path: Path,
    change: str,
) -> None:
    # Given: Ordinary COV path/command/ownership metadata, with every semantic leaf unchanged.
    root = Path(__file__).resolve().parents[4]
    paths = default_coverage_paths(tmp_path)
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    if change == "command":
        decision["execution"]["commands"][0]["argv"][0] = "build/relocated-python"
    elif change == "ownership":
        decision["denominator"]["ownership"]["registry"] = "spec/renamed-owners.json"
    else:
        decision["execution"]["working_directory"] = "relocated-worktree"
    subject.write_canonical_json(paths.decision_path, decision)
    paths.configuration_path.parent.mkdir(parents=True, exist_ok=True)
    paths.configuration_path.write_bytes((root / "spec/coverage/python.coveragerc").read_bytes())
    # When: The production metadata loader checks the same explicit guarantees.
    observed = subject.load_coverage_decision(paths)
    # Then: Maintenance is not refused as an unapproved whole-file byte difference.
    assert observed == decision


def test_should_collect_every_test_root_once_when_python_coverage_runs_are_registered() -> None:
    # Given: the approved coverage decision and its registered execution commands
    repository_root = Path(__file__).resolve().parents[4]
    decision = json.loads((repository_root / "spec/decisions/COV-001.json").read_bytes())
    commands = decision["execution"]["commands"]

    # When: every declared Python collection run, including the locked SDK children, is selected.
    runs = {
        command["id"]: command["argv"]
        for command in commands
        if command["id"]
        in {
            "python_coverage_run",
            "python_triton_coverage_run",
            "python_harness_coverage_run",
            "python_quality_coverage_run",
            "python_jax_coverage_run",
            "python_iree_coverage_run",
        }
    }

    # Then: each registered root is collected once in parallel mode with combine steps.
    assert set(runs) == {
        "python_coverage_run",
        "python_triton_coverage_run",
        "python_harness_coverage_run",
        "python_quality_coverage_run",
        "python_jax_coverage_run",
        "python_iree_coverage_run",
    }
    collected = [argument for run in runs.values() for argument in run]
    for test_root in decision["denominator"]["python"]["test_roots"]:
        assert collected.count(test_root) == 1
    for run in runs.values():
        assert "--append" not in run
    by_id = {command["id"]: command["argv"] for command in commands}
    assert by_id["python_canonical_suite_coverage_combine"] == [
        ".venv/bin/python",
        "-m",
        "coverage",
        "combine",
        "--rcfile=spec/coverage/python.coveragerc",
    ]
    assert by_id["python_coverage_combine"] == [
        ".venv/bin/python",
        "-m",
        "coverage",
        "combine",
        "--append",
        "--rcfile=spec/coverage/python.coveragerc",
    ]
    assert runs["python_iree_coverage_run"][-1] == "src/python/iree/tests"
    assert "not rocm" not in runs["python_iree_coverage_run"]
    assert "rocm" not in runs["python_iree_coverage_run"]
    assert "xdist" not in runs["python_iree_coverage_run"]
    assert runs["python_jax_coverage_run"][-3:] == ["-m", "not rocm", "src/python/jax/tests"]
    assert runs["python_triton_coverage_run"][-1] == "src/python/triton/tests"
    assert runs["python_harness_coverage_run"][-1] == "tools/test-harness/tests"
    assert runs["python_quality_coverage_run"][-4:] == [
        "-m",
        "not timing",
        "src/mojo/tests/max_gpu/compiled",
        "tools/quality/tests",
    ]
    for suite in (
        "python_coverage_run",
        "python_triton_coverage_run",
        "python_harness_coverage_run",
        "python_quality_coverage_run",
        "python_jax_coverage_run",
    ):
        assert "-p" in runs[suite] and "xdist" in runs[suite] and "loadscope" in runs[suite]


def test_should_read_every_dotnet_test_folder_when_the_test_rules_take_their_roots() -> None:
    # Given: the approved coverage decision and .NET layout that feed the C# test-rule check.
    repository_root = Path(__file__).resolve().parents[4]
    decision = json.loads((repository_root / "spec/decisions/COV-001.json").read_bytes())
    dotnet = decision["denominator"]["csharp_dotnet"]

    # When: the active test-rule roots are compared with the test folders that exist on disk.
    active = {
        root.relative_to(repository_root).as_posix()
        for root in registered_csharp_test_roots(repository_root, dotnet)
    }
    on_disk = {
        folder.relative_to(repository_root).as_posix()
        for folder in (repository_root / "src/dotnet").iterdir()
        if folder.is_dir() and folder.name.endswith(("Tests", "TestSupport"))
    }

    # Then: no .NET test project or test-support folder is left out of the test-rule check, and
    # the top-level csharp_dotnet lists carry the single two-engine census without profile copies.
    assert active == on_disk
    assert set(dotnet["two_engine_profile"]).isdisjoint(
        {"ownership", "production_roots", "test_roots"}
    )


def test_should_accept_configuration_maintenance_when_measurement_semantics_are_unchanged(
    tmp_path: Path,
) -> None:
    # Given: current measurement semantics with only comments and source order changed.
    repository_root = Path(__file__).resolve().parents[4]
    decision = json.loads((repository_root / "spec/decisions/COV-001.json").read_bytes())
    configuration = (repository_root / "spec/coverage/python.coveragerc").read_text(
        encoding="utf-8"
    )
    roots = decision["denominator"]["python"]["production_roots"]
    original = "source =\n" + configuration.split("source =\n", 1)[1].split("\n\n", 1)[0]
    assert {line.strip() for line in original.splitlines()[1:]} == set(roots)
    replacement = "source =\n" + "\n".join(f"    {root}" for root in reversed(roots))
    assert configuration.count(original) == 1
    path = tmp_path / "coverage.rc"
    path.write_text("# maintenance comment\n" + configuration.replace(original, replacement))
    # When: the production reader checks INI semantics rather than literal file bytes.
    verify_python_configuration(path, decision)
    # Then: no copied configuration text or digest is required in decision metadata.
    assert set(decision["coverage_configuration"]) == {"path"}


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ("branch = true", "branch = false"),
        ("relative_files = true", "relative_files = false"),
        ("parallel = true", "parallel = false"),
        ("patch =\n    subprocess", "patch ="),
        ("    tools/quality/src/kamerton_quality\n", ""),
        ("partial_branches =\n    (?!)", "partial_branches =\n    .*"),
        ("exclude_lines =", "exclude_lines =\n    pragma: no cover"),
    ),
    ids=(
        "branches",
        "relative-files",
        "parallel",
        "patch-subprocess",
        "missing-source",
        "partial-branches",
        "extra-exclusion",
    ),
)
def test_should_refuse_configuration_when_measurement_semantics_change(
    tmp_path: Path, old: str, new: str
) -> None:
    # Given: one real measurement property changed in otherwise current configuration.
    root = Path(__file__).resolve().parents[4]
    decision = json.loads((root / "spec/decisions/COV-001.json").read_bytes())
    text = (root / "spec/coverage/python.coveragerc").read_text(encoding="utf-8")
    assert text.count(old) == 1
    path = tmp_path / "coverage.rc"
    path.write_text(text.replace(old, new), encoding="utf-8")
    # When: the normal reader checks actual measurement semantics.
    # Then: changing a checksum cannot admit the changed measurement rule.
    with pytest.raises(subject.CoverageError, match="COV001_TAMPERED_CONFIGURATION"):
        verify_python_configuration(path, decision)

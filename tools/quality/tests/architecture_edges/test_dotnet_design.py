"""Behavior tests for the exact activated multi-engine .NET layout checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from xml.etree import ElementTree

import pytest
import rfc8785
from kamerton_quality.decision_contracts import dotnet_design
from kamerton_quality.decision_contracts.decision_contract_errors import DecisionContractError
from kamerton_quality.decision_contracts.dotnet_design import (
    MUTATION_ID,
    validate_dotnet_layout_document,
    validate_dotnet_package_layout,
)
from kamerton_quality.manual_core import manual_core_mutations

from tools.quality.tests.checker_controls.engine_registry_fixture_support import (
    write_engine_registry,
)

_LOCATABLE_FACADE_IDS = (
    "configuration",
    "random_number_generation",
    "data_type",
    "tensorpack",
    "kernels",
    "engine",
    "optimizer",
    "diagnostics",
    "runner",
)
_ENGINE_IDS = ("dotnet_educational", "dotnet_optimized")
_RUNNER_PROJECT = Path("src/dotnet/Kamerton.Educational.Runner/Kamerton.Educational.Runner.csproj")


def _root() -> Path:
    return Path(__file__).resolve().parents[4]


def test_should_accept_exact_layout_when_multi_engine_checkpoint_runs() -> None:
    # Given: the repository containing the approved activated multi-engine layout
    repository_root = _root()
    # When: the .NET package layout checkpoint is validated
    document = validate_dotnet_package_layout(repository_root)
    engines = cast(list[dict[str, object]], document["engines"])
    # Then: both expected engines report the complete locatable facade roster
    assert tuple(engine["engine_id"] for engine in engines) == _ENGINE_IDS
    for engine in engines:
        facade_rows = cast(list[dict[str, str]], engine["facade_paths"])
        assert tuple(row["facade_id"] for row in facade_rows) == _LOCATABLE_FACADE_IDS


@pytest.mark.parametrize(
    "change",
    ("independence", "eligibility", "owner"),
    ids=("foreign-core-owner", "unsupported-backend", "ordinary-test-owner"),
)
def test_should_preserve_guarantees_when_dotnet_ownership_or_eligibility_is_edited(
    change: str,
) -> None:
    # Given: A structurally valid current layout without an approval byte pin.
    document = json.loads((_root() / "spec/dotnet-package-layout.json").read_bytes())
    if change == "eligibility":
        document["engines"][0]["backend_id"] = "gpu"
    else:
        project = next(
            row
            for row in document["projects"]
            if row["id"] == ("educational" if change == "independence" else "educational_tests")
        )
        project["owner"] = "shared" if change == "independence" else "test:shared"
    # When: Narrow structural/independence/eligibility assertions validate the declaration.
    if change == "owner":
        validate_dotnet_layout_document(document, True)
    else:
        with pytest.raises(DecisionContractError, match=r"ARCH-001.*(independence|eligibility)"):
            validate_dotnet_layout_document(document, True)
    # Then: Real guarantees reject edits, while ordinary test-owner maintenance is allowed.
    assert document["schema"] == "kamerton.dotnet-package-layout/v1"


@pytest.mark.parametrize(
    "change",
    (
        pytest.param("missing-responsibility", id="missing-responsibility"),
        pytest.param("extra-math", id="extra-math"),
        pytest.param("missing-prohibition", id="missing-prohibition"),
    ),
)
def test_should_reject_runner_support_scope_when_approved_guarantees_change(change: str) -> None:
    # Given: The approved layout permits only its seven enumerated shared responsibilities.
    document = json.loads((_root() / "spec/dotnet-package-layout.json").read_bytes())
    support = document["runner_support_contract"]
    if change == "missing-responsibility":
        support["allowed_responsibilities"].remove("fixed resident-probe data")
    elif change == "extra-math":
        support["allowed_responsibilities"].append("numerical behavior")
    else:
        support["forbidden_responsibilities"].remove("evidence construction or verification")

    # When: the same layout validator checks the mutated sharing boundary.
    with pytest.raises(DecisionContractError, match="runner-support independence"):
        # Then: no extra numerical/evidence responsibility or partial declaration is accepted.
        validate_dotnet_layout_document(document, True)


@pytest.mark.parametrize(
    "dependency",
    ("diagnostics", "snapshot_artifacts"),
    ids=("numerical-result-type-owner", "authenticated-roster-owner"),
)
def test_should_reject_selftest_callback_scope_when_a_type_owner_is_missing(
    dependency: str,
) -> None:
    # Given: The approved callback-only row loop with one required type-owner edge removed.
    document = json.loads((_root() / "spec/dotnet-package-layout.json").read_bytes())
    document["runner_support_contract"]["dependencies"].remove(dependency)

    # When: The exact declared shared-owner boundary is validated.
    with pytest.raises(DecisionContractError, match="runner-support independence"):
        validate_dotnet_layout_document(document, True)

    # Then: A partially declared callback dependency cannot silently enter the family layout.
    assert dependency not in document["runner_support_contract"]["dependencies"]


def test_should_keep_selftest_result_types_visible_when_family_edges_are_explicit() -> None:
    # Given: The shared driver and the two existing owners of its immutable argument/result types.
    root = _root() / "src/dotnet"
    project = ElementTree.parse(root / "Kamerton.RunnerSupport/Kamerton.RunnerSupport.csproj")

    # When: Actual project edges and the type owners' explicit friend declarations are read.
    references = sorted(row.attrib["Include"] for row in project.findall(".//ProjectReference"))
    friends = {
        owner: {
            row.attrib["Include"]
            for row in ElementTree.parse(root / owner / (owner + ".csproj")).findall(
                ".//InternalsVisibleTo"
            )
        }
        for owner in ("Kamerton.Diagnostics", "Kamerton.SnapshotArtifacts")
    }

    # Then: No engine is imported and both internal type owners explicitly admit the shared driver.
    assert references == [
        "../Kamerton.Contracts/Kamerton.Contracts.csproj",
        "../Kamerton.Diagnostics/Kamerton.Diagnostics.csproj",
        "../Kamerton.SnapshotArtifacts/Kamerton.SnapshotArtifacts.csproj",
    ]
    assert all("Kamerton.RunnerSupport" in observed for observed in friends.values())


def test_should_only_locate_existing_paths_when_multi_engine_layout_is_checked() -> None:
    # Given: the repository's approved activated multi-engine package layout
    repository_root = _root()

    # When: every declared facade path is resolved from validation output
    document = validate_dotnet_package_layout(repository_root)
    engines = cast(list[dict[str, object]], document["engines"])
    facade_rows = tuple(
        facade
        for engine in engines
        for facade in cast(list[dict[str, str]], engine["facade_paths"])
    )
    resolved_paths = tuple(repository_root / row["path"] for row in facade_rows)

    # Then: the locator contains no status prose and every target exists
    assert all("implementation_status" not in row for row in facade_rows)
    assert all(path.exists() for path in resolved_paths)


def test_should_reject_declared_path_when_target_does_not_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one declared facade target is absent from the repository
    repository_root = _root()
    missing_path = repository_root / "src/dotnet/Kamerton.Educational/Configuration"
    path_exists = Path.exists

    def exists_except_missing(path: Path) -> bool:
        return path != missing_path and path_exists(path)

    monkeypatch.setattr(Path, "exists", exists_except_missing)

    # When: package-layout validation resolves every declared target
    def operation() -> None:
        validate_dotnet_package_layout(repository_root)

    # Then: the missing target is rejected under the existing path rule
    with pytest.raises(DecisionContractError) as caught:
        operation()
    assert caught.value.rule_id == MUTATION_ID


def test_should_keep_executable_wrapper_at_host_entry_when_layout_is_checked() -> None:
    # Given: the runner project and its source tree
    repository_root = _root()
    project = ElementTree.parse(repository_root / _RUNNER_PROJECT)

    # When: project references and host source files are enumerated
    references = sorted(
        reference.attrib["Include"] for reference in project.findall(".//ProjectReference")
    )
    runner_root = repository_root / _RUNNER_PROJECT.parent
    source_files = sorted(
        path.relative_to(runner_root).as_posix()
        for path in runner_root.rglob("*.cs")
        if path.is_file() and not path.is_symlink()
    )

    # Then: the runner remains a single-file wrapper over the educational library
    assert references == ["../Kamerton.Educational/Kamerton.Educational.csproj"]
    assert source_files == ["Program.cs"]


def test_should_reject_multi_engine_layout_when_optimized_registration_is_absent(
    tmp_path: Path,
) -> None:
    # Given: the approved v2 layout paired with the lawful pre-activation engine set
    spec = tmp_path / "spec"
    spec.mkdir()
    (spec / "dotnet-package-layout.json").write_bytes(
        (_root() / "spec/dotnet-package-layout.json").read_bytes()
    )
    write_engine_registry(tmp_path, ("dotnet_educational", "rust_educational"))

    # When: registration-state selection validates the mismatched layout identity
    def operation() -> None:
        validate_dotnet_package_layout(tmp_path)

    # Then: the v1 registry state cannot silently consume the v2 layout
    with pytest.raises(DecisionContractError) as caught:
        operation()
    assert caught.value.rule_id == MUTATION_ID


@pytest.mark.parametrize("case", ["missing", "extra"], ids=["missing", "extra"])
def test_should_reject_path_denominator_when_layout_path_is_missing_or_extra(
    tmp_path: Path, case: str
) -> None:
    # Given: a layout manifest with one facade path removed or added
    source = _root() / "spec/dotnet-package-layout.json"
    document = cast(dict[str, object], json.loads(source.read_bytes()))
    engines = cast(list[dict[str, object]], document["engines"])
    paths = cast(list[dict[str, str]], engines[-1]["facade_paths"])
    if case == "missing":
        paths.pop()
    else:
        paths.append({"facade_id": "extra", "path": "src/dotnet/extra"})
    target = tmp_path / "spec/dotnet-package-layout.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(rfc8785.dumps(cast(Any, document)))
    (target.parent / "engines.json").write_bytes((_root() / "spec/engines.json").read_bytes())
    manual_core_mutations._copy_engine_documents(_root(), tmp_path)

    # When: validation is prepared for the mutated path denominator
    def operation() -> None:
        validate_dotnet_package_layout(tmp_path)

    # Then: layout validation rejects the denominator mutation
    with pytest.raises(DecisionContractError) as caught:
        operation()
    assert caught.value.rule_id == MUTATION_ID


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("duplicate-id", id="duplicate-id"),
        pytest.param("unsupported-kind", id="unsupported-kind"),
        pytest.param("missing-path", id="missing-path"),
    ),
)
def test_should_reject_invalid_auxiliary_project_when_dotnet_layout_is_validated(
    fault: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an auxiliary tool declared alongside the real engine projects.
    document = cast(
        dict[str, object], json.loads((_root() / "spec/dotnet-package-layout.json").read_bytes())
    )
    tool = {
        "id": "tool",
        "kind": "auxiliary",
        "path": "src/dotnet/Example.Tool/Example.Tool.csproj",
        "namespace": "Example.Tool",
        "owner": "test:dotnet_optimized",
        "coverage_exempt_reason": "Synthetic tool for layout validation",
    }
    document["auxiliary_projects"] = [tool]
    if fault == "duplicate-id":
        tool["id"] = "optimized"
    elif fault == "unsupported-kind":
        tool["kind"] = "production"
    else:
        assert not (_root() / tool["path"]).exists()
        monkeypatch.setattr(dotnet_design, "load_canonical_object", lambda _path: (document, ""))

    # When: validating the layout document or filesystem paths.
    # Then: every auxiliary-project defect fails closed under the layout contract rule.
    with pytest.raises(DecisionContractError) as caught:
        if fault == "missing-path":
            validate_dotnet_package_layout(_root())
        else:
            validate_dotnet_layout_document(document, True)
    assert caught.value.rule_id == MUTATION_ID

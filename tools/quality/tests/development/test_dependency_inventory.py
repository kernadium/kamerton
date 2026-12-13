"""BDD controls for lock and license-obligation completeness."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from kamerton_quality.dependencies.dependency_inventory import (
    DependencyInventoryError,
    check_dependency_document,
    parse_pylock,
    parse_requirements_lock,
    render_dependency_markdown,
    verify_dependency_inventory,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE_COUNT = 39
_RUNTIME_COUNT = 3
_ACTION_COUNT = 6
_DELETE = object()
_PACKAGE = ("packages", 0)
_PACKAGE_NOTICE_PATH = (*_PACKAGE, "obligations", "notice")
_METADATA_PATH = (*_PACKAGE, "license_evidence", "metadata")
_PACKAGE_LICENSE_FILES_PATH = (*_PACKAGE, "license_evidence", "license_files")
_DOTNET_PIN = ("runtimes", 1, "pin_evidence", "locator")
_ACTION = ("ci_actions", 0)
_ACTION_LICENSE_PATH = (*_ACTION, "license_evidence", "locator")
_EXAMPLE_URL = "https://example.invalid"
_REDISTRIBUTION_CASE = (("redistribution_model",), "unsupported", "DEP006")
_PYTHON_RUNTIME_CASE = (("runtimes", 0, "name"), "OtherPython", "DEP011")
_ACTION_REVIEW_CASE = ((*_ACTION, "review_status"), "unreviewed", "DEP006")
_ACTION_SOURCE_CASE = ((*_ACTION, "source_url"), _EXAMPLE_URL, "DEP006")
_ACTION_LICENSE_CASE = (_ACTION_LICENSE_PATH, _EXAMPLE_URL, "DEP006")
_ACTION_NAME_CASE = ((*_ACTION, "name"), "actions/other", "DEP008")
_ACTION_SHA = ((*_ACTION, "sha"), "0" * 40, "DEP008")
_TOOL = ("dotnet_tools", 0)


def _copy_inventory(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    shutil.copytree(_REPOSITORY_ROOT / ".github/workflows", root / ".github/workflows")
    for relative in (
        ".config/dotnet-tools.json",
        ".python-version",
        "tools/quality/dependency-obligations.md",
        "global.json",
        "pylock.toml",
        "requirements/quality.lock.txt",
        "spec/dependency-obligations.json",
    ):
        source = _REPOSITORY_ROOT / relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    shutil.copytree(_REPOSITORY_ROOT / "spec/licences", root / "spec/licences")
    source_site = _REPOSITORY_ROOT / ".venv/lib/python3.14/site-packages"
    destination_site = root / ".venv/lib/python3.14/site-packages"
    destination_site.mkdir(parents=True)
    for distribution in source_site.glob("*.dist-info"):
        shutil.copytree(distribution, destination_site / distribution.name)
    return root


def _mutate_nested(document: dict[str, object], path: tuple[str | int, ...], value: object) -> None:
    current: object = document
    for part in path[:-1]:
        if isinstance(part, str):
            assert isinstance(current, dict)
            current = current[part]
        else:
            assert isinstance(current, list)
            current = current[part]
    leaf = path[-1]
    if isinstance(leaf, str):
        assert isinstance(current, dict)
        if value is _DELETE:
            del current[leaf]
        else:
            current[leaf] = value
    else:
        assert isinstance(current, list)
        current[leaf] = value


def _write_registry_drift(
    root: Path,
    path: tuple[str | int, ...],
    value: object,
) -> None:
    registry = root / "spec/dependency-obligations.json"
    document = json.loads(registry.read_text(encoding="utf-8"))
    _mutate_nested(document, path, value)
    registry.write_text(json.dumps(document), encoding="utf-8")


def test_should_reconcile_all_thirty_two_artifacts_when_inventory_is_checked() -> None:
    # Given: the approved repository dependency inventory and expected package count
    expected_count = _PACKAGE_COUNT

    # When: the complete dependency inventory is verified
    artifacts = verify_dependency_inventory(_REPOSITORY_ROOT)

    # Then: all thirty-two artifacts are returned in canonical name order
    assert len(artifacts) == expected_count
    assert tuple(item.name for item in artifacts) == tuple(sorted(item.name for item in artifacts))


def test_should_match_both_locks_when_they_are_parsed() -> None:
    # Given: the requirements lock and PEP lock from the repository
    requirements_path = _REPOSITORY_ROOT / "requirements" / "quality.lock.txt"

    # When: both lock formats are parsed
    requirements = parse_requirements_lock(requirements_path)
    pep_lock = parse_pylock(_REPOSITORY_ROOT / "pylock.toml")

    # Then: their ordered package identities match exactly
    assert tuple(item.identity for item in requirements) == tuple(
        item.identity for item in pep_lock
    )


def test_should_bind_percent_encoded_url_when_literal_torch_wheel_is_parsed() -> None:
    # Given: the repository PEP lock containing the direct Torch wheel
    lock_path = _REPOSITORY_ROOT / "pylock.toml"

    # When: the Torch package record is parsed
    torch = next(item for item in parse_pylock(lock_path) if item.name == "torch")

    # Then: its URL and decoded wheel identity preserve the CPU build marker
    assert "%2Bcpu" in str(torch.url)
    assert torch.wheel == "torch-2.15.0+cpu-cp314-cp314-manylinux_2_28_x86_64.whl"


def test_should_match_generated_bytes_when_dependency_document_is_checked() -> None:
    # Given: the checked-in dependency registry and generated Markdown document
    repository_root = _REPOSITORY_ROOT

    # When: generated dependency-document verification is prepared
    def operation() -> None:
        check_dependency_document(repository_root)

    # Then: the checked-in document matches freshly rendered bytes
    operation()


def test_should_render_verified_counts_when_dependency_document_is_rendered() -> None:
    # Given: approved runtime and CI-action counts from the dependency registry
    registry = json.loads(
        (_REPOSITORY_ROOT / "spec" / "dependency-obligations.json").read_text(encoding="utf-8")
    )
    summary = registry["summary"]

    # When: dependency Markdown is rendered from verified evidence
    rendered = render_dependency_markdown(_REPOSITORY_ROOT)

    # Then: the registry and document report the exact approved counts
    assert summary["runtime_count"] == _RUNTIME_COUNT
    assert summary["ci_action_count"] == _ACTION_COUNT
    assert (
        f"{summary['runtime_count']} runtimes; {summary['ci_action_count']} full-SHA CI actions;"
    ) in rendered


def test_should_reject_missing_obligation_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: a copied registry missing one package obligation record
    root = _copy_inventory(tmp_path)
    path = root / "spec" / "dependency-obligations.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["packages"].pop()
    path.write_text(json.dumps(document), encoding="utf-8")

    # When: inventory verification is prepared for the incomplete registry
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the missing locked-package denominator, not installed evidence.
    with pytest.raises(DependencyInventoryError, match="DEP007"):
        operation()


@pytest.mark.parametrize(
    ("removed_field", "removed_value"),
    (
        pytest.param("license_choice", None, id="removed-license-choice"),
        pytest.param("release_authorized", False, id="removed-release-authorized"),
    ),
)
def test_should_reject_removed_approval_fields_when_inventory_is_checked(
    tmp_path: Path, removed_field: str, removed_value: object
) -> None:
    # Given: a copied registry re-introducing a removed license_choice or release_authorized field
    root = _copy_inventory(tmp_path)
    path = root / "spec" / "dependency-obligations.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document[removed_field] = removed_value
    path.write_text(json.dumps(document), encoding="utf-8")

    # When: inventory verification is prepared for the registry with a removed approval field
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the unexpected top-level field with DEP001
    with pytest.raises(DependencyInventoryError, match="DEP001"):
        operation()


def test_should_reject_floating_action_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: a copied workflow whose checkout action uses a floating ref
    root = _copy_inventory(tmp_path)
    workflow = root / ".github" / "workflows" / "quality.yml"
    workflow.write_text(
        workflow.read_text(encoding="utf-8").replace(
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "actions/checkout@main",
        ),
        encoding="utf-8",
    )

    # When: inventory verification is prepared for the mutated workflow
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the unpinned action with DEP008
    with pytest.raises(DependencyInventoryError, match="DEP008"):
        operation()


def test_should_reject_tampered_installed_evidence_when_inventory_is_checked(
    tmp_path: Path,
) -> None:
    # Given: copied installed metadata whose authenticated bytes were altered
    root = _copy_inventory(tmp_path)
    metadata = root / ".venv/lib/python3.14/site-packages/ast_serialize-0.13.1.dist-info/METADATA"
    metadata.write_bytes(metadata.read_bytes() + b"drift\n")

    # When: inventory verification is prepared for the tampered installation
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the installed-evidence drift with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()


def test_should_reject_extra_distribution_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: a copied environment containing an unregistered distribution
    root = _copy_inventory(tmp_path)
    extra = root / ".venv/lib/python3.14/site-packages/unbound-1.0.dist-info"
    extra.mkdir()

    # When: inventory verification is prepared for the expanded denominator
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the extra distribution with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()


def test_should_reject_tampered_retained_license_when_inventory_is_checked(
    tmp_path: Path,
) -> None:
    # Given: copied retained action-license evidence whose retained text file was altered
    root = _copy_inventory(tmp_path)
    document = json.loads((root / "spec/dependency-obligations.json").read_text("utf-8"))
    retained = root / document["ci_actions"][0]["license_evidence"]["retained_path"]
    retained.write_bytes(retained.read_bytes() + b"A")

    # When: inventory verification is prepared for the tampered retained evidence
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the retained-license drift with DEP010
    with pytest.raises(DependencyInventoryError, match="DEP010"):
        operation()


@pytest.mark.parametrize(
    ("serialized", "rule"),
    [
        ("floating\n", "DEP002"),
        ("# no packages\n", "DEP004"),
    ],
    ids=["unparsed-entry", "empty-denominator"],
)
def test_should_reject_invalid_requirements_when_lock_is_parsed(
    tmp_path: Path, serialized: str, rule: str
) -> None:
    # Given: a requirements lock with an unparsed entry or empty denominator
    lock = tmp_path / "requirements.txt"
    lock.write_text(serialized, encoding="utf-8")

    # When: requirements-lock parsing is prepared for the invalid content
    def operation() -> object:
        return parse_requirements_lock(lock)

    # Then: parsing reports the applicable exact-lock rule
    with pytest.raises(DependencyInventoryError, match=rule):
        operation()


@pytest.mark.parametrize(
    "mutation",
    ["unknown-field", "packages-shape", "package-fields", "digest", "wheel-url", "empty"],
    ids=["unknown-field", "packages-shape", "package-fields", "digest", "wheel-url", "empty"],
)
def test_should_reject_invalid_pep_lock_when_lock_is_parsed(tmp_path: Path, mutation: str) -> None:
    # Given: a PEP lock with the selected structural or identity mutation
    source = _REPOSITORY_ROOT / "pylock.toml"
    serialized = source.read_text(encoding="utf-8")
    if mutation == "unknown-field":
        serialized = f"unknown = true\n{serialized}"
    elif mutation == "packages-shape":
        serialized = (
            'lock-version = "1.0"\nrequires-python = "==3.14.7"\n'
            'platform = "linux_x86_64"\npackages = "invalid"\n'
        )
    elif mutation == "package-fields":
        serialized = serialized.replace('name = "ast-serialize"\n', "", 1)
    elif mutation == "digest":
        serialized = serialized.replace(
            "9f99786e0d62082a5b121b3437f3167562133711df22128de1e9886f57f0b226",
            "invalid",
            1,
        )
    elif mutation == "wheel-url":
        serialized = serialized.replace("ast_serialize-0.13.1-cp39-abi3", "changed", 1)
    else:
        serialized = (
            'lock-version = "1.0"\nrequires-python = "==3.14.7"\n'
            'platform = "linux_x86_64"\npackages = []\n'
        )
    lock = tmp_path / "pylock.toml"
    lock.write_text(serialized, encoding="utf-8")

    # When: PEP-lock parsing is prepared for the mutated document
    def operation() -> object:
        return parse_pylock(lock)

    # Then: parsing rejects the invalid lock with DEP003 or DEP004
    with pytest.raises(DependencyInventoryError, match=r"DEP00[34]"):
        operation()


def test_should_reject_lock_projection_drift_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: copied locks whose requirements projection has a version drift
    root = _copy_inventory(tmp_path)
    requirements = root / "requirements/quality.lock.txt"
    requirements.write_text(
        requirements.read_text(encoding="utf-8").replace(
            "ast-serialize==0.13.1", "ast-serialize==0.13.2", 1
        ),
        encoding="utf-8",
    )

    # When: inventory verification is prepared for the divergent locks
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects lock-projection drift with DEP005
    with pytest.raises(DependencyInventoryError, match="DEP005"):
        operation()


def test_should_reject_duplicate_registry_key_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: a copied dependency registry containing a duplicate revision key
    root = _copy_inventory(tmp_path)
    path = root / "spec/dependency-obligations.json"
    serialized = path.read_text(encoding="utf-8")
    serialized = serialized.replace('  "revision": 1,', '  "revision": 1,\n  "revision": 1,', 1)
    path.write_text(serialized, encoding="utf-8")

    # When: inventory verification is prepared for the duplicate-key JSON
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the duplicate registry key with DEP001
    with pytest.raises(DependencyInventoryError, match="DEP001"):
        operation()


@pytest.mark.parametrize(
    ("path", "value", "rule"),
    [
        pytest.param(*_REDISTRIBUTION_CASE, id="path0-unsupported-DEP006"),
        pytest.param(("packages",), {}, "DEP007", id="path1-value1-DEP007"),
        pytest.param(("summary", "package_count"), 24, "DEP007", id="path2-24-DEP007"),
        pytest.param((*_PACKAGE, "scope"), _DELETE, "DEP001", id="path3-value3-DEP001"),
        pytest.param((*_PACKAGE, "artifact"), "wrong.whl", "DEP007", id="path4-wrong.whl-DEP007"),
        pytest.param((*_PACKAGE, "redistributed"), True, "DEP006", id="path5-True-DEP006"),
        pytest.param(_PACKAGE_NOTICE_PATH, _DELETE, "DEP006", id="path6-value6-DEP006"),
        pytest.param(_PACKAGE_NOTICE_PATH, "", "DEP006", id="path7--DEP006"),
        pytest.param((*_METADATA_PATH, "extra"), True, "DEP006", id="path8-True-DEP006"),
        pytest.param((*_METADATA_PATH, "byte_count"), 0, "DEP006", id="path9-0-DEP006"),
        pytest.param((*_METADATA_PATH, "sha256"), "bad", "DEP006", id="path10-bad-DEP006"),
        pytest.param((*_METADATA_PATH, "retrieved_utc"), "bad", "DEP006", id="path11-bad-DEP006"),
        pytest.param(_PACKAGE_LICENSE_FILES_PATH, [], "DEP006", id="path12-value12-DEP006"),
        pytest.param(("runtimes",), [], "DEP011", id="path13-value13-DEP011"),
        pytest.param(*_PYTHON_RUNTIME_CASE, id="path14-OtherPython-DEP011"),
        pytest.param(("runtimes", 1, "version"), "11.0.101", "DEP011", id="path15-11.0.101-DEP011"),
        pytest.param(_DOTNET_PIN, "../global.json", "DEP011", id="path16-../global.json-DEP011"),
        pytest.param(("runtimes", 2, "package_binding"), {}, "DEP011", id="path17-value17-DEP011"),
        pytest.param(("ci_actions",), [], "DEP008", id="path18-value18-DEP008"),
        pytest.param((*_ACTION, "scope"), _DELETE, "DEP006", id="path19-value19-DEP006"),
        pytest.param((*_ACTION, "direct"), 1, "DEP006", id="path20-1-DEP006"),
        pytest.param((*_ACTION, "redistributed"), True, "DEP006", id="path21-True-DEP006"),
        pytest.param(*_ACTION_REVIEW_CASE, id="path22-unreviewed-DEP006"),
        pytest.param((*_ACTION, "scope"), "runtime", "DEP006", id="path23-runtime-DEP006"),
        pytest.param((*_ACTION, "spdx"), "Apache-2.0", "DEP006", id="path24-Apache-2.0-DEP006"),
        pytest.param(*_ACTION_SOURCE_CASE, id="path25-https://example.invalid-DEP006"),
        pytest.param(*_ACTION_LICENSE_CASE, id="path26-https://example.invalid-DEP006"),
        pytest.param(*_ACTION_NAME_CASE, id="path27-actions/other-DEP008"),
        pytest.param(*_ACTION_SHA, id="path28-0000000000000000000000000000000000000000-DEP008"),
        pytest.param(("dotnet_tools",), [], "DEP012", id="path29-value29-DEP012"),
        pytest.param((*_TOOL, "version"), "1.5.0", "DEP012", id="path30-1.5.0-DEP012"),
        pytest.param((*_TOOL, "sha256"), "bad", "DEP012", id="path31-bad-DEP012"),
        pytest.param((*_TOOL, "byte_count"), 0, "DEP012", id="path32-0-DEP012"),
        pytest.param(
            (*_TOOL, "review_status"), "unreviewed", "DEP006", id="path33-unreviewed-DEP006"
        ),
        pytest.param((*_TOOL, "obligations", "notice"), "", "DEP006", id="path34--DEP006"),
    ],
)
def test_should_reject_registry_drift_when_obligations_change_without_a_projection_pin(
    tmp_path: Path,
    path: tuple[str | int, ...],
    value: object,
    rule: str,
) -> None:
    # Given: one actual package, license, runtime or CI-action obligation is changed.
    root = _copy_inventory(tmp_path)
    _write_registry_drift(root, path, value)

    # When: verification reads the ordinary registry, without any projection byte pin.
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification still reports the mutation's governing dependency rule
    with pytest.raises(DependencyInventoryError, match=rule):
        operation()


def test_should_reject_an_unreviewed_tool_version_when_the_tool_manifest_pins_it(
    tmp_path: Path,
) -> None:
    # Given: a copied repository whose tool manifest pins a CSharpier version with no record
    root = _copy_inventory(tmp_path)
    manifest = root / ".config/dotnet-tools.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["tools"]["csharpier"]["version"] = "1.5.0"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    # When: inventory verification is prepared for the unreviewed pin
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects the pin with DEP012, naming the manifest
    with pytest.raises(
        DependencyInventoryError, match=r"DEP012 .*dotnet-tools.json pins csharpier"
    ):
        operation()


def test_should_reject_runtime_pin_drift_when_inventory_is_checked(tmp_path: Path) -> None:
    # Given: a copied repository whose Python runtime pin has drifted
    root = _copy_inventory(tmp_path)
    (root / ".python-version").write_text("3.14.5\n")

    # When: inventory verification is prepared for the stale runtime pin
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: verification rejects runtime-pin drift with DEP011
    with pytest.raises(DependencyInventoryError, match="DEP011"):
        operation()


@pytest.mark.parametrize(
    ("extra", "passes"),
    (
        pytest.param("", True, id="split-over-two-files"),
        pytest.param("      - uses: unregistered/action@" + "a" * 40 + "\n", False, id="unlisted"),
    ),
)
def test_should_reconcile_actions_across_workflow_files_when_inventory_is_checked(
    tmp_path: Path, extra: str, passes: bool
) -> None:
    # Given: the copied inventory with one reviewed action moved into a second workflow file,
    # which may also use an unlisted action
    root = _copy_inventory(tmp_path)
    workflow = root / ".github/workflows/quality.yml"
    source = workflow.read_text(encoding="utf-8")
    moved = next(line for line in source.splitlines() if "uses: actions/setup-dotnet@" in line)
    workflow.write_text(source.replace(moved, "      - run: true"), encoding="utf-8")
    second = f"jobs:\n  extra:\n    steps:\n{moved} # v4\n{extra}"
    (root / ".github/workflows/extra-check.yml").write_text(second, encoding="utf-8")

    # When: inventory verification reads every workflow file
    def operation() -> object:
        return verify_dependency_inventory(root)

    # Then: the reviewed actions reconcile across both files, and an unlisted one is refused
    if passes:
        operation()
    else:
        with pytest.raises(DependencyInventoryError, match="DEP008"):
            operation()

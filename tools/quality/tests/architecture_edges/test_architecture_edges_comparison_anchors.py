"""Controls for non-engine comparison_anchors declarations in Python package layouts."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    PYTHON_ENGINE_ROOT,
    fixture_engine_row,
    write_known_good_fixture,
)
from kamerton_quality.architecture_edges.architecture_edges_model import ArchitectureEdgeError
from kamerton_quality.package_layouts.python_comparison_anchors import (
    validate_python_comparison_anchors,
)


def _pytorch_anchor() -> dict[str, object]:
    return {
        "anchor_id": "python_pytorch",
        "package": {
            "distribution_name": "kamerton-pytorch",
            "import_package": "kamerton_pytorch",
            "owner": "comparison_anchor:python_pytorch",
            "production_root": "src/python/pytorch/src/kamerton_pytorch",
            "requires_python": ">=3.14,<3.15",
            "test_root": "src/python/pytorch/tests",
        },
    }


def _fixture_with_anchor(tmp_path: Path) -> Path:
    source_root = Path(__file__).resolve().parents[4]
    root = write_known_good_fixture(source_root, tmp_path / "fixture")
    layout_path = root / "spec/python-package-layout.json"
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    layout["comparison_anchors"] = [_pytorch_anchor()]
    layout["consumed_inputs"] = {
        "python_pytorch": {
            "version_keys": {
                "file_format_versions": ["configuration", "tensorpack"],
                "protocol_versions": ["engine"],
                "spec_versions": ["graph", "parameter_roles"],
            },
            "versions_path": "spec/assets/consumed-versions.json",
        }
    }
    layout_path.write_text(json.dumps(layout, sort_keys=True), encoding="utf-8")
    anchor_init = root / "src/python/pytorch/src/kamerton_pytorch/__init__.py"
    anchor_init.parent.mkdir(parents=True, exist_ok=True)
    anchor_init.write_text('"""Comparison anchor fixture."""\n', encoding="utf-8")
    return root


def test_should_accept_comparison_anchor_without_engine_unit_when_layout_declares_it(
    tmp_path: Path,
) -> None:
    # Given: a known-good architecture fixture with a valid python_pytorch comparison anchor.
    root = _fixture_with_anchor(tmp_path)
    # When: architecture edge checks run against the layout.
    result = check_architecture_edges(root)
    # Then: the layout passes, no UnitAudit is emitted for the anchor, and engines cannot import it.
    assert result.status == "passed", result.findings
    assert "python_pytorch" not in {unit.unit_id for unit in result.units}
    assert "python_pytorch" not in {unit.engine_id for unit in result.units}
    violator = root / PYTHON_ENGINE_ROOT / "runner/anchor_import.py"
    violator.write_text("import kamerton_pytorch\n", encoding="utf-8")
    blocked = check_architecture_edges(root)
    assert blocked.status == "failed"
    assert any(
        finding.rule_id == "ARCH_EDGE_ENGINE_IMPORT"
        and finding.path == violator.relative_to(root).as_posix()
        for finding in blocked.findings
    )


def _apply_collision_mutation(root: Path, layout: dict[str, object], collision: str) -> None:
    anchors = cast(list[dict[str, object]], layout["comparison_anchors"])
    engines = cast(list[dict[str, object]], layout["engines"])
    anchor_pkg = cast(dict[str, object], anchors[0]["package"])
    engine_pkg = cast(dict[str, object], engines[0]["package"])
    if collision == "fake-engine-id":
        fake = copy.deepcopy(engines[0])
        fake["engine_id"] = "python_pytorch"
        fake_pkg = cast(dict[str, object], fake["package"])
        fake_pkg["import_package"] = "kamerton_fake_pytorch"
        fake_pkg["production_root"] = "src/python/fake_pytorch/src/kamerton_fake_pytorch"
        engines.append(fake)
        return
    if collision == "registered-engine-id":
        engines_path = root / "spec/engines.json"
        engines_doc = json.loads(engines_path.read_text(encoding="utf-8"))
        engines_doc["engines"].append(fixture_engine_row("python_pytorch"))
        engines_doc["engines"].sort(key=lambda row: row["engine_id"])
        engines_path.write_text(json.dumps(engines_doc, sort_keys=True), encoding="utf-8")
        return
    if collision in ("shared-numeric-root", "shared-numeric-import"):
        layout["shared_numeric_family_designation"] = {
            "import_package": (
                "kamerton_python_shared"
                if collision == "shared-numeric-root"
                else "kamerton_pytorch"
            ),
            "shared_root": (
                "src/python/pytorch/src/kamerton_pytorch"
                if collision == "shared-numeric-root"
                else "src/python/shared/src/kamerton_python_shared"
            ),
        }
        return
    _apply_package_collision(anchor_pkg, engine_pkg, collision)


def _apply_package_collision(
    anchor_pkg: dict[str, object],
    engine_pkg: dict[str, object],
    collision: str,
) -> None:
    if collision == "engine-import-package":
        anchor_pkg["import_package"] = engine_pkg["import_package"]
    elif collision == "engine-production-root":
        anchor_pkg["production_root"] = engine_pkg["production_root"]
    elif collision == "engine-nested-root":
        anchor_pkg["production_root"] = f"{engine_pkg['production_root']}/nested"
    elif collision == "engine-distribution-name":
        engine_pkg["distribution_name"] = "kamerton-pytorch"
    elif collision == "engine-distribution-pep503-underscore":
        engine_pkg["distribution_name"] = "kamerton-jax"
        anchor_pkg["distribution_name"] = "kamerton_jax"
    else:
        engine_pkg["distribution_name"] = "kamerton-jax"
        anchor_pkg["distribution_name"] = "Kamerton..JAX"


@pytest.mark.parametrize(
    "collision",
    (
        pytest.param("fake-engine-id", id="fake-engine-id-collision"),
        pytest.param("registered-engine-id", id="registered-engine-id-collision"),
        pytest.param("engine-import-package", id="engine-import-package-collision"),
        pytest.param("engine-production-root", id="engine-production-root-collision"),
        pytest.param("engine-nested-root", id="engine-nested-root-collision"),
        pytest.param("engine-distribution-name", id="engine-distribution-name-collision"),
        pytest.param(
            "engine-distribution-pep503-underscore",
            id="engine-distribution-pep503-underscore-collision",
        ),
        pytest.param(
            "engine-distribution-pep503-case-dots",
            id="engine-distribution-pep503-case-dots-collision",
        ),
        pytest.param("shared-numeric-root", id="shared-numeric-root-collision"),
        pytest.param("shared-numeric-import", id="shared-numeric-import-collision"),
    ),
)
def test_should_reject_comparison_anchor_when_colliding_with_engine_or_shared_family(
    tmp_path: Path, collision: str
) -> None:
    # Given: a known-good fixture whose comparison anchor collides with an engine or shared family.
    root = _fixture_with_anchor(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = cast(dict[str, object], json.loads(layout_path.read_text(encoding="utf-8")))
    _apply_collision_mutation(root, layout, collision)
    layout_path.write_text(json.dumps(layout, sort_keys=True), encoding="utf-8")
    # When: check_architecture_edges validates the Python package layout.
    # Then: every engine or shared-family collision fails closed with ArchitectureEdgeError.
    with pytest.raises(ArchitectureEdgeError, match="comparison anchor"):
        check_architecture_edges(root)


def _other_anchor(**package_overrides: str) -> dict[str, object]:
    anchor_id = package_overrides.pop("anchor_id", "python_other")
    package: dict[str, object] = {
        "distribution_name": "kamerton-other",
        "import_package": "kamerton_other",
        "owner": f"comparison_anchor:{anchor_id}",
        "production_root": "src/python/other/src/kamerton_other",
        "requires_python": ">=3.14,<3.15",
        "test_root": "src/python/other/tests",
        **package_overrides,
    }
    return {"anchor_id": anchor_id, "package": package}


def _mutated_anchor_document(mutation: str) -> dict[str, object]:
    document: dict[str, object] = {
        "schema": "kamerton.python-package-layout/v1",
        "engines": [],
        "comparison_anchors": [_pytorch_anchor()],
    }
    if mutation == "non-list-anchors":
        document["comparison_anchors"] = {"not": "a list"}
        return document
    anchors = cast(list[dict[str, object]], document["comparison_anchors"])
    package = cast(dict[str, object], anchors[0]["package"])
    package_updates: dict[str, tuple[str, str]] = {
        "wrong-owner-engine": ("owner", "engine:python_pytorch"),
        "wrong-owner-shared": ("owner", "shared"),
        "wrong-owner-other-anchor": ("owner", "comparison_anchor:other_anchor"),
        "canonical-distribution-pep503": ("distribution_name", "Kamerton_Canonical"),
        "non-python-root": ("production_root", "src/rust/pytorch/src"),
        "traversal-root": ("production_root", "src/python/../escape"),
        "prod-test-overlap": ("test_root", "src/python/pytorch/src/kamerton_pytorch/tests"),
        "extra-field": ("unexpected", "value"),
    }
    if mutation in package_updates:
        key, value = package_updates[mutation]
        package[key] = value
        return document
    duplicate_overrides: dict[str, dict[str, str]] = {
        "duplicate-anchor-id": {"anchor_id": "python_pytorch"},
        "duplicate-import-package": {"import_package": "kamerton_pytorch"},
        "duplicate-distribution-name": {"distribution_name": "kamerton-pytorch"},
        "duplicate-distribution-pep503": {"distribution_name": "Kamerton_PyTorch"},
        "overlapping-anchor-roots": {
            "production_root": "src/python/pytorch/src/kamerton_pytorch/sub"
        },
    }
    anchors.append(_other_anchor(**duplicate_overrides[mutation]))
    return document


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("wrong-owner-engine", id="wrong-owner-engine"),
        pytest.param("wrong-owner-shared", id="wrong-owner-shared"),
        pytest.param("wrong-owner-other-anchor", id="wrong-owner-other-anchor"),
        pytest.param("canonical-distribution-pep503", id="canonical-distribution-pep503"),
        pytest.param("duplicate-anchor-id", id="duplicate-anchor-id"),
        pytest.param("duplicate-import-package", id="duplicate-import-package"),
        pytest.param("duplicate-distribution-name", id="duplicate-distribution-name"),
        pytest.param("duplicate-distribution-pep503", id="duplicate-distribution-pep503"),
        pytest.param("overlapping-anchor-roots", id="overlapping-anchor-roots"),
        pytest.param("non-python-root", id="non-python-production-root"),
        pytest.param("traversal-root", id="traversal-production-root"),
        pytest.param("prod-test-overlap", id="prod-test-root-overlap"),
        pytest.param("extra-field", id="extra-package-field"),
        pytest.param("non-list-anchors", id="non-list-anchors"),
    ),
)
def test_should_reject_malformed_comparison_anchor_when_owner_shape_or_paths_are_invalid(
    mutation: str,
) -> None:
    # Given: a minimal Python layout document with one malformed comparison_anchors mutation.
    document = _mutated_anchor_document(mutation)
    # When: validate_python_comparison_anchors validates the document.
    # Then: every malformed shape, owner, duplicate, or unsafe root raises ArchitectureEdgeError.
    with pytest.raises(ArchitectureEdgeError):
        validate_python_comparison_anchors(document)


def _with_jax_engine(layout: dict[str, object]) -> None:
    engines = cast(list[dict[str, object]], layout["engines"])
    jax = json.loads(json.dumps(engines[0]).replace("triton", "jax"))
    jax["engine_id"] = "python_jax"
    engines.append(jax)


@pytest.mark.parametrize(
    ("production_root", "test_root"),
    (
        pytest.param(
            "src/python/jax/src/kamerton_pytorch",
            "src/python/pytorch/tests",
            id="sibling-prod-in-jax-split-tests",
        ),
        pytest.param(
            "src/python/jax/src/kamerton_pytorch",
            "src/python/jax/pytorch_tests",
            id="sibling-prod-and-tests-in-jax",
        ),
        pytest.param(
            "src/python/shared/src/kamerton_pytorch",
            "src/python/shared/tests",
            id="anchor-inside-shared-folder",
        ),
        pytest.param(
            "src/python/pytorch/src/kamerton_pytorch",
            "src/python/jax/pytorch_tests",
            id="tests-alone-in-jax-folder",
        ),
    ),
)
def test_should_refuse_foreign_or_split_anchor_folder_when_architecture_edges_run(
    tmp_path: Path,
    production_root: str,
    test_root: str,
) -> None:
    # Given: a layout declaring python_jax plus an anchor whose roots enter jax or shared folders.
    root = _fixture_with_anchor(tmp_path)
    layout_path = root / "spec/python-package-layout.json"
    layout = cast(dict[str, object], json.loads(layout_path.read_text(encoding="utf-8")))
    _with_jax_engine(layout)
    anchors = cast(list[dict[str, object]], layout["comparison_anchors"])
    anchor_pkg = cast(dict[str, object], anchors[0]["package"])
    anchor_pkg["production_root"] = production_root
    anchor_pkg["test_root"] = test_root
    layout_path.write_text(json.dumps(layout, sort_keys=True), encoding="utf-8")
    # When: architecture edge validation inspects the Python package layout.
    # Then: foreign or split src/python/<name> anchor folders fail closed.
    with pytest.raises(ArchitectureEdgeError, match="comparison anchor"):
        check_architecture_edges(root)


def test_should_refuse_import_package_alias_bypass_when_engine_imports_anchor(
    tmp_path: Path,
) -> None:
    # Given: a fixture where an engine imports kamerton_pytorch and fails ARCH_EDGE_ENGINE_IMPORT.
    root = _fixture_with_anchor(tmp_path)
    violator = root / PYTHON_ENGINE_ROOT / "runner/anchor_import.py"
    violator.write_text("import kamerton_pytorch\n", encoding="utf-8")
    blocked = check_architecture_edges(root)
    assert blocked.status == "failed"
    assert any(
        finding.rule_id == "ARCH_EDGE_ENGINE_IMPORT"
        and finding.path == violator.relative_to(root).as_posix()
        for finding in blocked.findings
    )
    # When: only the anchor's declared import_package is renamed to reported_alias.
    layout_path = root / "spec/python-package-layout.json"
    layout = cast(dict[str, object], json.loads(layout_path.read_text(encoding="utf-8")))
    anchors = cast(list[dict[str, object]], layout["comparison_anchors"])
    anchor_pkg = cast(dict[str, object], anchors[0]["package"])
    anchor_pkg["import_package"] = "reported_alias"
    layout_path.write_text(json.dumps(layout, sort_keys=True), encoding="utf-8")
    # Then: the unchanged planted engine import cannot bypass architecture validation.
    with pytest.raises(ArchitectureEdgeError, match="production_root"):
        check_architecture_edges(root)

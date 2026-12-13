"""Controls for comparison_anchor:<anchor_id> entries in source ownership and coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_components, coverage_source
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipError,
    load_declared_source_ownership,
    load_source_ownership,
    owner_for_path,
)

from tools.quality.tests.source_organization.source_budget_test_support import write_owner_registry


def _shared_entries() -> list[dict[str, str]]:
    return [
        {"owner": "shared", "path": "tools/quality/src/kamerton_quality"},
        {"owner": "shared", "path": "tools/test-harness/src/kamerton_benchmark"},
        {"owner": "shared", "path": "tools/test-harness/src/kamerton_smoke"},
    ]


def _write_python_layout(
    layout_path: Path,
    *,
    anchors: list[dict[str, object]],
    engines: list[dict[str, object]] | None = None,
) -> None:
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "schema": "kamerton.python-package-layout/v1",
        "engines": engines or [],
        "comparison_anchors": anchors,
    }
    layout_path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")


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


def test_should_load_comparison_anchor_owner_when_declared_in_python_layout(
    tmp_path: Path,
) -> None:
    # Given: a source-ownership registry with comparison_anchor:python_pytorch and sibling layout.
    registry = tmp_path / "spec/source-ownership.json"
    _write_python_layout(tmp_path / "spec/python-package-layout.json", anchors=[_pytorch_anchor()])
    entries = sorted(
        [
            *_shared_entries(),
            {
                "owner": "comparison_anchor:python_pytorch",
                "path": "src/python/pytorch/src/kamerton_pytorch",
            },
        ],
        key=lambda row: row["path"],
    )
    write_owner_registry(registry, entries)
    # When: source ownership is loaded and queried for an anchor source file.
    loaded = load_source_ownership(registry)
    source_path = "src/python/pytorch/src/kamerton_pytorch/model.py"
    resolved = owner_for_path(source_path, loaded)
    component = coverage_components.component_for_source(tmp_path, source_path, resolved)
    census_item = coverage_source.CensusFile(source_path, 10, "a" * 64, resolved)
    projected = coverage_source.project_owned_files(
        [(census_item, coverage_source.CoverageCounts(4, 4, 0, 0))],
        ("python_triton",),
        lambda bad: AssertionError(f"unexpected unknown owner: {bad}"),
    )
    # Then: the anchor resolves cleanly without being miscounted as an engine or shared component.
    assert resolved == "comparison_anchor:python_pytorch"
    assert component == "comparison_anchor:python_pytorch"
    assert coverage_source.missing_engine_ids((resolved,), ("python_triton",)) == {"python_triton"}
    assert projected.engine_counts["python_triton"] == coverage_source.CoverageCounts(0, 0, 0, 0)
    assert projected.files[0]["owner"] == "comparison_anchor:python_pytorch"


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    (
        pytest.param("missing-layout", "OWN104", id="missing-python-layout"),
        pytest.param("symlink-layout", "OWN104", id="symlink-python-layout"),
        pytest.param("undeclared-anchor", "OWN102", id="undeclared-anchor-id"),
        pytest.param("empty-anchor", "OWN102", id="empty-anchor-id"),
        pytest.param("mismatched-path", "OWN104", id="mismatched-production-root"),
        pytest.param("engine-id-collision", "OWN104", id="engine-id-collision"),
        pytest.param("invalid-layout-anchor", "OWN104", id="invalid-layout-anchor"),
    ),
)
def test_should_reject_comparison_anchor_owner_when_layout_or_binding_is_invalid(
    tmp_path: Path, mutation: str, expected_code: str
) -> None:
    # Given: a source-ownership registry with one invalid comparison_anchor binding or layout.
    registry = tmp_path / "spec/source-ownership.json"
    layout_path = tmp_path / "spec/python-package-layout.json"
    owner = "comparison_anchor:python_pytorch"
    anchor_path = "src/python/pytorch/src/kamerton_pytorch"
    engine_ids: tuple[str, ...] = ()
    if mutation == "missing-layout":
        pass
    elif mutation == "symlink-layout":
        real = tmp_path / "real-layout.json"
        _write_python_layout(real, anchors=[_pytorch_anchor()])
        layout_path.parent.mkdir(parents=True, exist_ok=True)
        layout_path.symlink_to(real)
    elif mutation == "undeclared-anchor":
        _write_python_layout(layout_path, anchors=[])
    elif mutation == "empty-anchor":
        _write_python_layout(layout_path, anchors=[_pytorch_anchor()])
        owner = "comparison_anchor:"
    elif mutation == "mismatched-path":
        _write_python_layout(layout_path, anchors=[_pytorch_anchor()])
        anchor_path = "src/python/pytorch/src/wrong_root"
    elif mutation == "engine-id-collision":
        _write_python_layout(layout_path, anchors=[_pytorch_anchor()])
        engine_ids = ("python_pytorch",)
    else:
        bad_anchor = _pytorch_anchor()
        bad_pkg = bad_anchor["package"]
        assert isinstance(bad_pkg, dict)
        bad_pkg["owner"] = "engine:python_pytorch"
        _write_python_layout(layout_path, anchors=[bad_anchor])
    entries = sorted(
        [*_shared_entries(), {"owner": owner, "path": anchor_path}],
        key=lambda row: row["path"],
    )
    write_owner_registry(registry, entries, materialize_sources=False)
    # When: load_source_ownership validates the registry against the sibling Python layout.
    # Then: invalid or contradictory comparison_anchor rows fail closed with OWN102/OWN104.
    with pytest.raises(SourceOwnershipError, match=expected_code):
        load_source_ownership(registry, engine_ids)


@pytest.mark.parametrize(
    "bypass",
    (
        pytest.param("relabelled-shared", id="relabelled-as-shared"),
        pytest.param("relabelled-engine", id="relabelled-as-engine"),
        pytest.param("omitted-anchor", id="omitted-anchor-row"),
        pytest.param("nested-shared", id="nested-shared-owner"),
        pytest.param("nested-engine", id="nested-engine-owner"),
    ),
)
def test_should_reject_anchor_bypass_when_omitted_relabelled_or_nested_owned(
    tmp_path: Path, bypass: str
) -> None:
    # Given: a sibling Python layout declaring python_pytorch and a registry attempting a bypass.
    registry = tmp_path / "spec/source-ownership.json"
    _write_python_layout(tmp_path / "spec/python-package-layout.json", anchors=[_pytorch_anchor()])
    anchor_root = "src/python/pytorch/src/kamerton_pytorch"
    extra_rows: dict[str, list[dict[str, str]]] = {
        "relabelled-shared": [{"owner": "shared", "path": anchor_root}],
        "relabelled-engine": [{"owner": "engine:python_jax", "path": anchor_root}],
        "omitted-anchor": [],
        "nested-shared": [
            {"owner": "comparison_anchor:python_pytorch", "path": anchor_root},
            {"owner": "shared", "path": f"{anchor_root}/sub"},
        ],
        "nested-engine": [
            {"owner": "comparison_anchor:python_pytorch", "path": anchor_root},
            {"owner": "engine:python_jax", "path": f"{anchor_root}/sub"},
        ],
    }
    entries = sorted(
        [*_shared_entries(), *extra_rows[bypass]],
        key=lambda row: row["path"],
    )
    write_owner_registry(registry, entries, materialize_sources=False)
    # When: declared or full source ownership is loaded.
    # Then: omission, relabeling, and nested owner hijacking all fail closed with OWN104.
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_declared_source_ownership(registry, ("python_jax",))
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_source_ownership(registry, ("python_jax",))


@pytest.mark.parametrize(
    "layout_mode",
    (
        pytest.param("absent", id="absent-layout"),
        pytest.param("omitted-key", id="layout-without-comparison-anchors-key"),
        pytest.param("empty-list", id="layout-with-empty-comparison-anchors"),
    ),
)
def test_should_keep_no_anchor_registries_compatible_when_layout_omits_comparison_anchors(
    tmp_path: Path, layout_mode: str
) -> None:
    # Given: a shared-only registry with no comparison anchors declared in any sibling layout.
    registry = tmp_path / "spec/source-ownership.json"
    layout_path = tmp_path / "spec/python-package-layout.json"
    if layout_mode == "empty-list":
        _write_python_layout(layout_path, anchors=[])
    elif layout_mode == "omitted-key":
        layout_path.parent.mkdir(parents=True, exist_ok=True)
        layout_path.write_text(
            json.dumps({"schema": "kamerton.python-package-layout/v1", "engines": []}),
            encoding="utf-8",
        )
    entries = sorted(_shared_entries(), key=lambda row: row["path"])
    write_owner_registry(registry, entries)
    # When: source ownership is loaded with no anchor entries.
    loaded = load_declared_source_ownership(registry)
    # Then: loading succeeds unchanged across absent, omitted-key, and empty-list layouts.
    assert len(loaded) == len(entries)


def _jax_engine() -> dict[str, object]:
    return {
        "engine_id": "python_jax",
        "executable": {"project_path": "src/python/jax/pyproject.toml"},
        "package": {
            "distribution_name": "kamerton-jax",
            "import_package": "kamerton_jax",
            "owner": "engine:python_jax",
            "production_root": "src/python/jax/src/kamerton_jax",
            "requires_python": ">=3.14,<3.15",
            "test_root": "src/python/jax/tests",
        },
    }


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
def test_should_refuse_foreign_or_split_anchor_folder_when_source_ownership_loads(
    tmp_path: Path,
    production_root: str,
    test_root: str,
) -> None:
    # Given: a sibling layout declaring python_jax and an anchor entering jax or shared folders.
    registry = tmp_path / "spec/source-ownership.json"
    anchor = _pytorch_anchor()
    anchor_pkg = anchor["package"]
    assert isinstance(anchor_pkg, dict)
    anchor_pkg["production_root"] = production_root
    anchor_pkg["test_root"] = test_root
    _write_python_layout(
        tmp_path / "spec/python-package-layout.json",
        anchors=[anchor],
        engines=[_jax_engine()],
    )
    entries = sorted(
        [
            *_shared_entries(),
            {"owner": "engine:python_jax", "path": "src/python/jax/src/kamerton_jax"},
            {"owner": "comparison_anchor:python_pytorch", "path": production_root},
        ],
        key=lambda row: row["path"],
    )
    write_owner_registry(registry, entries, materialize_sources=False)
    # When: declared or full source ownership loads against the sibling Python layout.
    # Then: foreign or split src/python/<name> anchor folders fail closed with OWN104.
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_declared_source_ownership(registry, ("python_jax",))
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_source_ownership(registry, ("python_jax",))


def test_should_refuse_import_package_alias_mismatch_when_source_ownership_loads(
    tmp_path: Path,
) -> None:
    # Given: a sibling layout mutating only import_package to reported_alias with unchanged root.
    registry = tmp_path / "spec/source-ownership.json"
    anchor = _pytorch_anchor()
    anchor_pkg = anchor["package"]
    assert isinstance(anchor_pkg, dict)
    anchor_pkg["import_package"] = "reported_alias"
    _write_python_layout(tmp_path / "spec/python-package-layout.json", anchors=[anchor])
    entries = sorted(
        [
            *_shared_entries(),
            {
                "owner": "comparison_anchor:python_pytorch",
                "path": "src/python/pytorch/src/kamerton_pytorch",
            },
        ],
        key=lambda row: row["path"],
    )
    write_owner_registry(registry, entries, materialize_sources=False)
    # When: declared or full source ownership loads against the mutated sibling layout.
    # Then: the mismatched import_package fails closed with OWN104.
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_declared_source_ownership(registry)
    with pytest.raises(SourceOwnershipError, match="OWN104"):
        load_source_ownership(registry)

"""Folder-level Mojo layout ownership preserves all four ARCH-001 invariants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_ADAPTER_BOUNDARY,
    RULE_ENGINE_IMPORT,
    RULE_ENGINE_OPTIM,
    RULE_EXCEPTION_SCOPE,
    RULE_FORBIDDEN,
    RULE_PACKAGE_REFERENCE,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    EdgeFinding,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_mojo import audit_mojo_layout
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput

_ROOT = Path(__file__).resolve().parents[5]
_PACKAGE = "src/mojo/kamerton_mojo"
_FACADES = (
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


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _mojo_fixture_document() -> dict[str, Any]:
    return {
        "schema": "kamerton.mojo-package-layout/v1",
        "layout_root": "src/mojo",
        "native_source_roles": [],
        "shared_packages": [
            {"package_id": "mojo-cryptography", "path": f"{_PACKAGE}/cryptography"}
        ],
        "optimizer_device_import_modules": [
            "kamerton_mojo.optimizer.device_program",
        ],
        "consumed_inputs": {
            "mojo": {
                "formatter_workspace": "src/rust/Cargo.toml",
                "source_folders": sorted(
                    [
                        *(f"{_PACKAGE}/{facade}" for facade in _FACADES),
                        f"{_PACKAGE}/cryptography",
                        "src/mojo/native",
                    ]
                ),
                "static_paths": ["spec/mojo-package-layout.json"],
                "version_keys": {},
                "versions_path": "spec/assets/consumed-versions.json",
            }
        },
        "engines": [
            {
                "engine_id": "mojo",
                "package": {"production_root": _PACKAGE},
                "facade_paths": [
                    {"facade_id": facade, "paths": [f"{_PACKAGE}/{facade}"]} for facade in _FACADES
                ],
                "backend_adapter_paths": [
                    f"{_PACKAGE}/engine/_internal",
                    f"{_PACKAGE}/engine/max_gpu",
                ],
                "backend_adapter_files": [],
                "executable": {"source_path": "src/mojo/kamerton-engine-mojo.mojo"},
            }
        ],
    }


def _mojo_folder_fixture(tmp_path: Path) -> LayoutInput:
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    for facade in _FACADES:
        _write(tmp_path, f"{_PACKAGE}/{facade}/__init__.mojo", "from std.collections import List\n")
    _write(
        tmp_path,
        f"{_PACKAGE}/cryptography/__init__.mojo",
        "from std.collections import List\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/cryptography/sha256.mojo",
        "from std.collections import List\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/engine/max_gpu/max_gpu_launch.mojo",
        "from max.gpu.host import DeviceContext\n"
        "from kamerton_mojo.optimizer.device_program.max_gpu_adamw32 import run_step\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/optimizer/device_program/max_gpu_adamw32.mojo",
        "from max.gpu import barrier\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/optimizer/step.mojo",
        "from std.collections import List\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/__init__.mojo",
        "from kamerton_mojo.runner import main\n",
    )
    _write(
        tmp_path,
        "src/mojo/kamerton-engine-mojo.mojo",
        "from kamerton_mojo.runner import main\n",
    )
    (tmp_path / f"{_PACKAGE}/engine/_internal").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src/mojo/native").mkdir(parents=True, exist_ok=True)
    return LayoutInput(
        tmp_path,
        _mojo_fixture_document(),
        "spec/mojo-package-layout.json",
        frozenset({"mojo"}),
        decision,
        matrix,
    )


def _audit_findings(layout: LayoutInput) -> list[EdgeFinding]:
    findings: list[EdgeFinding] = []
    for unit in audit_mojo_layout(layout):
        findings.extend(unit.findings)
        findings.extend(
            hit
            for edge in unit.edges
            if (hit := evaluate_edge(layout.matrix, unit.context, edge)) is not None
        )
    return findings


def test_should_admit_new_unified_modules_when_mojo_folder_ownership_is_enabled(
    tmp_path: Path,
) -> None:
    # Given: folder-level Mojo layout plus brand-new files inside existing declared folders.
    layout = _mojo_folder_fixture(tmp_path)
    _write(
        tmp_path,
        f"{_PACKAGE}/kernels/unified/__init__.mojo",
        '"""Unified Mojo kernels."""\n',
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/kernels/unified/forward_kernels.mojo",
        "from max.algorithm import parallelize\nfrom kamerton_mojo.data_type import __init__\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/engine/max_gpu/unified_dispatch.mojo",
        "from max.gpu.host import DeviceContext\n"
        "from kamerton_mojo.kernels.unified.forward_kernels import forward\n"
        "from kamerton_mojo.optimizer.device_program.unified_adamw import step\n",
    )
    _write(
        tmp_path,
        f"{_PACKAGE}/optimizer/device_program/unified_adamw.mojo",
        "from max.gpu import barrier\n",
    )
    # When: the real Mojo architecture audit evaluates the tree with no spec edits.
    findings = _audit_findings(layout)
    # Then: folder ownership admits all newly added modules cleanly.
    assert findings == []


@pytest.mark.parametrize(
    ("target_file", "planted_import", "expected_rule"),
    (
        pytest.param(
            f"{_PACKAGE}/kernels/unified/bad_cross_engine.mojo",
            "from kamerton_jax.engine import state\n",
            RULE_UNCLASSIFIED,
            id="cross-engine-import",
        ),
        pytest.param(
            f"{_PACKAGE}/engine/bad_edge.mojo",
            "from kamerton_mojo.optimizer.step import apply_step\n",
            RULE_ENGINE_OPTIM,
            id="engine-imports-optimizer",
        ),
        pytest.param(
            f"{_PACKAGE}/kernels/unified/bad_kernel.mojo",
            "from kamerton_mojo.engine import __init__\n",
            RULE_FORBIDDEN,
            id="kernels-imports-engine",
        ),
        pytest.param(
            f"{_PACKAGE}/kernels/unified/bad_host_gpu.mojo",
            "from max.gpu.host import DeviceContext\n",
            RULE_ADAPTER_BOUNDARY,
            id="kernels-imports-max-host",
        ),
        pytest.param(
            f"{_PACKAGE}/engine/max_gpu/bad_adapter.mojo",
            "from kamerton_mojo.optimizer.step import apply_step\n",
            RULE_EXCEPTION_SCOPE,
            id="adapter-imports-host-optimizer",
        ),
    ),
)
def test_should_keep_mojo_cross_engine_and_facade_boundaries_when_folder_ownership_is_enabled(
    tmp_path: Path, target_file: str, planted_import: str, expected_rule: str
) -> None:
    # Given: folder-level Mojo ownership with one planted cross-engine or facade violation.
    layout = _mojo_folder_fixture(tmp_path)
    _write(tmp_path, target_file, planted_import)
    # When: the real Mojo audit evaluates the tree.
    findings = _audit_findings(layout)
    # Then: Invariant 1 (cross-engine and facade/adapter boundaries) rejects the edge.
    assert any(hit.rule_id == expected_rule and hit.path == target_file for hit in findings)


@pytest.mark.parametrize(
    "planted_import",
    (
        pytest.param("from kamerton_canonical import forward\n", id="canonical-package"),
        pytest.param("from canonical_reference.src import graph\n", id="canonical-path"),
        pytest.param("from tests.support import helper\n", id="tests-package"),
    ),
)
def test_should_wall_off_canonical_reference_and_tests_when_mojo_folders_are_audited(
    tmp_path: Path, planted_import: str
) -> None:
    # Given: a Mojo production file inside a declared folder importing canonical reference or tests.
    layout = _mojo_folder_fixture(tmp_path)
    target = f"{_PACKAGE}/kernels/unified/leak.mojo"
    _write(tmp_path, target, planted_import)
    # When: the real Mojo audit evaluates the tree.
    findings = _audit_findings(layout)
    # Then: Invariant 2 (canonical reference stays walled off) rejects the edge.
    assert any(hit.rule_id == RULE_UNCLASSIFIED and hit.path == target for hit in findings)


@pytest.mark.parametrize(
    "target_facade",
    (
        pytest.param("engine", id="shared-imports-engine"),
        pytest.param("runner", id="shared-imports-runner"),
        pytest.param("kernels", id="shared-imports-kernels"),
        pytest.param("optimizer", id="shared-imports-optimizer"),
    ),
)
def test_should_reject_shared_reverse_dependency_when_mojo_folder_ownership_is_enabled(
    tmp_path: Path, target_facade: str
) -> None:
    # Given: shared mojo-cryptography imports a Mojo engine or runner facade in reverse.
    layout = _mojo_folder_fixture(tmp_path)
    shared_file = f"{_PACKAGE}/cryptography/sha256.mojo"
    _write(tmp_path, shared_file, f"from kamerton_mojo.{target_facade} import __init__\n")
    # When: the real Mojo audit evaluates the tree.
    findings = _audit_findings(layout)
    # Then: Invariant 3 (one-way shared direction) fires ARCH_EDGE_ENGINE_IMPORT at path and line.
    assert any(
        hit.rule_id == RULE_ENGINE_IMPORT and hit.path == shared_file and hit.line == 1
        for hit in findings
    )


@pytest.mark.parametrize(
    ("unlisted_path", "expected_rule"),
    (
        pytest.param(
            f"{_PACKAGE}/rogue/hack.mojo", RULE_UNCLASSIFIED, id="undeclared-folder-in-package"
        ),
        pytest.param(f"{_PACKAGE}/stray.mojo", RULE_UNCLASSIFIED, id="top-level-stray-in-package"),
        pytest.param("src/mojo/rogue/hack.mojo", RULE_UNCLASSIFIED, id="outside-package-root"),
        pytest.param(
            f"{_PACKAGE}/tests/x.mojo", RULE_UNCLASSIFIED, id="stray-tests-folder-inside-package"
        ),
        pytest.param(
            "src/mojo/native/rogue.c", RULE_PACKAGE_REFERENCE, id="undeclared-native-unit"
        ),
    ),
)
def test_should_reject_undeclared_mojo_files_when_closed_world_is_audited(
    tmp_path: Path, unlisted_path: str, expected_rule: str
) -> None:
    # Given: folder-level Mojo ownership and one planted file outside declared folders/roles.
    layout = _mojo_folder_fixture(tmp_path)
    _write(tmp_path, unlisted_path, "from std.collections import List\n")
    # When: the real Mojo audit scans the family root.
    findings = _audit_findings(layout)
    # Then: Invariant 4 (closed world) rejects every undeclared file.
    assert any(hit.rule_id == expected_rule and hit.path == unlisted_path for hit in findings)


def test_should_scan_nested_tests_folder_and_skip_only_test_root_when_mojo_is_audited(
    tmp_path: Path,
) -> None:
    # Given: a clean Mojo fixture with a real test-root file and a nested package tests file.
    layout = _mojo_folder_fixture(tmp_path)
    _write(tmp_path, "src/mojo/tests/unit.mojo", "from kamerton_jax.engine import state\n")
    assert _audit_findings(layout) == []
    nested_helper = f"{_PACKAGE}/runner/tests/helper.mojo"
    _write(tmp_path, nested_helper, "from max.gpu.host import DeviceContext\n")
    # When: the real Mojo audit scans production files under src/mojo.
    findings = _audit_findings(layout)
    # Then: only src/mojo/tests is excluded; nested runner/tests hides nothing from the audit.
    assert any(
        hit.rule_id == RULE_ADAPTER_BOUNDARY and hit.path == nested_helper and hit.line == 1
        for hit in findings
    )


@pytest.mark.parametrize(
    ("section", "stale_folder"),
    (
        pytest.param("facade_paths", f"{_PACKAGE}/stale_facade", id="stale-facade-folder"),
        pytest.param(
            "backend_adapter_paths", f"{_PACKAGE}/engine/stale_adapter", id="stale-adapter-folder"
        ),
        pytest.param("source_folders", "src/mojo/native", id="removed-native-folder"),
    ),
)
def test_should_report_unclassified_when_declared_mojo_folder_does_not_exist(
    tmp_path: Path, section: str, stale_folder: str
) -> None:
    # Given: a Mojo layout naming a declared folder that is absent on disk.
    layout = _mojo_folder_fixture(tmp_path)
    document = cast(dict[str, Any], layout.document)
    engine = cast(list[dict[str, Any]], document["engines"])[0]
    if section == "facade_paths":
        engine["facade_paths"].append({"facade_id": "kernels", "paths": [stale_folder]})
    elif section == "backend_adapter_paths":
        engine["backend_adapter_paths"].append(stale_folder)
    else:
        (tmp_path / stale_folder).rmdir()
    # When: the Mojo audit verifies declared folders exist on disk.
    findings = _audit_findings(layout)
    # Then: the missing declared folder emits an ARCH_EDGE_UNCLASSIFIED finding.
    assert any(hit.rule_id == RULE_UNCLASSIFIED and hit.path == stale_folder for hit in findings)


@pytest.mark.parametrize(
    ("section", "bad_path", "expected_match"),
    (
        pytest.param("facade_paths", "src/mojo", "invalid or too broad", id="facade-bare-layout"),
        pytest.param("facade_paths", _PACKAGE, "invalid or too broad", id="facade-bare-package"),
        pytest.param(
            "facade_paths",
            "canonical-reference/src",
            "invalid or too broad",
            id="facade-canonical-reference",
        ),
        pytest.param(
            "facade_paths", "src/mojo/tests", "production directory", id="facade-tests-folder"
        ),
        pytest.param(
            "facade_paths",
            f"{_PACKAGE}/kernels/single.mojo",
            "production directory",
            id="facade-single-mojo-file",
        ),
        pytest.param(
            "backend_adapter_paths", _PACKAGE, "invalid or too broad", id="adapter-bare-package"
        ),
        pytest.param(
            "backend_adapter_paths",
            f"{_PACKAGE}/engine",
            "conflicts with base role",
            id="adapter-duplicates-facade",
        ),
        pytest.param(
            "backend_adapter_paths",
            f"{_PACKAGE}/cryptography/nested",
            "conflicts with base role",
            id="adapter-inside-shared-package",
        ),
        pytest.param("shared_packages", _PACKAGE, "invalid or too broad", id="shared-bare-package"),
        pytest.param(
            "source_folders", "src/mojo", "invalid or too broad", id="consumed-bare-layout-root"
        ),
        pytest.param(
            "source_folders", _PACKAGE, "invalid or too broad", id="consumed-bare-package-root"
        ),
        pytest.param(
            "source_folders", "src/mojo/tests", "production directory", id="consumed-tests-folder"
        ),
        pytest.param(
            "source_folders",
            f"{_PACKAGE}/rogue",
            "no declared architecture role",
            id="consumed-undeclared-folder",
        ),
    ),
)
def test_should_refuse_bare_roots_and_invalid_folders_when_mojo_layout_is_loaded(
    tmp_path: Path, section: str, bad_path: str, expected_match: str
) -> None:
    # Given: a Mojo layout mutated to list a bare root, tests folder, or conflicting folder.
    layout = _mojo_folder_fixture(tmp_path)
    document = cast(dict[str, Any], layout.document)
    engine = cast(list[dict[str, Any]], document["engines"])[0]
    if section == "facade_paths":
        engine["facade_paths"].append({"facade_id": "kernels", "paths": [bad_path]})
    elif section == "backend_adapter_paths":
        engine["backend_adapter_paths"].append(bad_path)
    elif section == "shared_packages":
        document["shared_packages"].append({"package_id": "mojo-extra", "path": bad_path})
    else:
        document["consumed_inputs"]["mojo"]["source_folders"].append(bad_path)
    # When: the Mojo layout loader validates the mutated declaration.
    with pytest.raises(ArchitectureEdgeError, match=expected_match) as refusal:
        _audit_findings(layout)
    # Then: the loader fails closed with the expected validation reason.
    assert refusal.value is not None

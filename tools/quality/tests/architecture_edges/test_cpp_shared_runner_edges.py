"""The declared C++ family runner remains backend-free and runner-consumed only."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_quality.architecture_edges.architecture_edges import check_architecture_edges
from kamerton_quality.architecture_edges.architecture_edges_fixtures import fixture_engine_row

from tools.quality.tests.architecture_edges.test_architecture_edges_current_activation import (
    _cpp,
    _fixture,
    _json,
    _read,
)


def _runner_fixture(tmp_path: Path) -> Path:
    root = _fixture(tmp_path)
    _cpp(root)
    registry = _read(root / "spec/engines.json")
    registry["engines"].append(fixture_engine_row("cpp_kokkos"))
    registry["engines"].sort(key=lambda row: row["engine_id"])
    _json(root / "spec/engines.json", registry)
    layout = _read(root / "spec/cpp-package-layout.json")
    kokkos = deepcopy(layout["engines"][0])
    kokkos["engine_id"] = "cpp_kokkos"
    kokkos["package"]["production_roots"] = ["src/cpp/kokkos/include"]
    for row in kokkos["facade_paths"]:
        row["paths"] = [path.replace("/hip/", "/kokkos/") for path in row["paths"]]
        for relative in row["paths"]:
            path = root / relative / "facade.hpp"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#include <vector>\n")
    layout["engines"].append(kokkos)
    for name in ("runner", "contracts", "artifacts", "cryptography"):
        relative = f"src/cpp/{name}"
        layout["shared_packages"].append({"path": relative, "owner": "shared", "role": name})
        header = root / relative / "include/kamerton" / name / "facade.hpp"
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text("#include <vector>\n")
    _json(root / "spec/cpp-package-layout.json", layout)
    return root


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("hip", id="hip"),
        pytest.param("kokkos", id="kokkos"),
        pytest.param("layout_declared", id="layout-declared"),
    ],
)
@pytest.mark.parametrize(
    "role",
    [
        pytest.param("runner", id="runner"),
        pytest.param("engine", id="engine"),
        pytest.param("optimizer", id="optimizer"),
        pytest.param("kernels", id="kernels"),
    ],
)
def test_should_admit_only_engine_runner_consumers_when_actual_cpp_includes_are_scanned(
    tmp_path: Path, engine: str, role: str
) -> None:
    # Given: both declared C++ engines and the new closed family-runner package.
    root = _runner_fixture(tmp_path)
    if engine == "layout_declared":
        layout = _read(root / "spec/cpp-package-layout.json")
        registry = _read(root / "spec/engines.json")
        layout["engines"][1]["engine_id"] = "cpp_layout_declared"
        registry["engines"] = [
            fixture_engine_row("cpp_layout_declared") if row["engine_id"] == "cpp_kokkos" else row
            for row in registry["engines"]
        ]
        registry["engines"].sort(key=lambda row: row["engine_id"])
        _json(root / "spec/cpp-package-layout.json", layout)
        _json(root / "spec/engines.json", registry)
        engine = "kokkos"
    consumer = root / f"src/cpp/{engine}/include/{role}/facade.hpp"
    # When: an actual source include resolves to that shared owner.
    consumer.write_text('#include "kamerton/runner/facade.hpp"\n')
    result = check_architecture_edges(root)
    # Then: only layout-declared engine runner facades may consume its callback driver.
    assert result.status == ("passed" if role == "runner" else "failed")
    assert role == "runner" or any(
        row.path == consumer.relative_to(root).as_posix()
        and row.rule_id == "ARCH_EDGE_EXCEPTION_SCOPE"
        for row in result.findings
    )


@pytest.mark.parametrize(
    ("target", "admitted"),
    [
        pytest.param("standard", True, id="standard"),
        pytest.param("runner", True, id="runner"),
        pytest.param("contracts", True, id="contracts"),
        pytest.param("artifacts", True, id="artifacts"),
        pytest.param("cryptography", False, id="cryptography"),
        pytest.param("hip", False, id="hip"),
        pytest.param("kokkos", False, id="kokkos"),
        pytest.param("vendor", False, id="vendor"),
    ],
)
def test_should_restrict_shared_runner_dependencies_when_actual_cpp_edges_are_audited(
    tmp_path: Path, target: str, admitted: bool
) -> None:
    # Given: a real shared source with every potential project target classified.
    root = _runner_fixture(tmp_path)
    consumer = root / "src/cpp/runner/include/kamerton/runner/facade.hpp"
    if target == "standard":
        include = "<vector>"
    elif target == "vendor":
        include = "<hip/hip_runtime.h>"
    elif target in {"hip", "kokkos"}:
        include = f'"{root}/src/cpp/{target}/include/engine/facade.hpp"'
    else:
        include = f'"kamerton/{target}/facade.hpp"'
    # When: the ordinary include scanner and common evaluator inspect actual source text.
    consumer.write_text(f"#include {include}\n")
    result = check_architecture_edges(root)
    # Then: no backend/vendor/extra-shared dependency can hide behind the shared classification.
    assert result.status == ("passed" if admitted else "failed")
    assert admitted or any(
        row.path == consumer.relative_to(root).as_posix() for row in result.findings
    )

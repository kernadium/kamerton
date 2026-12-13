"""Folder-level Julia layout ownership preserves all four ARCH-001 invariants."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from kamerton_quality.architecture_edges import architecture_edges_julia
from kamerton_quality.architecture_edges.architecture_edges_julia import audit_julia_layout
from kamerton_quality.architecture_edges.architecture_edges_model import (
    RULE_ADAPTER_BOUNDARY,
    RULE_ENGINE_IMPORT,
    RULE_ENGINE_OPTIM,
    RULE_FORBIDDEN,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    EdgeFinding,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput, UnitAudit

_ROOT = Path(__file__).resolve().parents[5]
_KAMERTON = "src/julia/Kamerton"


@pytest.mark.parametrize("engine_present", (True, False), ids=("engine-source", "empty-source"))
def test_should_require_engine_sources_when_auditing_the_julia_layout(
    monkeypatch: pytest.MonkeyPatch, engine_present: bool
) -> None:
    # Given: the real layout has engine-owned adapters and shared sources.
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    document = json.loads((_ROOT / "spec/julia-package-layout.json").read_bytes())
    layout = LayoutInput(
        _ROOT,
        document,
        "spec/julia-package-layout.json",
        frozenset({"julia"}),
        decision,
        load_dependency_matrix(decision),
    )
    source = f"{_KAMERTON}/src/reactant_backend.jl"

    def parsed_sources(
        _root: Path, paths: tuple[str, ...]
    ) -> dict[str, list[tuple[str, int, str]]]:
        assert source in paths
        return {source: [("import", 1, "using Reactant")]} if engine_present else {}

    # When: the parser reports an owned source or an empty result for the same layout.
    monkeypatch.setattr(architecture_edges_julia, "_parse_sources", parsed_sources)
    # Then: an empty result fails, and a populated result yields exactly one audited engine.
    if not engine_present:
        with pytest.raises(ArchitectureEdgeError, match="no parsed owned sources"):
            list(audit_julia_layout(layout))
        return
    units = [item for item in audit_julia_layout(layout) if isinstance(item, UnitAudit)]
    engine_units = [item for item in units if item.context.engine_id == "julia"]
    assert len(engine_units) == 1
    assert engine_units[0].edges or engine_units[0].findings


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _julia_fixture_document() -> dict[str, Any]:
    return {
        "facade_paths": [
            {"facade_id": "data_type", "paths": [f"{_KAMERTON}/src/unified/backend"]},
            {"facade_id": "engine", "paths": [f"{_KAMERTON}/src/unified/engine"]},
            {"facade_id": "optimizer", "paths": [f"{_KAMERTON}/src/unified/optimizer"]},
            {"facade_id": "runner", "paths": [f"{_KAMERTON}/src/runner"]},
            {"facade_id": "kernels", "paths": [f"{_KAMERTON}/src/alpha_kernels"]},
        ],
        "backend_adapter_paths": {
            "beta": [f"{_KAMERTON}/ext/unified"],
        },
        "production_support_paths": [
            f"{_KAMERTON}/src/Kamerton.jl",
            f"{_KAMERTON}/ext/KamertonReactantExt.jl",
        ],
        "engines": [],
        "source_ownership_entries": [
            {"path": _KAMERTON, "owner": "shared"},
            {"path": f"{_KAMERTON}/ext", "owner": "engine:beta"},
            {"path": f"{_KAMERTON}/src/alpha_kernels", "owner": "engine:alpha"},
        ],
    }


def _julia_folder_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    shutil.copyfile(
        _ROOT / _KAMERTON / "source_audit.jl", _write(tmp_path, f"{_KAMERTON}/source_audit.jl", "")
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/Kamerton.jl",
        "module Kamerton\n"
        'include("unified/backend/unified_backend.jl")\n'
        'include("unified/engine/unified_forward.jl")\n'
        'include("unified/optimizer/unified_optimizer.jl")\n'
        'include("runner/shared_runner.jl")\n'
        'include("alpha_kernels/unified_cpu_backend.jl")\n'
        "end\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/unified/backend/unified_backend.jl",
        "abstract type AbstractUnifiedBackend end\n"
        "unified_matmul(::AbstractUnifiedBackend, left, right) = left * right\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/unified/engine/unified_forward.jl",
        "struct EngineState\n    value::Int\nend\n"
        "unified_forward(backend::AbstractUnifiedBackend, left, right) = "
        "unified_matmul(backend, left, right)\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/unified/optimizer/unified_optimizer.jl",
        "struct OptimizerWork\n    step::Int\nend\n"
        "unified_step(backend::AbstractUnifiedBackend, left, right) = "
        "unified_matmul(backend, left, right)\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/runner/shared_runner.jl",
        "function shared_runner_port end\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/ext/KamertonReactantExt.jl",
        "module KamertonReactantExt\n"
        "using Kamerton\n"
        'include("unified/beta_unified_backend.jl")\n'
        "end\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/ext/unified/beta_unified_backend.jl",
        "struct BetaUnifiedBackend <: Kamerton.AbstractUnifiedBackend end\n"
        "Kamerton.unified_matmul(::BetaUnifiedBackend, left, right) = left * right\n"
        "beta_only_helper(value) = value\n",
    )
    _write(
        tmp_path,
        f"{_KAMERTON}/src/alpha_kernels/unified_cpu_backend.jl",
        "struct CpuUnifiedBackend <: AbstractUnifiedBackend end\n"
        "unified_matmul(::CpuUnifiedBackend, left, right) = left * right\n"
        "cpu_only_helper(value) = value\n",
    )
    return tmp_path, _julia_fixture_document()


def _audit_findings(root: Path, document: dict[str, Any]) -> list[EdgeFinding]:
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    layout = LayoutInput(
        root,
        document,
        "fixture-julia-layout.json",
        frozenset({"alpha", "beta"}),
        {"normative_value": {}},
        matrix,
    )
    findings: list[EdgeFinding] = []
    for item in audit_julia_layout(layout):
        if isinstance(item, EdgeFinding):
            findings.append(item)
        elif isinstance(item, UnitAudit):
            findings.extend(item.findings)
            findings.extend(
                hit
                for edge in item.edges
                if (hit := evaluate_edge(matrix, item.context, edge)) is not None
            )
    return findings


def test_should_admit_unified_julia_folders_and_shared_dispatch_when_layout_uses_folder_ownership(
    tmp_path: Path, staged_test_tools: Path
) -> None:
    # Given: unified Julia sources and a second newly added module inside a declared folder.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    _write(
        root,
        f"{_KAMERTON}/src/unified/engine/unified_loss.jl",
        "unified_loss(backend::AbstractUnifiedBackend, left, right) = "
        "unified_forward(backend, left, right)\n",
    )
    # When: the real Julia parse-only scanner and ARCH-001 edge matrix audit the tree.
    findings = _audit_findings(root, document)
    # Then: folder-level ownership admits unified modules and shared multiple dispatch cleanly.
    assert findings == []


@pytest.mark.parametrize(
    ("target_file", "planted_line"),
    (
        pytest.param(
            f"{_KAMERTON}/ext/unified/beta_unified_backend.jl",
            "cross_engine_call(value) = Kamerton.cpu_only_helper(value)\n",
            id="beta-calls-alpha",
        ),
        pytest.param(
            f"{_KAMERTON}/ext/unified/beta_unified_backend.jl",
            "using Kamerton: cpu_only_helper\n",
            id="beta-imports-alpha",
        ),
        pytest.param(
            f"{_KAMERTON}/src/alpha_kernels/unified_cpu_backend.jl",
            "cross_engine_call(value) = Kamerton.beta_only_helper(value)\n",
            id="alpha-calls-beta-only",
        ),
    ),
)
def test_should_reject_cross_engine_julia_dependencies_when_folder_ownership_is_enabled(
    tmp_path: Path, staged_test_tools: Path, target_file: str, planted_line: str
) -> None:
    # Given: folder-level Julia ownership with one planted cross-engine dependency.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    source = root / target_file
    source.write_text(source.read_text(encoding="utf-8") + planted_line, encoding="utf-8")
    # When: the real Julia parse-only audit evaluates the mutated tree.
    findings = _audit_findings(root, document)
    # Then: Invariant 1 (no cross-engine imports) rejects the edge with ARCH_EDGE_ENGINE_IMPORT.
    assert any(hit.rule_id == RULE_ENGINE_IMPORT and hit.path == target_file for hit in findings)


@pytest.mark.parametrize(
    ("target_file", "planted_line", "expected_rule"),
    (
        pytest.param(
            f"{_KAMERTON}/src/unified/optimizer/unified_optimizer.jl",
            "bad_edge(state::EngineState) = state\n",
            RULE_ENGINE_OPTIM,
            id="optimizer-imports-engine",
        ),
        pytest.param(
            f"{_KAMERTON}/src/unified/engine/unified_forward.jl",
            "bad_edge(work::OptimizerWork) = work\n",
            RULE_ENGINE_OPTIM,
            id="engine-imports-optimizer",
        ),
        pytest.param(
            f"{_KAMERTON}/src/alpha_kernels/unified_cpu_backend.jl",
            "bad_edge(state::EngineState) = state\n",
            RULE_FORBIDDEN,
            id="kernels-imports-engine",
        ),
        pytest.param(
            f"{_KAMERTON}/ext/unified/beta_unified_backend.jl",
            "Kamerton.shared_runner_port(value) = value\n",
            RULE_ADAPTER_BOUNDARY,
            id="adapter-extends-runner",
        ),
    ),
)
def test_should_keep_julia_facade_boundaries_when_folder_ownership_is_enabled(
    tmp_path: Path,
    staged_test_tools: Path,
    target_file: str,
    planted_line: str,
    expected_rule: str,
) -> None:
    # Given: folder-level Julia ownership with one planted facade-boundary violation.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    source = root / target_file
    source.write_text(source.read_text(encoding="utf-8") + planted_line, encoding="utf-8")
    # When: the real Julia parse-only audit evaluates the mutated tree.
    findings = _audit_findings(root, document)
    # Then: Invariant 2 (strict ARCH-001 boundaries) rejects every illegal cross-facade edge.
    assert any(hit.rule_id == expected_rule and hit.path == target_file for hit in findings)


@pytest.mark.parametrize(
    "planted_line",
    (
        pytest.param(
            "leak(value) = Kamerton.cpu_only_helper(value)\n",
            id="shared-calls-alpha",
        ),
        pytest.param(
            "leak(value) = beta_only_helper(value)\n",
            id="shared-calls-beta-only",
        ),
        pytest.param(
            'include("../../../ext/unified/beta_unified_backend.jl")\n',
            id="shared-includes-beta-ext",
        ),
    ),
)
def test_should_reject_shared_to_engine_julia_dependencies_when_folder_ownership_is_enabled(
    tmp_path: Path, staged_test_tools: Path, planted_line: str
) -> None:
    # Given: folder-level Julia ownership where shared Kamerton core depends on an engine.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    shared_file = f"{_KAMERTON}/src/unified/engine/unified_forward.jl"
    source = root / shared_file
    existing_text = source.read_text(encoding="utf-8")
    planted_line_no = existing_text.count("\n") + 1
    source.write_text(existing_text + planted_line, encoding="utf-8")
    # When: the real Julia parse-only audit evaluates the shared unit.
    findings = _audit_findings(root, document)
    # Then: Invariant 3 (one-way shared direction) rejects shared -> engine edges at path and line.
    assert any(
        hit.rule_id == RULE_ENGINE_IMPORT
        and hit.path == shared_file
        and hit.line == planted_line_no
        for hit in findings
    )


@pytest.mark.parametrize(
    "unlisted_path",
    (
        pytest.param(f"{_KAMERTON}/src/rogue/hack.jl", id="kamerton-src-undeclared-folder"),
        pytest.param(f"{_KAMERTON}/ext/rogue/hack.jl", id="kamerton-ext-undeclared-folder"),
        pytest.param(f"{_KAMERTON}/src/stray.jl", id="kamerton-top-level-stray"),
    ),
)
def test_should_reject_undeclared_julia_folders_when_folder_ownership_is_enabled(
    tmp_path: Path, staged_test_tools: Path, unlisted_path: str
) -> None:
    # Given: folder-level Julia ownership and one planted file outside declared folders.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    _write(root, unlisted_path, "const stray_value = 1\n")
    # When: the real Julia census and parser audit the tree.
    findings = _audit_findings(root, document)
    # Then: Invariant 4 (closed world) reports ARCH_EDGE_UNCLASSIFIED for the stray file.
    assert any(hit.rule_id == RULE_UNCLASSIFIED and hit.path == unlisted_path for hit in findings)


@pytest.mark.parametrize(
    ("bare_root", "expected_match"),
    (
        pytest.param(f"{_KAMERTON}/src", "bare package root", id="bare-kamerton-src"),
        pytest.param(f"{_KAMERTON}/ext", "bare package root", id="bare-kamerton-ext"),
        pytest.param(
            "src/julia/Outside/src/evil", "outside package roots", id="outside-local-packages"
        ),
    ),
)
def test_should_refuse_bare_package_roots_when_julia_folder_layout_is_loaded(
    tmp_path: Path, bare_root: str, expected_match: str
) -> None:
    # Given: a Julia layout mutated to list a bare wholesale source root or outside path.
    root, document = _julia_folder_fixture(tmp_path)
    document["facade_paths"].append({"facade_id": "engine", "paths": [bare_root]})
    # When: the Julia layout loader validates declared folders.
    with pytest.raises(ArchitectureEdgeError, match=expected_match) as refusal:
        _audit_findings(root, document)
    # Then: the layout loader refuses to open the closed world with the exact reason.
    assert refusal.value is not None


def test_should_refuse_unregistered_julia_package_root_when_julia_folder_layout_is_loaded(
    tmp_path: Path,
) -> None:
    # Given: a Julia layout listing a folder under an unregistered package root.
    root, document = _julia_folder_fixture(tmp_path)
    document["facade_paths"].append(
        {"facade_id": "kernels", "paths": ["src/julia/UnregisteredPackage/src/unowned_kernels"]}
    )
    # When: the Julia layout loader validates declared folders against active package roots.
    with pytest.raises(ArchitectureEdgeError, match="outside package roots") as refusal:
        _audit_findings(root, document)
    # Then: the unregistered package root is refused instead of admitted as a local package.
    assert "src/julia/UnregisteredPackage/src/unowned_kernels" in str(refusal.value)


@pytest.mark.parametrize(
    ("section", "stale_folder"),
    (
        pytest.param("facade", f"{_KAMERTON}/src/stale_missing", id="stale-facade-folder"),
        pytest.param("adapter", f"{_KAMERTON}/ext/stale_missing", id="stale-adapter-folder"),
    ),
)
def test_should_report_unclassified_when_declared_julia_folder_does_not_exist(
    tmp_path: Path, staged_test_tools: Path, section: str, stale_folder: str
) -> None:
    # Given: a Julia layout declaring a folder that does not exist on disk.
    assert staged_test_tools.is_file()
    root, document = _julia_folder_fixture(tmp_path)
    if section == "facade":
        document["facade_paths"].append({"facade_id": "engine", "paths": [stale_folder]})
    else:
        document["backend_adapter_paths"]["beta"].append(stale_folder)
    # When: the Julia layout audit reconciles declared folders with the source tree.
    findings = _audit_findings(root, document)
    # Then: the stale declared folder yields an ARCH_EDGE_UNCLASSIFIED finding.
    assert any(hit.rule_id == RULE_UNCLASSIFIED and hit.path == stale_folder for hit in findings)

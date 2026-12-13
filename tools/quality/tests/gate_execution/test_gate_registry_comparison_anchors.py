"""Controls for non-engine Python comparison-anchor registration in quality-gates.json."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_build import changed_components
from kamerton_build.registry import (
    MANDATORY_SHARED_COMPONENT_IDS,
    MANDATORY_SHARED_COMPONENT_KINDS,
    BuildError,
    Registry,
)
from kamerton_quality.gate_registry import (
    DUPLICATION_COMMAND,
    RegistryError,
    validate_quality_registry,
)

from tools.quality.tests.checker_controls.engine_registry_fixture_support import (
    write_engine_registry,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _live_shared_tools() -> tuple[tuple[str, str, str], ...]:
    document = json.loads((_REPO_ROOT / "spec/quality-gates.json").read_text(encoding="utf-8"))
    return tuple(
        (str(row["component_id"]), str(row["kind"]), str(row["path"]))
        for row in document["components"]
        if str(row["component_id"]) in MANDATORY_SHARED_COMPONENT_IDS
    )


_BUDGETS = {"class_lines": 300, "function_lines": 80, "mccabe": 10, "source_lines": 450}
_COMPLEXITY_SEMANTICS = {
    "cpp": (
        "clang-tidy readability-function-size BranchThreshold: control statements, not McCabe. "
        "source_audit_cpp counts code lines, excluding blank lines, comments and include/import "
        "lines, for file and class/struct/union limits and for production function bodies after "
        "their opening-brace line. No parameter ceiling."
    ),
    "csharp": (
        "source_audit: 1 + lexical if/for/foreach/while/case/catch, &&/||, ternaries and "
        "non-default switch-expression arms in the function body."
    ),
    "julia": (
        "Julia source parser: 1 + if/elseif/in/filter/while/catch/?/&&/|| syntax nodes, "
        "excluding nested functions, types and quotes; native C++ auxiliaries use the C++ profile."
    ),
    "mojo": (
        "source_audit: 1 + logical if/elif/for/while/except (including comptime), excluding "
        "nested declarations; boolean operators are not counted. Native C transport: 1 + lexical "
        "if/for/while/case/&&/||/?."
    ),
    "python": (
        "source_audit: 1 + if/for/async-for/while/except handlers, excluding nested declarations; "
        "BoolOp/Match are not counted. Ruff C901 also applies its native McCabe visitor at the "
        "same ceiling."
    ),
    "rust": (
        "source_audit: 1 + lexical if/for/while/loop, => arms and &&/|| in the function's own "
        "body, excluding nested functions."
    ),
}


def _gates(kind: str) -> dict[str, list[list[str]]]:
    base = {
        "duplication": [list(DUPLICATION_COMMAND)],
        "format": [[".venv/bin/python", "-V"]],
        "lint": [[".venv/bin/python", "-V"]],
        "test": [[".venv/bin/python", "-V"]],
        "typecheck": [[".venv/bin/python", "-V"]],
    }
    if kind == "compiled":
        base["build"] = [[".venv/bin/python", "-V"]]
    return base


def _component_row(
    component_id: str,
    kind: str,
    path: str,
    *,
    development: dict[str, object] | None = None,
    proven_gpu_free: bool = False,
) -> dict[str, object]:
    row: dict[str, object] = {
        "component_id": component_id,
        "gates": _gates(kind),
        "kind": kind,
        "path": path,
        "source_budgets": dict(_BUDGETS),
    }
    if development is not None:
        row["development"] = development
    elif proven_gpu_free:
        row["proven_gpu_free"] = True
    return row


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class _AnchorFixtureSpec:
    declare_anchor: bool = True
    include_anchor_component: bool = True
    anchor_id: str = "python_pytorch"
    anchor_kind: str = "interpreted"
    anchor_path: str = "src/python/pytorch"
    anchor_development: dict[str, object] | None = None
    extra_engine_ids: tuple[str, ...] = ()
    drop_shared_ids: tuple[str, ...] = ()


def _anchor_layout(declare_anchor: bool, anchor_id: str) -> dict[str, object]:
    layout: dict[str, object] = {
        "schema": "kamerton.python-package-layout/v1",
        "engines": [
            {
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
        ],
    }
    if declare_anchor:
        layout["comparison_anchors"] = [
            {
                "anchor_id": anchor_id,
                "package": {
                    "distribution_name": "kamerton-pytorch",
                    "import_package": "kamerton_pytorch",
                    "owner": f"comparison_anchor:{anchor_id}",
                    "production_root": "src/python/pytorch/src/kamerton_pytorch",
                    "requires_python": ">=3.14,<3.15",
                    "test_root": "src/python/pytorch/tests",
                },
            }
        ]
    return layout


def _write_anchor_registry_fixture(root: Path, spec: _AnchorFixtureSpec) -> Path:
    engines = sorted({"python_jax", *spec.extra_engine_ids})
    write_engine_registry(root, engines)
    (root / ".python-version").write_text("3.14.10\n", encoding="utf-8")
    (root / "src/python/shared").mkdir(parents=True, exist_ok=True)
    _write_json(
        root / "spec/python-package-layout.json",
        _anchor_layout(spec.declare_anchor, spec.anchor_id),
    )
    dropped = frozenset(spec.drop_shared_ids)
    components: list[dict[str, object]] = [
        _component_row(cid, kind, rel)
        for cid, kind, rel in _live_shared_tools()
        if cid not in dropped
    ]
    jax_dev: dict[str, object] = {"family": "python", "route": "cpu", "runtime_lock": None}
    components.append(
        _component_row("python_jax", "interpreted", "src/python/jax", development=jax_dev)
    )
    if spec.include_anchor_component:
        components.append(
            _component_row(
                spec.anchor_id,
                spec.anchor_kind,
                spec.anchor_path,
                development=spec.anchor_development,
                proven_gpu_free=(
                    spec.anchor_development is None
                    and spec.anchor_id not in MANDATORY_SHARED_COMPONENT_IDS
                ),
            )
        )
    components.sort(key=lambda item: str(item["component_id"]))
    for row in components:
        (root / str(row["path"])).mkdir(parents=True, exist_ok=True)
    shared_components = sorted(
        str(row["component_id"]) for row in components if "development" not in row
    )
    registry_path = root / "spec/quality-gates.json"
    _write_json(
        registry_path,
        {
            "complexity_semantics": _COMPLEXITY_SEMANTICS,
            "components": components,
            "frontdoor": {
                "families": {
                    "python": {
                        "pin": ".python-version",
                        "pin_format": "text",
                        "probe": ["python3.14", "--version"],
                        "shared_dependencies": ["src/python/shared"],
                        "telemetry": "none",
                        "tools": ["git"],
                    }
                },
                "schema": "kamerton.build-registry/v1",
                "shared_components": shared_components,
            },
            "required_compiled_gates": [
                "build",
                "duplication",
                "format",
                "lint",
                "test",
                "typecheck",
            ],
            "required_interpreted_gates": ["duplication", "format", "lint", "test", "typecheck"],
        },
    )
    return registry_path


def test_should_accept_comparison_anchor_component_when_declared_in_python_layout(
    tmp_path: Path,
) -> None:
    # Given: a quality registry declaring python_pytorch as a non-engine interpreted component.
    registry_path = _write_anchor_registry_fixture(tmp_path, _AnchorFixtureSpec())
    # When: both validate_quality_registry and build Registry.load validate the fixture.
    components = validate_quality_registry(registry_path, tmp_path)
    frontdoor = Registry.load(tmp_path)
    # Then: python_pytorch is admitted as a non-engine shared component, never an engine.
    by_id = {component.component_id: component for component in components}
    assert "python_pytorch" in by_id
    assert by_id["python_pytorch"].path == Path("src/python/pytorch")
    assert by_id["python_pytorch"].kind == "interpreted"
    assert not by_id["python_pytorch"].has_development
    assert {row["component_id"] for row in frontdoor.select(None, None)} == {"python_jax"}
    assert "python_pytorch" in {row["component_id"] for row in frontdoor.shared_rows()}


@pytest.mark.parametrize(
    ("spec", "expected_match"),
    (
        pytest.param(
            _AnchorFixtureSpec(include_anchor_component=False),
            "census differs",
            id="missing-anchor-component",
        ),
        pytest.param(
            _AnchorFixtureSpec(declare_anchor=False, include_anchor_component=True),
            "census differs",
            id="undeclared-extra-component",
        ),
        pytest.param(
            _AnchorFixtureSpec(anchor_path="src/python/jax"),
            "differs from declared folder",
            id="wrong-path-jax",
        ),
        pytest.param(
            _AnchorFixtureSpec(anchor_path="src/python/other"),
            "differs from declared folder",
            id="wrong-path-other",
        ),
        pytest.param(
            _AnchorFixtureSpec(
                anchor_development={"family": "python", "route": "cpu", "runtime_lock": None}
            ),
            "must not declare a development",
            id="development-block-forbidden",
        ),
        pytest.param(
            _AnchorFixtureSpec(anchor_kind="compiled"),
            "must use kind 'interpreted'",
            id="compiled-kind-forbidden",
        ),
        pytest.param(
            _AnchorFixtureSpec(extra_engine_ids=("python_pytorch",)),
            "collides with",
            id="engine-registry-collision",
        ),
    ),
)
def test_should_refuse_comparison_anchor_registry_when_census_or_row_is_invalid(
    tmp_path: Path,
    spec: _AnchorFixtureSpec,
    expected_match: str,
) -> None:
    # Given: a quality registry with one invalid comparison-anchor declaration or census mismatch.
    registry_path = _write_anchor_registry_fixture(tmp_path, spec)
    # When: validate_quality_registry and Registry.load audit the registry.
    # Then: every omission, extra row, path mismatch, engine block, or collision fails closed.
    with pytest.raises(RegistryError, match=expected_match):
        validate_quality_registry(registry_path, tmp_path)
    with pytest.raises(BuildError):
        Registry.load(tmp_path)


_MANDATORY_SHARED_CASES = (
    "benchmark_tui",
    "canonical_reference",
    "docs_site",
    "hardware_limits_native",
    "quality_tools",
    "smoke_harness",
)


@pytest.mark.parametrize(
    "shared_id",
    (
        pytest.param("benchmark_tui", id="benchmark_tui"),
        pytest.param("canonical_reference", id="canonical_reference"),
        pytest.param("docs_site", id="docs_site"),
        pytest.param("hardware_limits_native", id="hardware_limits_native"),
        pytest.param("quality_tools", id="quality_tools"),
        pytest.param("smoke_harness", id="smoke_harness"),
    ),
)
def test_should_refuse_mandatory_shared_substitution_when_anchor_reuses_shared_id(
    tmp_path: Path,
    shared_id: str,
) -> None:
    # Given: a fixture renaming the comparison anchor and its owner suffix to a mandatory shared
    # component ID, dropping that real tool row, and mapping its ID to src/python/pytorch.
    assert frozenset(_MANDATORY_SHARED_CASES) == MANDATORY_SHARED_COMPONENT_IDS
    registry_path = _write_anchor_registry_fixture(
        tmp_path,
        _AnchorFixtureSpec(anchor_id=shared_id, drop_shared_ids=(shared_id,)),
    )
    # When: both quality registry validation and the build frontdoor load the substituted registry.
    # Then: both reject the mandatory shared-component collision instead of accepting the swap.
    with pytest.raises(RegistryError, match="mandatory shared"):
        validate_quality_registry(registry_path, tmp_path)
    with pytest.raises(BuildError, match="mandatory shared"):
        Registry.load(tmp_path)


@pytest.mark.parametrize(
    ("shared_id", "wrong_kind"),
    (
        pytest.param("quality_tools", "compiled", id="interpreted-tool-as-compiled"),
        pytest.param("hardware_limits_native", "interpreted", id="compiled-tool-as-interpreted"),
    ),
)
def test_should_refuse_mandatory_shared_row_when_kind_differs(
    tmp_path: Path,
    shared_id: str,
    wrong_kind: str,
) -> None:
    # Given: a valid comparison-anchor fixture whose mandatory shared row declares the wrong kind.
    assert MANDATORY_SHARED_COMPONENT_KINDS[shared_id] != wrong_kind
    registry_path = _write_anchor_registry_fixture(tmp_path, _AnchorFixtureSpec())
    document = json.loads(registry_path.read_text(encoding="utf-8"))
    for row in document["components"]:
        if row["component_id"] == shared_id:
            row["kind"] = wrong_kind
            row["gates"] = _gates(wrong_kind)
    _write_json(registry_path, document)
    # When: both quality registry validation and the build frontdoor inspect the registry.
    # Then: both reject the mandatory shared row kind mismatch.
    with pytest.raises(RegistryError, match="must use kind"):
        validate_quality_registry(registry_path, tmp_path)
    with pytest.raises(BuildError, match="must use kind"):
        Registry.load(tmp_path)


def test_should_select_anchor_in_changed_shared_when_anchor_or_python_shared_changes(
    tmp_path: Path,
) -> None:
    # Given: a git repository tracking python_pytorch as a non-engine shared component.
    git = str(fixture_executable("git"))
    for rel in (
        "src/python/pytorch/src/kamerton_pytorch/graph.py",
        "src/python/shared/src/kamerton_python_shared/init.py",
        "src/python/jax/src/kamerton_jax/model.py",
        "src/cpp/hip/kernel.cpp",
        "src/rust/educational/src/lib.rs",
        "src/dotnet/Kamerton.Educational/Model.cs",
        "src/julia/Kamerton/src/Kamerton.jl",
        "src/mojo/kamerton_mojo/model.mojo",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("base\n", encoding="utf-8")
    subprocess.run([git, "-C", str(tmp_path), "init", "-q", "-b", "main"], check=True)
    subprocess.run([git, "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(
        [
            git,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-C",
            str(tmp_path),
            "commit",
            "-q",
            "-m",
            "base",
        ],
        check=True,
    )
    components = (
        {"component_id": "python_pytorch", "path": "src/python/pytorch"},
        {"component_id": "benchmark_tui", "path": "tools/benchmark-tui"},
    )
    shared = ("python_pytorch", "benchmark_tui")
    # When: files change inside python_pytorch, python/shared, or unrelated families.
    # Then: changed_shared selects python_pytorch only on pytorch or python/shared paths.
    for rel, expected in (
        ("src/python/pytorch/src/kamerton_pytorch/graph.py", {"python_pytorch"}),
        (
            "src/python/shared/src/kamerton_python_shared/init.py",
            {"benchmark_tui", "python_pytorch"},
        ),
        ("src/python/jax/src/kamerton_jax/model.py", set()),
        ("src/cpp/hip/kernel.cpp", set()),
        ("src/rust/educational/src/lib.rs", set()),
        ("src/dotnet/Kamerton.Educational/Model.cs", set()),
        ("src/julia/Kamerton/src/Kamerton.jl", set()),
        ("src/mojo/kamerton_mojo/model.mojo", set()),
    ):
        (tmp_path / rel).write_text("edited\n", encoding="utf-8")
        selected = changed_components.changed_shared(tmp_path, components, shared, "HEAD")
        assert selected == expected, (rel, selected)
        (tmp_path / rel).write_text("base\n", encoding="utf-8")

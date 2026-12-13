"""Shared canonical-firewall tables and fresh-interpreter instruments for Triton closure tests.
ARCH-001 section 4 admits backend-free leaves/determinism, not math/evidence/state/capabilities.
Fresh interpreters prevent previous imports from hiding or supplying modules.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

from tests.architecture.canonical_symbol_test_support import (
    DESIGNATED_CANONICAL_SYMBOLS,
    FAMILY_CANONICAL_CLOSURE_SEEDS,
    FAMILY_RNG_ARITHMETIC_MODULES,
    FAMILY_RNG_CANONICAL_SYMBOLS,
)

__all__ = [
    "DESIGNATED_CANONICAL_SYMBOLS",
    "FAMILY_RNG_ARITHMETIC_MODULES",
    "FAMILY_RNG_CANONICAL_SYMBOLS",
]

REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[5]
ENGINE_SOURCE_ROOT: Final = REPOSITORY_ROOT / "src/python/triton/src"
CANONICAL_SOURCE_ROOT: Final = REPOSITORY_ROOT / "canonical-reference/src"
CANONICAL: Final = "kamerton_canonical"
ENGINE: Final = "kamerton_triton"
FAMILY: Final = "kamerton_python_shared"
FAMILY_SOURCE_ROOT: Final = REPOSITORY_ROOT / "src/python/shared/src"
PROCESS_ENTRY: Final = "kamerton_triton.runner.__main__"

NUMERICAL: Final = "canonical numerical implementation (section 3.1 engine-owned math)"
EVIDENCE: Final = "canonical evidence producer or verifier"
LIVE_STATE: Final = "canonical live-state owner or synchronization"
CAPABILITY: Final = "canonical capability or runtime-profile admission"


def _classified(reason: str, *modules: str) -> dict[str, str]:
    return {f"{CANONICAL}.{module}": reason for module in modules}


FORBIDDEN_CANONICAL_MODULES: Final[Mapping[str, str]] = {
    **_classified(
        NUMERICAL,
        "engine",
        "engine.activation_cache",
        "engine.inference",
        "engine.initialization",
        "engine.initialization_scale",
        "engine.registry",
        "engine.training",
        "kernels",
        "kernels.graph_elementary",
        "kernels.graph_losses",
        "kernels.numeric_trace",
        "kernels.operators",
        "kernels.swiglu",
        "runner.scenarios.ordinary_forward",
        "optimizer.state_persistence._codebook_data",
        "optimizer.state_persistence.codec",
        "optimizer.update.core",
        "optimizer.tolerance.q8_tolerance",
        "optimizer.neuron_reset.neuron_reset",
        "optimizer.neuron_reset.neuron_reset_material",
        "optimizer.neuron_reset.reset_material_stream",
        "optimizer.state_persistence.state_codec",
        "optimizer.state_persistence.state_record_stream",
        "optimizer.state_persistence.state_records",
        "optimizer.state_persistence.state_resource_budget",
        "optimizer.state_persistence.state_streaming",
        "optimizer.state_persistence.storage",
        "optimizer.tolerance.tolerance",
        "optimizer.tolerance.tolerance_arithmetic",
        "optimizer.tolerance.tolerance_comparison",
        "optimizer.tolerance.tolerance_propagation",
        "optimizer.update.transaction_generation",
        "optimizer.update.update",
        "diagnostics.adversarial_certificate",
        "diagnostics.elementary_envelope_codec",
        "runner.tolerance_evidence.graph_math",
        "runner.tolerance_evidence.graph_tolerance_routes",
        "diagnostics.tolerance",
        "runner.tolerance_evidence.tolerance_asset",
        "diagnostics.tolerance_comparison",
        "diagnostics.tolerance_trace",
    ),
    **_classified(
        EVIDENCE,
        "runner.artifacts.activation_cache_artifacts",
        "runner.scenarios.adversarial_fixture",
        "runner.artifacts.artifact_records",
        "runner.artifacts.content_store",
        "runner.suite.conversion_kat_cli",
        "runner.suite.conversion_kat_generation",
        "runner.artifacts.fixture_artifacts",
        "runner.protocol.initialization_event",
        "runner.artifacts.phase_artifacts",
        "runner.scenarios.scenario_execution",
        "runner.scenarios.scenario_generation",
        "runner.suite.suite_artifact_writer",
        "runner.suite.suite_authority",
        "runner.suite.suite_case_generation",
        "runner.suite.suite_case_material",
        "runner.suite.suite_cli",
        "runner.suite.suite_generation",
        "runner.suite.suite_route_catalog",
        "runner.suite.suite_tolerance_generation",
        "runner.suite.suite_training_artifacts",
        "runner.suite.suite_training_generation",
    ),
    **_classified(
        LIVE_STATE,
        "runner.optimizer_composition.optimizer_artifact_composition",
        "runner.optimizer_composition.optimizer_artifact_stage",
        "runner.optimizer_composition.optimizer_composition",
        "runner.optimizer_composition.optimizer_registry_adapter",
        "runner.optimizer_composition.optimizer_reset_material",
        "runner.optimizer_composition.neuron_reset_adoption",
        "runner.optimizer_composition.neuron_reset_event_replay",
    ),
    **_classified(CAPABILITY, "runner.suite.numerics_profile_admission"),
}


def fresh_modules(
    statement: str, search_roots: Iterable[Path], packages: Iterable[str]
) -> frozenset[str]:
    """Run one import statement in a fresh isolated interpreter and list the named packages."""

    prefixes = tuple(packages)
    roots = (*search_roots, REPOSITORY_ROOT / "tools/test-harness/src")
    probe = "\n".join(
        (
            "import json",
            "import sys",
            f"sys.path[:0] = {[root.as_posix() for root in roots]!r}",
            statement,
            f"prefixes = {prefixes!r}",
            "print(json.dumps(sorted(name for name in sys.modules "
            "if name.split('.')[0] in prefixes)))",
        )
    )
    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", probe),
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return frozenset(json.loads(completed.stdout))


def project_modules(statement: str) -> frozenset[str]:
    return fresh_modules(
        statement,
        (ENGINE_SOURCE_ROOT, CANONICAL_SOURCE_ROOT, REPOSITORY_ROOT / "src/python/shared/src"),
        (ENGINE, FAMILY, CANONICAL),
    )


def closure_violations(
    loaded: frozenset[str],
    package: str,
    forbidden: Mapping[str, str],
    designated: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (forbidden hits with reasons, loaded modules absent from the designation)."""

    owned = {name for name in loaded if name == package or name.startswith(f"{package}.")}
    return (
        tuple(sorted(f"{name}: {forbidden[name]}" for name in owned & forbidden.keys())),
        tuple(sorted(owned - designated - forbidden.keys())),
    )


def canonical_violations(loaded: frozenset[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return closure_violations(
        loaded, CANONICAL, FORBIDDEN_CANONICAL_MODULES, ADMITTED_CANONICAL_CLOSURE
    )


def _is_canonical(module: str) -> bool:
    return module == CANONICAL or module.startswith(f"{CANONICAL}.")


def undesignated_imports(source: str, filename: str) -> tuple[str, ...]:
    """List every canonical import outside the exact symbol designation, at any nesting."""

    violations: list[str] = []
    doorway = filename.endswith("/kamerton_python_shared/random_number_generation.py")
    for node in ast.walk(ast.parse(source, filename=filename)):
        if isinstance(node, ast.Import):
            violations.extend(
                f"{filename}:{node.lineno}: import {alias.name}"
                for alias in node.names
                if _is_canonical(alias.name)
            )
        elif isinstance(node, ast.ImportFrom) and node.module and _is_canonical(node.module):
            designated = (
                FAMILY_RNG_CANONICAL_SYMBOLS.get(node.module, frozenset())
                if doorway and node.module in FAMILY_RNG_CANONICAL_SYMBOLS
                else DESIGNATED_CANONICAL_SYMBOLS.get(node.module, frozenset())
            )
            violations.extend(
                f"{filename}:{node.lineno}: from {node.module} import {alias.name}"
                for alias in node.names
                if node.level != 0 or alias.name not in designated
            )
    return tuple(violations)


def module_source(module: str) -> Path | None:
    """Map one loaded engine module to its file, or None for a code-free namespace package."""

    base = ENGINE_SOURCE_ROOT.joinpath(*module.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    assert base.is_dir(), f"loaded engine module has no owned source: {module}"
    return None


def engine_production_modules() -> tuple[tuple[str, Path], ...]:
    package_root = ENGINE_SOURCE_ROOT / ENGINE
    modules: list[tuple[str, Path]] = []
    for path in sorted(package_root.rglob("*.py")):
        parts = path.relative_to(ENGINE_SOURCE_ROOT).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        modules.append((name, path))
    return tuple(modules)


def canonical_module_inventory() -> frozenset[str]:
    names: set[str] = set()
    for path in (CANONICAL_SOURCE_ROOT / CANONICAL).rglob("*.py"):
        parts = path.relative_to(CANONICAL_SOURCE_ROOT).with_suffix("").parts
        names.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return frozenset(names)


def family_production_modules() -> tuple[tuple[str, Path], ...]:
    """Census the same selected family source as the engine firewall."""

    modules: list[tuple[str, Path]] = []
    for path in sorted((FAMILY_SOURCE_ROOT / FAMILY).rglob("*.py")):
        parts = path.relative_to(FAMILY_SOURCE_ROOT).with_suffix("").parts
        modules.append((".".join(parts[:-1] if parts[-1] == "__init__" else parts), path))
    return tuple(modules)


def _canonical_import_closure(seeds: Iterable[str]) -> frozenset[str]:
    """Discover helper imports from source; permission still comes from the closed layout."""
    inventory = canonical_module_inventory()
    pending = set(seeds)
    visited: set[str] = set()
    while pending:
        module = pending.pop()
        if module in visited or module not in inventory:
            continue
        visited.add(module)
        base = CANONICAL_SOURCE_ROOT.joinpath(*module.split("."))
        path = base.with_suffix(".py")
        package = module.rpartition(".")[0]
        if not path.is_file():
            path, package = base / "__init__.py", module
        pending.add(module.rpartition(".")[0])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                pending.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    target = importlib.util.resolve_name("." * node.level + target, package)
                pending.add(target)
                pending.update(f"{target}.{alias.name}" for alias in node.names)
    return frozenset(visited)


_DESIGNATION = json.loads((REPOSITORY_ROOT / "spec/python-package-layout.json").read_bytes())[
    "shared_python_designation"
]
DECLARED_DATA_TYPE_TAIL: Final = frozenset(_DESIGNATION["declared_transitive_tail"]["modules"])
_IMPORTED_CLOSURE = _canonical_import_closure(
    {
        *_DESIGNATION["designated_modules"],
        *DESIGNATED_CANONICAL_SYMBOLS,
        *FAMILY_CANONICAL_CLOSURE_SEEDS,
        *FAMILY_RNG_CANONICAL_SYMBOLS,
    }
)
DESIGNATED_JUDGE_CLOSURE: Final = (
    frozenset(
        module
        for module in _IMPORTED_CLOSURE
        if module.startswith((f"{CANONICAL}.diagnostics", f"{CANONICAL}.optimizer.tolerance"))
        or module
        in {
            f"{CANONICAL}.optimizer.tolerance.q8_tolerance_records",
            f"{CANONICAL}.runner.suite.suite_records",
        }
    )
    - FORBIDDEN_CANONICAL_MODULES.keys()
)
DESIGNATED_CANONICAL_CLOSURE: Final = (
    _IMPORTED_CLOSURE
    - FORBIDDEN_CANONICAL_MODULES.keys()
    - DECLARED_DATA_TYPE_TAIL
    - DESIGNATED_JUDGE_CLOSURE
)
ADMITTED_CANONICAL_CLOSURE: Final = (
    DESIGNATED_CANONICAL_CLOSURE | DESIGNATED_JUDGE_CLOSURE | DECLARED_DATA_TYPE_TAIL
)

"""Known-good control and adjacent seeded mutations for the ARCH-001 edge checker.

Every mutation writes the known-good fixture, applies one seeded illegal edge (or record defect)
per language case, and passes only when the checker reports exactly its own rule ID with a
finding at the seeded path. Each rule ID carries every language case its records can express; the
.NET and Rust layout records designate no backend adapter, so the adapter boundary is seeded
through the Python layout record only.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .architecture_edges import check_architecture_edges
from .architecture_edges_fixtures import (
    CANONICAL_ROOT,
    CSHARP_ROOT,
    PYTHON_ENGINE_ROOT,
    RUST_ROOT,
    fixture_engine_row,
    write_known_good_fixture,
)
from .architecture_edges_model import (
    RULE_ADAPTER_BOUNDARY,
    RULE_ENGINE_IMPORT,
    RULE_ENGINE_OPTIM,
    RULE_EXCEPTION_SCOPE,
    RULE_FORBIDDEN,
    RULE_IDS,
    RULE_PACKAGE_REFERENCE,
    RULE_STANDARD_LIBRARY,
    RULE_UNCLASSIFIED,
    RULE_UNIT_MISSING,
)

CHECKER_ID = "architecture_edges"
CONTROL_ID = "ARCH_EDGE_CONTROL"
MUTATION_IDS = RULE_IDS

_CS = f"{CSHARP_ROOT}/Kamerton.Educational"
_RS = f"{RUST_ROOT}/educational/src"
_CONTRACTS_REFERENCE = (
    '<ProjectReference Include="../Kamerton.Contracts/Kamerton.Contracts.csproj" />'
)
_RUNNER_SUPPORT_REFERENCE = (
    '<ProjectReference Include="../Kamerton.RunnerSupport/Kamerton.RunnerSupport.csproj" />'
)
_ENGINES = (
    json.dumps(
        {
            "engines": [
                fixture_engine_row("dotnet_educational"),
                fixture_engine_row("python_triton"),
                fixture_engine_row("rust_educational"),
                fixture_engine_row("zz_unrecorded_engine"),
            ]
        },
        sort_keys=True,
    )
    + "\n"
)


@dataclass(frozen=True, slots=True)
class Edit:
    path: str
    action: str
    text: str = ""
    replaced: str = ""


@dataclass(frozen=True, slots=True)
class SeededCase:
    case_id: str
    edits: tuple[Edit, ...]
    finding_path: str


def _case(case_id: str, path: str, action: str, text: str = "") -> SeededCase:
    return SeededCase(case_id, (Edit(path, action, text),), path)


SEEDED_CASES: Mapping[str, tuple[SeededCase, ...]] = {
    RULE_FORBIDDEN: (
        _case(
            "csharp_kernels_runner",
            f"{_CS}/kernels/KernelsFacade.cs",
            "prepend",
            "using Kamerton.Educational.Runner;\n",
        ),
        _case(
            "rust_kernels_runner", f"{_RS}/kernels.rs", "prepend", "use crate::runner::Runner;\n"
        ),
        _case(
            "python_canonical_kernels_runner",
            f"{CANONICAL_ROOT}/kernels/__init__.py",
            "append",
            "from kamerton_canonical import runner\n",
        ),
        _case(
            "python_layout_kernels_runner",
            f"{PYTHON_ENGINE_ROOT}/kernels/__init__.py",
            "append",
            "from kamerton_triton import runner\n",
        ),
        # The engine reaches device objects only through interfaces it owns; a
        # widening of the adapter and runner rows must leave engine -> backend adapter illegal.
        _case(
            "python_layout_engine_adapter",
            f"{PYTHON_ENGINE_ROOT}/engine/__init__.py",
            "append",
            "from kamerton_triton import _internal\n",
        ),
    ),
    RULE_ENGINE_OPTIM: (
        _case(
            "csharp_engine_optim",
            f"{_CS}/engine/EngineFacade.cs",
            "prepend",
            "using Kamerton.Educational.Optimizer;\n",
        ),
        _case(
            "csharp_optim_engine",
            f"{_CS}/optimizer/OptimFacade.cs",
            "prepend",
            "using Kamerton.Educational.Engine;\n",
        ),
        _case(
            "rust_engine_optim", f"{_RS}/engine.rs", "prepend", "use crate::optimizer::Optimizer;\n"
        ),
        _case(
            "rust_optim_engine", f"{_RS}/optimizer.rs", "prepend", "use super::engine::Engine;\n"
        ),
        _case(
            "python_engine_optim",
            f"{PYTHON_ENGINE_ROOT}/engine/__init__.py",
            "append",
            "from kamerton_triton import optimizer\n",
        ),
        _case(
            "python_optim_engine",
            f"{CANONICAL_ROOT}/optimizer/__init__.py",
            "append",
            "from kamerton_canonical.engine import registry\n",
        ),
    ),
    RULE_STANDARD_LIBRARY: (
        _case(
            "csharp_config_external",
            f"{_CS}/configuration/ConfigFacade.cs",
            "prepend",
            "using Newtonsoft.Json;\n",
        ),
        _case(
            "rust_config_external", f"{_RS}/configuration.rs", "prepend", "use rstest::rstest;\n"
        ),
        _case(
            "python_config_external",
            f"{CANONICAL_ROOT}/configuration/__init__.py",
            "append",
            "import numpy\n",
        ),
    ),
    RULE_ADAPTER_BOUNDARY: (
        _case(
            "python_adapter_runner",
            f"{PYTHON_ENGINE_ROOT}/_internal/__init__.py",
            "append",
            "from kamerton_triton import runner\n",
        ),
    ),
    RULE_ENGINE_IMPORT: (
        _case(
            "csharp_shared_engine",
            f"{CSHARP_ROOT}/Kamerton.Contracts/ArtifactRecord.cs",
            "prepend",
            "using Kamerton.Educational.Engine;\n",
        ),
        _case(
            "rust_shared_engine",
            f"{RUST_ROOT}/tensorpack/src/lib.rs",
            "prepend",
            "use kamerton_educational::engine::Engine;\n",
        ),
        _case(
            "python_canonical_engine",
            f"{CANONICAL_ROOT}/runner/__init__.py",
            "append",
            "import kamerton_triton\n",
        ),
    ),
    RULE_EXCEPTION_SCOPE: (
        _case(
            "rust_nonowner_direct_codec",
            f"{RUST_ROOT}/tensorpack/Cargo.toml",
            "append",
            "ryu-js.workspace = true\n",
        ),
        _case(
            "csharp_kernels_runner_support",
            f"{_CS}/kernels/KernelsFacade.cs",
            "append",
            "internal static class SeededProbe\n{\n"
            "    internal static ArtifactPublicationPlan? Plan;\n}\n",
        ),
        _case(
            "rust_prng_codec",
            f"{_RS}/random_number_generation.rs",
            "prepend",
            "use ryu_js::Buffer;\n",
        ),
        _case(
            "rust_codec_lock_drift",
            f"{RUST_ROOT}/Cargo.lock",
            "append",
            '\n[[package]]\nname = "ryu-js"\nversion = "9.9.9"\n',
        ),
        SeededCase(
            "rust_shim_publish_drift",
            (
                Edit(
                    f"{RUST_ROOT}/ryu-js-ffi/Cargo.toml",
                    "replace",
                    "publish = true",
                    "publish = false",
                ),
            ),
            f"{RUST_ROOT}/ryu-js-ffi/Cargo.toml",
        ),
        _case(
            "python_undesignated_shared",
            f"{PYTHON_ENGINE_ROOT}/optimizer/__init__.py",
            "append",
            "from kamerton_canonical import optimizer as canonical_optimizer\n",
        ),
    ),
    RULE_PACKAGE_REFERENCE: (
        SeededCase(
            "csharp_unrecorded_reference",
            (
                Edit(
                    f"{CSHARP_ROOT}/Kamerton.TensorPack/Kamerton.TensorPack.csproj",
                    "replace",
                    f"{_RUNNER_SUPPORT_REFERENCE}\n    {_CONTRACTS_REFERENCE}",
                    _CONTRACTS_REFERENCE,
                ),
            ),
            f"{CSHARP_ROOT}/Kamerton.TensorPack/Kamerton.TensorPack.csproj",
        ),
        _case(
            "rust_unrecorded_crate",
            f"{RUST_ROOT}/educational/Cargo.toml",
            "append",
            '\n[build-dependencies]\nunrecorded-helper = { path = "../unrecorded-helper" }\n',
        ),
    ),
    RULE_UNCLASSIFIED: (
        _case(
            "csharp_outside_facades",
            f"{_CS}/Stray.cs",
            "write",
            "namespace Kamerton.Educational;\n\npublic sealed class Stray\n{\n}\n",
        ),
        _case("rust_orphan_file", f"{_RS}/orphan.rs", "write", "pub struct Orphan;\n"),
        _case(
            "python_unmapped_module",
            f"{CANONICAL_ROOT}/errors.py",
            "write",
            '"""Unmapped module."""\n',
        ),
        _case(
            "python_dynamic_import",
            f"{PYTHON_ENGINE_ROOT}/runner/__init__.py",
            "append",
            "import importlib\n\nimportlib.import_module(str(object()))\n",
        ),
    ),
    RULE_UNIT_MISSING: (
        _case("registry_undeclared_engine", "spec/engines.json", "write", _ENGINES),
        SeededCase(
            "csharp_empty_facade",
            (Edit(f"{_CS}/diagnostics/DiagnosticsFacade.cs", "delete"),),
            "spec/dotnet-package-layout.json",
        ),
        SeededCase(
            "rust_empty_facade",
            (
                Edit(f"{_RS}/lib.rs", "replace", "", "pub mod diagnostics;\n"),
                Edit(f"{_RS}/diagnostics.rs", "delete"),
            ),
            "spec/rust-package-layout.json",
        ),
        SeededCase(
            "python_empty_facade",
            (Edit(f"{CANONICAL_ROOT}/diagnostics/__init__.py", "delete"),),
            "canonical-reference/src/kamerton_canonical",
        ),
    ),
}


def _apply(root: Path, edit: Edit) -> None:
    path = root / edit.path
    if edit.action == "delete":
        path.unlink()
        return
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    if edit.action == "replace":
        updated = original.replace(edit.replaced, edit.text, 1)
    elif edit.action == "prepend":
        updated = edit.text + original
    elif edit.action == "append":
        updated = original + edit.text
    else:
        updated = edit.text
    if updated == original:
        raise ValueError(f"seed edit did not change {edit.path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated, encoding="utf-8")


def seeded_rule_ids(repository_root: Path, case: SeededCase, fixture_root: Path) -> tuple[str, ...]:
    """Apply one seeded case to a fresh known-good fixture and return the rule IDs it reports."""

    root = write_known_good_fixture(repository_root, fixture_root)
    for edit in case.edits:
        _apply(root, edit)
    findings = check_architecture_edges(root).findings
    if not any(finding.path == case.finding_path for finding in findings):
        return ("NO_FINDING_AT_SEED",)
    return tuple(sorted({finding.rule_id for finding in findings}))


def run_control(repository_root: Path) -> str:
    """Require the known-good fixture to pass with every unit audited."""

    with tempfile.TemporaryDirectory(prefix="kamerton-architecture-edges-") as temporary:
        root = write_known_good_fixture(repository_root, Path(temporary) / "fixture")
        result = check_architecture_edges(root)
    if result.status != "passed" or not result.units:
        observed = result.findings[0].render() if result.findings else "no audited unit"
        raise ValueError(f"architecture-edge clean control failed: {observed}")
    return CONTROL_ID


def run_mutation(repository_root: Path, mutation_id: str, fixture_root: Path) -> str:
    """Return the mutation ID only when every seeded case reports exactly that rule."""

    cases = SEEDED_CASES.get(mutation_id, ())
    if not cases:
        return "NOT_REJECTED"
    for case in cases:
        observed = seeded_rule_ids(repository_root, case, fixture_root / case.case_id)
        if observed != (mutation_id,):
            return "NOT_REJECTED"
    return mutation_id


__all__ = [
    "CHECKER_ID",
    "CONTROL_ID",
    "MUTATION_IDS",
    "SEEDED_CASES",
    "Edit",
    "SeededCase",
    "run_control",
    "run_mutation",
    "seeded_rule_ids",
]

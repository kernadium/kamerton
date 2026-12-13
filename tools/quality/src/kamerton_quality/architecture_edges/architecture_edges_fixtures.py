"""Known-good synthetic repository for the ARCH-001 edge checker's control and mutations.

The fixture carries the repository's own ARCH-001 matrix, changing only the architecture artifact
designations so that one .NET, one Rust, one Python-layout engine and the canonical reference are
each audited. Every applicable facade has a source and only lawful edges, including the qualified
categories, shared packages, the RunnerSupport and ryu-js named exceptions and a test-only Rust
module that imports the runner. The runner deliberately does not import diagnostics, so removing
that facade exercises only the completeness rule.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_smoke.envelope import ENGINE_DOCUMENTATION_FIELDS, JsonObject

from ..gate_registry import load_json_object
from .architecture_edges import check_architecture_edges
from .architecture_edges_codec_identity import bind_fixture_codec_files
from .architecture_edges_ratchet import BASELINE_PATH, baseline_document

CSHARP_ROOT = "src/dotnet"
RUST_ROOT = "src/rust"
PYTHON_ENGINE_ROOT = "src/python/triton/src/kamerton_triton"
CANONICAL_ROOT = "canonical-reference/src/kamerton_canonical"
SYNTHETIC_BASE_COMPONENT_IDS = (
    "benchmark_tui",
    "canonical_reference",
    "docs_site",
    "hardware_limits_native",
    "quality_tools",
    "rust_educational",
    "smoke_harness",
)
_FACADES = (
    "configuration",
    "random_number_generation",
    "data_type",
    "tensorpack",
    "kernels",
    "engine",
    "optimizer",
    "diagnostics",
)
_CSHARP_FOLDERS = {
    "configuration": "Configuration",
    "random_number_generation": "RandomNumberGeneration",
    "data_type": "DataType",
    "kernels": "Kernels",
    "engine": "Engine",
    "optimizer": "Optimizer",
    "diagnostics": "Diagnostics",
    "runner": "Runner",
}
_CSHARP_USES = {
    "configuration": (),
    "random_number_generation": (),
    "data_type": (),
    "kernels": ("Configuration", "DataType"),
    "engine": ("Configuration", "RandomNumberGeneration", "DataType", "Kernels"),
    "optimizer": ("Configuration", "DataType"),
    "diagnostics": ("Configuration",),
    "runner": (
        "Configuration",
        "RandomNumberGeneration",
        "DataType",
        "Kernels",
        "Engine",
        "Optimizer",
    ),
}
_SNAKE = {
    "configuration": "configuration",
    "random_number_generation": "random_number_generation",
    "data_type": "data_type",
    "tensorpack": "tensorpack",
    "kernels": "kernels",
    "engine": "engine",
    "optimizer": "optimizer",
    "diagnostics": "diagnostics",
    "runner": "runner",
}
_PYTHON_USES = {
    "configuration": (),
    "random_number_generation": (),
    "data_type": (),
    "tensorpack": ("data_type",),
    "kernels": ("configuration", "data_type"),
    "engine": ("configuration", "random_number_generation", "data_type", "tensorpack", "kernels"),
    "optimizer": ("configuration", "data_type", "tensorpack"),
    "diagnostics": ("configuration",),
    "runner": ("configuration", "data_type", "kernels", "engine", "optimizer"),
}
_RUST_USES = {
    "configuration": ("ryu_js::Buffer",),
    "data_type": (),
    "random_number_generation": (),
    "kernels": ("crate::configuration::Model", "crate::data_type::Tensor"),
    "engine": (
        "crate::configuration::Model",
        "crate::random_number_generation::Stream",
        "crate::kernels::Kernel",
        "crate::tensorpack::TensorPack",
    ),
    "optimizer": ("crate::data_type::Tensor", "crate::tensorpack::TensorPack"),
    "diagnostics": ("crate::configuration::Model",),
    "runner": (
        "crate::engine::Engine",
        "crate::optimizer::Optimizer",
        "kamerton_contracts::v1::ArtifactReference",
    ),
}


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _json(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def _decision(source_root: Path) -> tuple[dict[str, object], dict[str, str], str]:
    decision = dict(load_json_object(source_root / "spec/decisions/ARCH-001.json"))
    normative = dict(cast(Mapping[str, object], decision["normative_value"]))
    normative["architecture_conformance_artifacts"] = [
        {"path": "spec/dotnet-package-layout.json", "projection_id": "csharp_dotnet"},
        {"path": "spec/python-package-layout.json", "projection_id": "python"},
        {"path": "spec/rust-package-layout.json", "projection_id": "rust"},
    ]
    decision["normative_value"] = normative
    codec_files = bind_fixture_codec_files(decision)
    codecs = cast(list[Mapping[str, object]], normative["allowed_external_codecs"])
    codec_version = cast(str, cast(Mapping[str, object], codecs[0]["package_identity"])["version"])
    return decision, codec_files, codec_version


def _csproj(references: tuple[str, ...], usings: tuple[str, ...] = ()) -> str:
    items = "".join(
        f'    <ProjectReference Include="../{name}/{name}.csproj" />\n' for name in references
    )
    using_items = "".join(f'    <Using Include="{name}" />\n' for name in usings)
    group = f"  <ItemGroup>\n{items}{using_items}  </ItemGroup>\n"
    return f'<Project Sdk="Microsoft.NET.Sdk">\n{group}</Project>\n'


def _csharp_facade(facade: str) -> str:
    folder = _CSHARP_FOLDERS[facade]
    usings = "".join(f"using Kamerton.Educational.{name};\n" for name in _CSHARP_USES[facade])
    extra = "using Kamerton.TensorPack;\n" if facade in {"engine", "optimizer", "runner"} else ""
    body = "    public ArtifactPublicationPlan? Plan { get; init; }\n" if facade == "runner" else ""
    return (
        f"{usings}{extra}\nnamespace Kamerton.Educational.{folder};\n\n"
        f"public sealed class {folder}Facade\n{{\n{body}}}\n"
    )


def _csharp_files() -> dict[str, str]:
    base = f"{CSHARP_ROOT}/Kamerton.Educational"
    files = {
        f"{base}/{folder.lower()}/{folder}Facade.cs": _csharp_facade(facade)
        for facade, folder in _CSHARP_FOLDERS.items()
    }
    files |= {
        f"{CSHARP_ROOT}/Kamerton.Contracts/ArtifactRecord.cs": (
            "namespace Kamerton.Contracts.V1;\n\n"
            "public sealed record ArtifactRecord(string Name);\n"
        ),
        f"{CSHARP_ROOT}/Kamerton.RunnerSupport/ArtifactPublicationPlan.cs": (
            "using Kamerton.Contracts.V1;\n\nnamespace Kamerton.RunnerSupport;\n\n"
            "public sealed class ArtifactPublicationPlan\n{\n"
            "    public ArtifactRecord? Record { get; init; }\n}\n"
        ),
        f"{CSHARP_ROOT}/Kamerton.TensorPack/TensorPackCodec.cs": (
            "using Kamerton.Contracts.V1;\n\nnamespace Kamerton.TensorPack;\n\n"
            "public static class TensorPackCodec\n{\n"
            '    public static ArtifactRecord Encode() => new("tensorpack");\n}\n'
        ),
        f"{CSHARP_ROOT}/Kamerton.Educational.Runner/Program.cs": (
            "namespace Kamerton.Educational.Runner;\n\ninternal static class Program\n{\n"
            "    private static RunnerFacade Create() => new();\n}\n"
        ),
        f"{base}/Kamerton.Educational.csproj": _csproj(
            ("Kamerton.Contracts", "Kamerton.RunnerSupport", "Kamerton.TensorPack"),
            ("Kamerton.RunnerSupport",),
        ),
        f"{CSHARP_ROOT}/Kamerton.Educational.Runner/Kamerton.Educational.Runner.csproj": (
            _csproj(("Kamerton.Educational",))
        ),
        f"{CSHARP_ROOT}/Kamerton.Contracts/Kamerton.Contracts.csproj": _csproj(()),
        f"{CSHARP_ROOT}/Kamerton.RunnerSupport/Kamerton.RunnerSupport.csproj": _csproj(
            ("Kamerton.Contracts",)
        ),
        f"{CSHARP_ROOT}/Kamerton.TensorPack/Kamerton.TensorPack.csproj": _csproj(
            ("Kamerton.Contracts",)
        ),
    }
    return files


def _csharp_layout() -> dict[str, object]:
    base = f"{CSHARP_ROOT}/Kamerton.Educational"
    projects = (
        ("contracts", "Kamerton.Contracts", "shared"),
        ("runner_support", "Kamerton.RunnerSupport", "shared"),
        ("tensorpack", "Kamerton.TensorPack", "shared"),
        ("educational", "Kamerton.Educational", "engine:dotnet_educational"),
        ("educational_runner", "Kamerton.Educational.Runner", "engine:dotnet_educational"),
    )
    edges = {
        "contracts": [],
        "runner_support": ["contracts"],
        "tensorpack": ["contracts"],
        "educational": ["contracts", "runner_support", "tensorpack"],
        "educational_runner": ["educational"],
    }
    facade_paths = [
        {"facade_id": facade, "path": f"{base}/{_CSHARP_FOLDERS[facade].lower()}"}
        for facade in (*_FACADES, "runner")
        if facade != "tensorpack"
    ]
    facade_paths.append({"facade_id": "tensorpack", "path": f"{CSHARP_ROOT}/Kamerton.TensorPack"})
    runner_path = f"{CSHARP_ROOT}/Kamerton.Educational.Runner/Kamerton.Educational.Runner.csproj"
    return {
        "engines": [
            {
                "engine_id": "dotnet_educational",
                "executable": {"project_id": "educational_runner", "project_path": runner_path},
                "facade_paths": facade_paths,
            }
        ],
        "project_dependency_edges": [
            {"may_depend_on_project_ids": value, "owner_project_id": key}
            for key, value in edges.items()
        ],
        "projects": [
            {
                "id": project_id,
                "kind": "production",
                "namespace": name,
                "owner": owner,
                "path": f"{CSHARP_ROOT}/{name}/{name}.csproj",
            }
            for project_id, name, owner in projects
        ],
        "schema": "kamerton.dotnet-package-layout/v1",
    }


def _rust_module(module: str) -> str:
    uses = "".join(f"use {path};\n" for path in _RUST_USES[module])
    name = "".join(part.title() for part in module.split("_"))
    return f"//! Fixture {module} facade.\n\n{uses}\n/// Fixture item.\npub struct {name};\n"


def _rust_files(codec_version: str = "1.0.3") -> dict[str, str]:
    crate = f"{RUST_ROOT}/educational/src"
    modules = list(_RUST_USES)
    library = "".join(f"pub mod {module};\n" for module in modules)
    library += "pub use kamerton_tensorpack as tensorpack;\n\n"
    library += "#[cfg(test)]\nmod test_support;\n"
    files = {f"{crate}/{module}.rs": _rust_module(module) for module in modules}
    return files | {
        f"{crate}/lib.rs": library,
        f"{crate}/main.rs": ("fn main() {\n    let _ = kamerton_educational::runner::Runner;\n}\n"),
        f"{crate}/test_support.rs": "use crate::runner::Runner;\nuse rstest::rstest;\n",
        f"{RUST_ROOT}/Cargo.toml": (
            '[workspace]\nmembers = ["contracts", "educational", "tensorpack"]\n\n'
            f'[workspace.dependencies]\nrstest = "=0.26.1"\nryu-js = "={codec_version}"\n'
        ),
        f"{RUST_ROOT}/contracts/Cargo.toml": '[package]\nname = "kamerton-contracts"\n',
        f"{RUST_ROOT}/contracts/src/lib.rs": "pub mod v1;\n",
        f"{RUST_ROOT}/contracts/src/v1.rs": "/// Fixture record.\npub struct ArtifactReference;\n",
        f"{RUST_ROOT}/tensorpack/Cargo.toml": (
            '[package]\nname = "kamerton-tensorpack"\n\n[dependencies]\n'
            'kamerton-contracts = { path = "../contracts" }\n'
        ),
        f"{RUST_ROOT}/tensorpack/src/lib.rs": (
            "use kamerton_contracts::v1::ArtifactReference;\n\n/// Fixture codec.\n"
            "pub struct TensorPack;\n"
        ),
        f"{RUST_ROOT}/educational/Cargo.toml": (
            '[package]\nname = "kamerton-educational"\n\n'
            "[dependencies]\nryu-js.workspace = true\n"
            'kamerton-contracts = { path = "../contracts" }\n'
            'kamerton-tensorpack = { path = "../tensorpack" }\n\n'
            "[dev-dependencies]\nrstest.workspace = true\n"
        ),
    }


def _rust_layout() -> dict[str, object]:
    crates = (
        ("kamerton-contracts", "contracts", "shared"),
        ("kamerton-educational", "educational", "engine:rust_educational"),
        ("kamerton-tensorpack", "tensorpack", "shared"),
    )
    return {
        "crates": [
            {
                "crate_name": name,
                "manifest_path": f"{RUST_ROOT}/{folder}/Cargo.toml",
                "owner": owner,
                "production_root": f"{RUST_ROOT}/{folder}/src",
            }
            for name, folder, owner in crates
        ],
        "engine_id": "rust_educational",
        "schema": "kamerton.rust-package-layout/v1",
        "workspace_manifest_path": f"{RUST_ROOT}/Cargo.toml",
    }


def _python_module(package: str, concern: str, extra: tuple[str, ...] = ()) -> str:
    lines = [f"from {package} import {name}\n" for name in _PYTHON_USES[concern]]
    lines.extend(f"{line}\n" for line in extra)
    return f'"""Fixture {concern} concern."""\n\n{"".join(lines)}'


def _python_files() -> dict[str, str]:
    canonical = {
        f"{CANONICAL_ROOT}/{concern}/__init__.py": _python_module("kamerton_canonical", concern)
        for concern in _PYTHON_USES
    }
    engine_extra = {
        "configuration": ("from kamerton_canonical import configuration as shared_config",),
        "kernels": ("from kamerton_triton import _internal",),
    }
    engine = {
        f"{PYTHON_ENGINE_ROOT}/{concern}/__init__.py": _python_module(
            "kamerton_triton", concern, engine_extra.get(concern, ())
        )
        for concern in _PYTHON_USES
    }
    adapter = (
        '"""Fixture backend adapter."""\n\nimport torch\n\nfrom kamerton_triton import kernels\n'
    )
    return (
        canonical
        | engine
        | {
            f"{CANONICAL_ROOT}/__init__.py": '"""Fixture canonical root."""\n',
            f"{PYTHON_ENGINE_ROOT}/__init__.py": '"""Fixture engine root."""\n',
            f"{PYTHON_ENGINE_ROOT}/_internal/__init__.py": adapter,
            "src/python/triton/pyproject.toml": '[project]\nname = "kamerton-triton"\n',
        }
    )


def _python_layout() -> dict[str, object]:
    return {
        "engines": [
            {
                "backend_adapter_paths": [f"{PYTHON_ENGINE_ROOT}/_internal"],
                "backend_id": "gpu_triton",
                "device_id": "hip_gpu0",
                "engine_id": "python_triton",
                "executable": {"project_path": "src/python/triton/pyproject.toml"},
                "facade_paths": [
                    {"facade_id": facade, "path": f"{PYTHON_ENGINE_ROOT}/{_SNAKE[facade]}"}
                    for facade in (*_FACADES, "runner")
                ],
                "package": {
                    "import_package": "kamerton_triton",
                    "production_root": PYTHON_ENGINE_ROOT,
                },
                "provider_id": "project_owned_triton",
                "target_id": "gpu",
                "target_identity_scheme": "torch_gcn_arch_name",
            }
        ],
        "schema": "kamerton.python-package-layout/v1",
        "shared_python_designation": {
            "designated_modules": ["kamerton_canonical", "kamerton_canonical.configuration"]
        },
    }


def fixture_engine_row(engine_id: str, *, status: str = "preview") -> JsonObject:
    """Return one status-bearing engine-registry row referencing README.md."""

    return {
        "engine_id": engine_id,
        "status": status,
        "documentation": dict.fromkeys(ENGINE_DOCUMENTATION_FIELDS, "README.md"),
    }


def write_known_good_fixture(source_root: Path, fixture_root: Path) -> Path:
    """Write the complete known-good fixture repository and return its root."""

    root = fixture_root.resolve()
    decision, codec_files, codec_version = _decision(source_root.resolve())
    _write(root, "README.md", "Fixture engine documentation.\n")
    _write(root, "spec/decisions/ARCH-001.json", _json(decision))
    _write(
        root,
        "spec/engines.json",
        _json(
            {
                "engines": [
                    fixture_engine_row("dotnet_educational"),
                    fixture_engine_row("python_triton"),
                    fixture_engine_row("rust_educational"),
                ]
            }
        ),
    )
    _write(root, "spec/dotnet-package-layout.json", _json(_csharp_layout()))
    _write(root, "spec/rust-package-layout.json", _json(_rust_layout()))
    _write(root, "spec/python-package-layout.json", _json(_python_layout()))
    all_files = _csharp_files() | _rust_files(codec_version) | _python_files() | codec_files
    for relative, text in all_files.items():
        _write(root, relative, text)
    (root / "tools").mkdir(exist_ok=True)
    return root


def write_known_good_gate_fixture(source_root: Path, fixture_root: Path) -> Path:
    """Bind the existing synthetic lawful tree to an explicit synthetic ratchet baseline."""

    root = write_known_good_fixture(source_root, fixture_root)
    result = check_architecture_edges(root)
    assert result.status == "passed", result.findings
    _write(root, str(BASELINE_PATH), _json(baseline_document(result.identities, "b" * 40)))
    return root


__all__ = [
    "CANONICAL_ROOT",
    "CSHARP_ROOT",
    "PYTHON_ENGINE_ROOT",
    "RUST_ROOT",
    "SYNTHETIC_BASE_COMPONENT_IDS",
    "fixture_engine_row",
    "write_known_good_fixture",
    "write_known_good_gate_fixture",
]

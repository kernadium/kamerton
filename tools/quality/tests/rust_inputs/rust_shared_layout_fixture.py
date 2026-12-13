"""Shared serial-layout test fixtures for the existing Rust ownership and architecture controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from kamerton_quality.architecture_edges.architecture_edges_model import (
    DependencyMatrix,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_rust_units import (
    RUST_ENGINE_MODULE_ROLES,
    audit_rust_layout,
)
from kamerton_quality.architecture_edges.architecture_edges_units import LayoutInput, UnitAudit
from kamerton_quality.coverage_rust import coverage_rust, coverage_rust_input, coverage_rust_roots

_REPOSITORY = Path(__file__).resolve().parents[4]


def _write(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _layout(extra_engines: tuple[str, ...] = ()) -> dict[str, object]:
    engine_crates = {
        "educational": "rust_educational",
        **{coverage_rust_roots.RUST_ENGINE_CRATES[engine]: engine for engine in extra_engines},
    }
    roles = {
        "configuration": "configuration",
        "determinism": "random_number_generation",
        "diagnostics": "diagnostics",
        "dtypes": "data_type",
        "tensorpack": "tensorpack",
    }
    additions: set[str] = set()
    if "rust_optimized" in extra_engines:
        roles.update(host_optimizer="optimizer", host_parameters="engine", host_runner="runner")
        additions.update(
            ("host_optimizer", "host_parameters", "host_runner", "native_inputs", "ryu-js-ffi")
        )
    return {
        "schema": "kamerton.rust-package-layout/v1",
        "projection_id": "rust",
        "workspace_manifest_path": "src/rust/Cargo.toml",
        "engines": [
            {"engine_id": engine, "module_roles": dict(RUST_ENGINE_MODULE_ROLES)}
            for engine in sorted(engine_crates.values())
        ],
        "test_roots": [f"src/rust/{crate}/tests" for crate in engine_crates],
        "crates": [
            {
                "crate_name": f"kamerton-{crate.replace('_', '-')}",
                "manifest_path": f"src/rust/{crate}/Cargo.toml",
                "production_root": f"src/rust/{crate}/src",
                "owner": f"engine:{engine_crates[crate]}" if crate in engine_crates else "shared",
                **({"facade_id": roles[crate]} if crate in roles else {}),
            }
            for crate in sorted(
                {*coverage_rust_roots.RUST_EDUCATIONAL_CRATES, *engine_crates, *additions}
            )
        ],
    }


def _write_crate(root: Path, crate: str) -> None:
    build = (
        'build="../runner_support/build_support/rustc_identity.rs"\n'
        if crate == "educational"
        else 'build="src/build.rs"\n'
        if crate in {"cubecl", "burn"}
        else ""
    )
    _write(
        root,
        f"src/rust/{crate}/Cargo.toml",
        f'[package]\nname="kamerton-{crate.replace("_", "-")}"\n{build}',
    )
    _write(root, f"src/rust/{crate}/src/lib.rs", "pub struct Value;\n")
    if crate in {"cubecl", "burn"}:
        _write(
            root,
            f"src/rust/{crate}/src/build.rs",
            '#[path="../../runner_support/build_support/llvm_bundle.rs"]\n'
            "mod llvm_bundle;\nfn main() { llvm_bundle::verify(); }\n",
        )


def _fixture(root: Path, extra_engines: tuple[str, ...] = ()) -> Path:
    engine_roots = {
        f"src/rust/{coverage_rust_roots.RUST_ENGINE_CRATES[engine]}/src": f"engine:{engine}"
        for engine in ("rust_educational", *extra_engines)
    }
    _write(root, "spec/rust-package-layout.json", json.dumps(_layout(extra_engines)))
    rows = cast(list[dict[str, str]], _layout(extra_engines)["crates"])
    crates = sorted(row["production_root"].split("/")[2] for row in rows)
    _write(
        root,
        "src/rust/Cargo.toml",
        "[workspace]\nmembers = " + json.dumps(crates) + "\n",
    )
    for crate in crates:
        _write_crate(root, crate)
    _write(
        root,
        "src/rust/educational/src/lib.rs",
        "\n".join(f"pub mod {name};" for name in RUST_ENGINE_MODULE_ROLES) + "\n",
    )
    for name in RUST_ENGINE_MODULE_ROLES:
        _write(root, f"src/rust/educational/src/{name}.rs", "use std::mem;\n")
    _write(
        root,
        coverage_rust_roots.BUILD_HOST_PATH,
        'fn main() { let _ = std::env::var("TARGET"); }\n',
    )
    if extra_engines:
        _write(
            root,
            coverage_rust_roots.NATIVE_LLVM_BUILD_HOST_PATH,
            'pub fn verify() { let _ = std::env::var("XDG_DATA_HOME"); }\n',
        )
    for relative in coverage_rust_roots.input_paths(root):
        if not (root / relative).exists():
            _write(root, relative, "fixture input\n")
    _write(root, coverage_rust.RUST_NONREPORTABLE_PATH, '{"files":[],"revision":1}\n')
    _write(root, "spec/canonical-reference-status.json", "{}")
    paths = [
        "canonical-reference/src/kamerton_canonical",
        "src/rust/contracts/src",
        "src/rust/cryptography/src",
        "src/rust/educational/src",
        "src/rust/tensorpack/src",
        *coverage_rust_roots.RUST_EDUCATIONAL_SHARED_ADDITIONS,
        *engine_roots,
        *(
            f"src/rust/{crate}/src"
            for crate in crates
            if crate
            in {"host_optimizer", "host_parameters", "host_runner", "native_inputs", "ryu-js-ffi"}
        ),
        "tools/quality/src/kamerton_quality",
        "tools/test-harness/src/kamerton_benchmark",
        "tools/test-harness/src/kamerton_smoke",
    ]
    entries = [
        {
            "path": path,
            "owner": engine_roots.get(path, "shared"),
        }
        for path in sorted(set(paths))
    ]
    _write(
        root,
        "spec/source-ownership.json",
        json.dumps({"entries": entries, "ownership_model": "longest_prefix", "revision": 1}),
    )
    return root


def _census(
    root: Path, decision: dict[str, object] | None = None
) -> coverage_rust.RustCoverageCensus:
    return coverage_rust_input.build_census(
        root,
        root / "spec/source-ownership.json",
        coverage_rust_roots.shared_layout_engines(root / "spec/rust-package-layout.json"),
        decision,
    )


def _units(
    root: Path, registered: frozenset[str] = frozenset({"rust_educational"})
) -> tuple[DependencyMatrix, tuple[UnitAudit, ...]]:
    decision = json.loads((_REPOSITORY / "spec/decisions/ARCH-001.json").read_text())
    codec = decision["normative_value"]["allowed_external_codecs"][0]
    codec["permitted_owners"] = ["configuration", "shared:kamerton-contracts"]
    codec["dependency_edge"]["from_owner"] = "shared:kamerton-contracts"
    matrix = load_dependency_matrix(decision)
    layout = json.loads((root / "spec/rust-package-layout.json").read_text())
    return matrix, tuple(
        audit_rust_layout(
            LayoutInput(
                root,
                layout,
                "spec/rust-package-layout.json",
                registered,
                decision,
                matrix,
            )
        )
    )

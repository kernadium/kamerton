"""Exact serial Rust root/input followers; single-crate v1 stays unchanged until v2 is selected."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kamerton_build.strict_json import load_unique_json

BASE_CRATES = ("contracts", "cryptography", "educational", "tensorpack")
BASE_INPUT_PATHS = (
    "src/rust/.cargo/config.toml",
    "src/rust/Cargo.lock",
    "src/rust/Cargo.toml",
    "src/rust/contracts/Cargo.toml",
    "src/rust/cryptography/Cargo.toml",
    "src/rust/educational/Cargo.toml",
    "src/rust/tensorpack/Cargo.toml",
    "src/rust/rust-toolchain.toml",
)
RUST_EDUCATIONAL_CRATES = (
    "configuration",
    "contracts",
    "cryptography",
    "determinism",
    "diagnostics",
    "dtypes",
    "educational",
    "runner_support",
    "tensorpack",
)
RUST_ENGINE_CRATES = {
    "rust_educational": "educational",
    "rust_cubecl": "cubecl",
    "rust_burn": "burn",
    "rust_optimized": "optimized",
}
HOST_CRATES = ("host_optimizer", "host_parameters", "host_runner")
WASM_AUXILIARY_CRATE: dict[str, object] = {
    "crate_name": "kamerton-wasm",
    "manifest_path": "src/rust/wasm/Cargo.toml",
    "lock_path": "src/rust/wasm/Cargo.lock",
    "production_root": "src/rust/wasm/src",
    "owner": "shared",
    "coverage_features": ["educational", "optimized"],
}
_SERIAL_ENGINE_CUTS = (
    frozenset({"rust_educational"}),
    frozenset({"rust_educational", "rust_cubecl"}),
    frozenset({"rust_educational", "rust_cubecl", "rust_burn"}),
    frozenset(RUST_ENGINE_CRATES),
)
BUILD_HOST_PATH = "src/rust/runner_support/build_support/rustc_identity.rs"
NATIVE_LLVM_BUILD_HOST_PATH = "src/rust/runner_support/build_support/llvm_bundle.rs"
RUST_EDUCATIONAL_PRODUCTION_ROOTS = tuple(
    sorted(
        (
            *(f"src/rust/{crate}/src" for crate in RUST_EDUCATIONAL_CRATES),
            "src/rust/runner_support/build_support",
        )
    )
)
RUST_EDUCATIONAL_SHARED_ADDITIONS = (
    "src/rust/configuration/src",
    "src/rust/determinism/src",
    "src/rust/diagnostics/src",
    "src/rust/dtypes/src",
    "src/rust/runner_support",
)
RUST_EDUCATIONAL_INPUT_PATHS = tuple(
    sorted(
        (
            "src/rust/.cargo/config.toml",
            "src/rust/Cargo.lock",
            "src/rust/Cargo.toml",
            *(f"src/rust/{crate}/Cargo.toml" for crate in RUST_EDUCATIONAL_CRATES),
            BUILD_HOST_PATH,
            "src/rust/rust-toolchain.toml",
            "spec/rust-package-layout.json",
        )
    )
)


@dataclass(frozen=True, slots=True)
class SharedTestSupport:
    """Designated test-only source, still included in the instrumented denominator."""

    root: str
    files: tuple[str, ...]
    consumers: tuple[str, ...]


def shared_test_support(document: Mapping[str, object]) -> tuple[SharedTestSupport, ...]:
    """Read the approved judge-only comparison designation; absence admits nothing."""

    rows = document.get("shared_test_support", [])
    if rows == []:
        return ()
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Rust shared test support designation differs")
    row = rows[0]
    root = "src/rust/test_support"
    consumers = row.get("consumers")
    files = row.get("files")
    if (
        set(row) != {"root", "owner", "consumers", "files", "test_only", "coverage_classification"}
        or row.get("root") != root
        or row.get("owner") != "shared"
        or not isinstance(consumers, list)
        or not consumers
        or not all(isinstance(consumer, str) for consumer in consumers)
        or row.get("test_only") is not True
        or row.get("coverage_classification") != "instrumented_support"
        or not isinstance(files, list)
        or not files
        or not all(isinstance(path, str) for path in files)
    ):
        raise ValueError("Rust shared test support ownership or classification differs")
    if consumers != sorted(set(consumers)) or not set(consumers).issubset(RUST_ENGINE_CRATES):
        raise ValueError("Rust shared test support consumer census differs")
    if files != sorted(set(files)) or any(
        not path.startswith(f"{root}/")
        or not path.endswith(".rs")
        or Path(path).as_posix() != path
        or ".." in Path(path).parts
        for path in files
    ):
        raise ValueError("Rust shared test support file census differs")
    engines = document.get("engines")
    engine_ids = (
        {row.get("engine_id") for row in engines if isinstance(row, dict)}
        if isinstance(engines, list)
        else set()
    )
    test_roots = document.get("test_roots")
    if (
        not set(consumers).issubset(engine_ids)
        or not isinstance(test_roots, list)
        or root not in test_roots
    ):
        raise ValueError("Rust shared test support consumers or test root are not designated")
    return (SharedTestSupport(root, tuple(files), tuple(consumers)),)


def test_support_roots(repository_root: Path) -> tuple[str, ...]:
    """Return only authenticated-layout support roots, without excluding their executable code."""

    document = load_unique_json(repository_root / "spec/rust-package-layout.json")
    if not isinstance(document, Mapping):
        raise ValueError("Rust layout must be an object")
    return tuple(row.root for row in shared_test_support(document))


def shared_support_owners(repository_root: Path) -> dict[str, str]:
    """Preserve single-crate selection; native support is owned once by the shared family."""
    if not shared_layout_engines(repository_root / "spec/rust-package-layout.json"):
        return {}
    return dict.fromkeys(test_support_roots(repository_root), "shared")


def shared_layout_engines(layout_path: Path) -> tuple[str, ...]:
    """Read exact serial Rust v2 shapes, including the inert proposed rust_optimized follower."""

    if layout_path.is_symlink():
        raise ValueError("Rust layout is not a regular file")
    if not layout_path.exists():
        return ()
    document = load_unique_json(layout_path)
    if not isinstance(document, Mapping):
        raise ValueError("Rust layout must be an object")
    schema = document.get("schema")
    if schema != "kamerton.rust-package-layout/v1":
        raise ValueError("Rust layout schema is not supported")
    if "engine_id" in document and "engines" not in document:
        return ()
    engines, rows = document.get("engines"), document.get("crates")
    if not isinstance(engines, list):
        raise ValueError("Rust coverage layout is not a serial engine census")
    names = [row.get("engine_id") if isinstance(row, dict) else None for row in engines]
    if (
        not all(isinstance(name, str) for name in names)
        or len(names) != len(set(names))
        or frozenset(names) not in _SERIAL_ENGINE_CUTS
    ):
        raise ValueError("Rust coverage layout is not a serial engine census")
    selected = tuple(sorted(str(name) for name in names))
    _require_crates(rows, selected)
    return selected


def _selected_crates(
    engines: tuple[str, ...],
    formatter: bool = False,
    native_inputs: bool = False,
    device_support: bool = False,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                *RUST_EDUCATIONAL_CRATES,
                *(RUST_ENGINE_CRATES[engine] for engine in engines),
                *(("ryu-js-ffi",) if formatter else ()),
                *(("native_inputs",) if native_inputs else ()),
                *(("device_support",) if device_support else ()),
                *(HOST_CRATES if "rust_optimized" in engines else ()),
            }
        )
    )


def _require_crates(rows: object, engines: tuple[str, ...]) -> tuple[str, ...]:
    formatter = isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("crate_name") == "kamerton-ryu-js-ffi" for row in rows
    )
    native_inputs = isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("crate_name") == "kamerton-native-inputs" for row in rows
    )
    device_support = isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("crate_name") == "kamerton-device-support" for row in rows
    )
    if native_inputs and not {"rust_burn", "rust_cubecl"}.issubset(engines):
        raise ValueError("Rust native-input crate requires both native engine owners")
    if device_support and not {"rust_burn", "rust_cubecl"}.issubset(engines):
        raise ValueError("Rust device-support crate requires both native engine owners")
    if "rust_optimized" in engines and not (formatter and native_inputs):
        raise ValueError("Rust rust_optimized requires the complete current native crate census")
    crates = _selected_crates(engines, formatter, native_inputs, device_support)
    if not isinstance(rows, list) or len(rows) != len(crates):
        raise ValueError("Rust coverage layout is not the selected serial crate census")
    observed = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Rust crate row must be an object")
        observed.append(
            (
                row.get("crate_name"),
                row.get("manifest_path"),
                row.get("production_root"),
                row.get("owner"),
            )
        )
    expected = [
        (
            f"kamerton-{crate.replace('_', '-')}",
            f"src/rust/{crate}/Cargo.toml",
            f"src/rust/{crate}/src",
            next(
                (f"engine:{engine}" for engine in engines if RUST_ENGINE_CRATES[engine] == crate),
                "shared",
            ),
        )
        for crate in crates
    ]
    if sorted(observed, key=str) != sorted(expected, key=str):
        raise ValueError("Rust coverage layout crate paths or owners differ")
    return crates


def crate_names(repository_root: Path) -> tuple[str, ...]:
    """Return the single selected exact crate census, never all Cargo workspace members."""

    engines = shared_layout_engines(repository_root / "spec/rust-package-layout.json")
    if not engines:
        return BASE_CRATES
    manifest = repository_root / "src/rust/Cargo.toml"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Rust workspace manifest is not regular")
    workspace = tomllib.loads(manifest.read_text(encoding="utf-8")).get("workspace")
    members = workspace.get("members") if isinstance(workspace, dict) else None
    layout = load_unique_json(repository_root / "spec/rust-package-layout.json")
    if not isinstance(layout, Mapping):
        raise ValueError("Rust layout must be an object")
    selected = _require_crates(layout.get("crates"), engines)
    if not isinstance(members, list) or sorted(members, key=str) != list(selected):
        raise ValueError("Rust workspace members differ from the selected serial crate census")
    return selected


def production_roots(repository_root: Path) -> tuple[str, ...]:
    """Include consumed build-host source explicitly in each selected serial Rust census."""

    crates = crate_names(repository_root)
    roots = [f"src/rust/{crate}/src" for crate in crates]
    if "runner_support" in crates:
        roots.append("src/rust/runner_support/build_support")
    if crates != BASE_CRATES:
        roots.extend(test_support_roots(repository_root))
        roots.extend(row["production_root"] for row in auxiliary_crates(repository_root))
    return tuple(sorted(roots))


def input_paths(repository_root: Path) -> tuple[str, ...]:
    """Bind exact selected manifests and consumed compiler inputs for each serial cut."""

    crates = crate_names(repository_root)
    if crates == BASE_CRATES:
        return BASE_INPUT_PATHS
    inputs = {
        *RUST_EDUCATIONAL_INPUT_PATHS,
        *(f"src/rust/{crate}/Cargo.toml" for crate in crates),
    }
    if "cubecl" in crates:
        inputs.add("src/rust/cubecl/LLVM-BUNDLE.md")
        inputs.add(NATIVE_LLVM_BUILD_HOST_PATH)
    for row in auxiliary_crates(repository_root):
        inputs.update((row["manifest_path"], row["lock_path"]))
    return tuple(sorted(inputs))


def auxiliary_crates(repository_root: Path) -> tuple[dict[str, str], ...]:
    """Admit the standalone shell explicitly, without adding a native workspace member."""
    layout_path = repository_root / "spec/rust-package-layout.json"
    if layout_path.is_symlink():
        raise ValueError("Rust layout is not a regular file")
    layout = load_unique_json(layout_path)
    if not isinstance(layout, Mapping):
        raise ValueError("Rust layout must be an object")
    rows = layout.get("auxiliary_crates", [])
    if rows == []:
        if (repository_root / "src/rust/wasm").exists():
            raise ValueError("Rust standalone WASM sources have no auxiliary crate declaration")
        return ()
    if rows != [WASM_AUXILIARY_CRATE]:
        raise ValueError("Rust auxiliary crate identity or exclusive feature census differs")
    manifest = repository_root / "src/rust/wasm/Cargo.toml"
    lock = repository_root / "src/rust/wasm/Cargo.lock"
    if any(
        path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path
        for path in (manifest, lock)
    ):
        raise ValueError("Rust auxiliary manifest or lock is not regular")
    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    if (
        document.get("workspace") != {}
        or document.get("package", {}).get("name") != "kamerton-wasm"
        or document.get("features")
        != {
            "default": ["educational"],
            "educational": ["dep:kamerton-educational"],
            "optimized": ["dep:kamerton-optimized"],
        }
    ):
        raise ValueError("Rust auxiliary standalone workspace or feature identity differs")
    return ({key: value for key, value in rows[0].items() if isinstance(value, str)},)


def require_cov_roots(repository_root: Path, decision: Mapping[str, object]) -> None:
    """Reject drift between authenticated COV roots and the actually collected layout census."""

    denominator = decision.get("denominator")
    rust = denominator.get("rust") if isinstance(denominator, Mapping) else None
    roots = rust.get("production_roots") if isinstance(rust, Mapping) else None
    if roots != list(production_roots(repository_root)):
        raise ValueError("Rust COV production roots differ from the selected layout census")

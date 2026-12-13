"""Benchmark-owned Python runtime contracts, stdlib fact queries and producer assembly."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

from ..comparison.identity import PINNED_TORCH_VERSION, PYTORCH_ENGINE_ID
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    sha256_bytes,
)

_PYTHON_MAJOR_MINOR = (3, 14)
_CPYTHON_VERSION = re.compile(
    rf"^{_PYTHON_MAJOR_MINOR[0]}\.{_PYTHON_MAJOR_MINOR[1]}\.(?:0|[1-9][0-9]*)(?:(?:a|b|rc)[0-9]+)?\Z",
    flags=re.ASCII,
)


@dataclass(frozen=True, slots=True)
class InterpretedRouteContract:
    """Fixed benchmark-owned runtime expectations for one interpreted Python engine."""

    engine_id: str
    projection_id: str
    launch_suffix: tuple[str, ...]
    source_roots: tuple[str, ...]
    lock_paths: tuple[str, ...]
    runtime_packages: tuple[str, ...]
    device_package_prefixes: tuple[str, ...]
    runtime_check: str | None
    build_absence_reason: str

    def expected_implementation(self) -> JsonObject:
        registered = self.engine_id != PYTORCH_ENGINE_ID
        return {
            "projection_id": self.projection_id,
            "family_id": self.engine_id,
            "engine_id": self.engine_id if registered else None,
            "registered": registered,
        }

    def expected_build_artifacts(self) -> JsonObject:
        return {
            "files": [],
            "absence_reason": self.build_absence_reason,
        }


INTERPRETED_ROUTE_CONTRACTS: dict[str, InterpretedRouteContract] = {
    "python_jax": InterpretedRouteContract(
        engine_id="python_jax",
        projection_id="python",
        launch_suffix=("-m", "kamerton_jax.runner"),
        source_roots=(
            "canonical-reference/src",
            "src/python/jax/src",
            "src/python/shared/src",
        ),
        lock_paths=(
            "requirements/python_jax-rocm-runtime.lock.txt",
            "requirements/quality.lock.txt",
        ),
        runtime_packages=(
            "jax",
            "jax-rocm10-pjrt",
            "jax-rocm10-plugin",
            "jaxlib",
            "ml-dtypes",
            "numpy",
            "opt-einsum",
            "rfc8785",
            "scipy",
        ),
        device_package_prefixes=(),
        runtime_check="jax",
        build_absence_reason=(
            "Interpreted Python application with runtime JAX JIT; "
            "no persisted application build artifact."
        ),
    ),
    "python_iree": InterpretedRouteContract(
        engine_id="python_iree",
        projection_id="stablehlo_iree",
        launch_suffix=("-m", "kamerton_iree.runner"),
        source_roots=(
            "canonical-reference/src",
            "src/python/iree/src",
            "src/python/shared/src",
        ),
        lock_paths=(
            "requirements/python_iree-runtime.lock.txt",
            "requirements/quality.lock.txt",
        ),
        runtime_packages=(
            "iree-base-compiler",
            "iree-base-runtime",
            "ml-dtypes",
            "numpy",
            "rfc8785",
        ),
        device_package_prefixes=(),
        runtime_check=None,
        build_absence_reason=(
            "Interpreted private python_iree application; per-invocation StableHLO/VMFB "
            "and actual HAL identities remain in the owned route records."
        ),
    ),
    "python_triton": InterpretedRouteContract(
        engine_id="python_triton",
        projection_id="python",
        launch_suffix=("-m", "kamerton_triton.runner"),
        source_roots=(
            "canonical-reference/src",
            "src/python/shared/src",
            "src/python/triton/src",
        ),
        lock_paths=("requirements/python_triton-test-support.lock.txt",),
        runtime_packages=(
            "numpy",
            "rfc8785",
            "rocm",
            "rocm-bootstrap",
            "rocm-sdk-core",
            "rocm-sdk-libraries",
            "torch",
            "triton",
        ),
        device_package_prefixes=("amd-torch-device-", "rocm-sdk-device-"),
        runtime_check="torch_hip",
        build_absence_reason=(
            "Interpreted Python application with runtime Triton JIT; "
            "no persisted application build artifact."
        ),
    ),
}


# The same pinned ROCm SDK runs the eager comparator; the package, source and producer differ.
INTERPRETED_ROUTE_CONTRACTS[PYTORCH_ENGINE_ID] = replace(
    INTERPRETED_ROUTE_CONTRACTS["python_triton"],
    engine_id=PYTORCH_ENGINE_ID,
    launch_suffix=("-m", "kamerton_pytorch"),
    source_roots=("canonical-reference/src", "src/python/pytorch/src", "src/python/shared/src"),
    lock_paths=("requirements/python_triton-rocm-runtime.lock.txt",),
    build_absence_reason="Eager PyTorch uses installed operations; no application build artifact.",
)


def interpreted_route_contract(engine_id: str) -> InterpretedRouteContract:
    contract = INTERPRETED_ROUTE_CONTRACTS.get(engine_id)
    if contract is None:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "interpreted route contract is unavailable")
    return contract


def build_runtime_query_script(contract: InterpretedRouteContract) -> str:
    """Build an engine-free interpreter metadata probe using benchmark-owned package lists."""
    lines = [
        "import importlib.metadata, json, platform, sys",
        (
            "if platform.python_implementation() != 'CPython' "
            f"or sys.version_info[:2] != {_PYTHON_MAJOR_MINOR!r}:"
        ),
        "    raise RuntimeError('CPython 3.14 runtime required')",
        f"required = {contract.runtime_packages!r}",
        "versions = {name: importlib.metadata.version(name) for name in required}",
    ]
    if contract.device_package_prefixes:
        lines.extend(
            [
                f"prefixes = {contract.device_package_prefixes!r}",
                "installed = {",
                "    str(dist.metadata['Name']).lower().replace('_', '-')",
                "    for dist in importlib.metadata.distributions()",
                "    if dist.metadata['Name']",
                "}",
                (
                    "device_pkgs = tuple(sorted("
                    "name for name in installed if name.startswith(prefixes)))"
                ),
                (
                    "if not all("
                    "any(name.startswith(prefix) for name in device_pkgs) "
                    "for prefix in prefixes):"
                ),
                "    raise RuntimeError('required ROCm device package missing')",
                "for name in device_pkgs:",
                "    versions[name] = importlib.metadata.version(name)",
            ]
        )
    if contract.runtime_check == "jax":
        lines.extend(
            [
                "import jax",
                "if jax.__version__ != versions['jax']:",
                "    raise RuntimeError('executed JAX version differs from metadata')",
            ]
        )
    elif contract.runtime_check == "torch_hip":
        lines.extend(
            [
                "import torch",
                "hip = torch.version.hip",
                (
                    "if str(torch.__version__) != versions['torch'] "
                    "or type(hip) is not str or not hip:"
                ),
                "    raise RuntimeError('executed Torch or HIP version differs from metadata')",
                "versions['HIP'] = hip",
            ]
        )
    lines.extend(
        [
            "versions['CPython'] = platform.python_version()",
            "packages = [{'name': name, 'version': versions[name]} for name in sorted(required)]",
            (
                "toolchain = [{'name': name, 'version': version} "
                "for name, version in sorted(versions.items())]"
            ),
            (
                "print(json.dumps({'packages': packages, 'toolchain': toolchain}, "
                "sort_keys=True, separators=(',', ':')))"
            ),
        ]
    )
    return "\n".join(lines)


def _validated_name_version_rows(
    values: list[JsonValue], description: str
) -> tuple[list[JsonValue], dict[str, str]]:
    mapping: dict[str, str] = {}
    ordered_names: list[str] = []
    for item in values:
        row = require_object(item, description)
        require_exact_fields(row, frozenset({"name", "version"}), description)
        name = require_string(row["name"], f"{description} name")
        version = require_string(row["version"], f"{description} version")
        if not name or not version or name in mapping:
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", f"{description} is malformed")
        mapping[name] = version
        ordered_names.append(name)
    if ordered_names != sorted(ordered_names):
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", f"{description} must be sorted by name")
    return values, mapping


def verify_observed_runtime_facts(
    engine_id: str, document: JsonObject
) -> tuple[list[JsonValue], list[JsonValue]]:
    """Validate interpreter-observed packages and toolchain against the benchmark's fixed list."""
    contract = interpreted_route_contract(engine_id)
    require_exact_fields(document, frozenset({"packages", "toolchain"}), "runtime facts")
    packages, package_map = _validated_name_version_rows(
        require_array(document["packages"], "observed packages"), "observed package"
    )
    toolchain, toolchain_map = _validated_name_version_rows(
        require_array(document["toolchain"], "observed toolchain"), "observed toolchain"
    )
    expected_packages = set(contract.runtime_packages)
    if set(package_map) != expected_packages:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "observed packages differ from benchmark contract"
        )
    if engine_id == PYTORCH_ENGINE_ID and package_map["torch"] != PINNED_TORCH_VERSION:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "comparison executed a different Torch version"
        )
    for name, version in package_map.items():
        if toolchain_map.get(name) != version:
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "package version lacks matching toolchain entry"
            )
    required_extras = {"CPython"} | ({"HIP"} if contract.runtime_check == "torch_hip" else set())
    if not required_extras.issubset(toolchain_map):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "required runtime version entry is absent from toolchain"
        )
    if _CPYTHON_VERSION.fullmatch(toolchain_map["CPython"]) is None:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY",
            f"CPython {_PYTHON_MAJOR_MINOR[0]}.{_PYTHON_MAJOR_MINOR[1]} runtime version required",
        )
    device_names = set(toolchain_map) - expected_packages - required_extras
    if any(not name.startswith(contract.device_package_prefixes) for name in device_names):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "unexpected toolchain package outside benchmark contract"
        )
    for prefix in contract.device_package_prefixes:
        if not any(name.startswith(prefix) for name in device_names):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "required device package prefix missing from toolchain"
            )
    return packages, toolchain


def assemble_interpreted_producer(
    root: Path, engine_id: str, source: JsonObject, toolchain: list[JsonValue]
) -> JsonObject:
    """Assemble the benchmark-expected producer document from repository and runtime facts."""
    contract = interpreted_route_contract(engine_id)
    lock_files: list[JsonValue] = []
    for lock_path in contract.lock_paths:
        target = root / lock_path
        if not target.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
            raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime lock traverses outside root")
        lock_files.append({"path": lock_path, "sha256": sha256_bytes(read_regular_file(target))})
    return {
        "implementation": contract.expected_implementation(),
        "source": {
            "commit": source["source_commit"],
            "tree": source["source_tree"],
            "roots": list(contract.source_roots),
        },
        "toolchain": toolchain,
        "dependency_locks": {"files": lock_files, "absence_reason": None},
        "build_artifacts": contract.expected_build_artifacts(),
    }


def _verify_lock_contract(contract: InterpretedRouteContract, locks: JsonObject) -> None:
    if locks.get("absence_reason") is not None:
        raise BenchmarkError("BENCH_RUNTIME_IDENTITY", "runtime lock absence_reason must be null")
    files = require_array(locks["files"], "runtime lock files")
    observed_paths = [
        require_string(require_object(item, "runtime lock")["path"], "lock path") for item in files
    ]
    if tuple(observed_paths) != contract.lock_paths:
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "runtime dependency locks differ from benchmark contract"
        )


def verify_interpreted_producer_contract(
    engine_id: str, producer: JsonObject, packages: list[JsonValue]
) -> None:
    """Enforce the benchmark's fixed package, toolchain, lock and metadata contract."""
    contract = interpreted_route_contract(engine_id)
    implementation = require_object(producer["implementation"], "runtime implementation")
    source = require_object(producer["source"], "runtime source")
    locks = require_object(producer["dependency_locks"], "runtime dependency locks")
    build = require_object(producer["build_artifacts"], "interpreted build absence")
    if implementation != contract.expected_implementation():
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "runtime implementation differs from benchmark contract"
        )
    if source.get("roots") != list(contract.source_roots):
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "runtime source roots differ from benchmark contract"
        )
    if build != contract.expected_build_artifacts():
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "interpreted build absence differs from benchmark contract"
        )
    _verify_lock_contract(contract, locks)
    verify_observed_runtime_facts(
        engine_id,
        {"packages": packages, "toolchain": require_array(producer["toolchain"], "toolchain")},
    )


def verify_interpreted_identity_contract(identity: JsonObject) -> None:
    """Verify a retained interpreted runtime identity against the benchmark's fixed contract."""
    engine_id = require_string(identity["engine_id"], "engine")
    contract = interpreted_route_contract(engine_id)
    locks = require_object(identity["dependency_locks"], "runtime dependency locks")
    build = require_object(identity["build_artifacts"], "interpreted build absence")
    if build != contract.expected_build_artifacts():
        raise BenchmarkError(
            "BENCH_RUNTIME_IDENTITY", "retained build absence differs from benchmark contract"
        )
    _verify_lock_contract(contract, locks)
    verify_observed_runtime_facts(
        engine_id,
        {
            "packages": require_array(identity["packages"], "retained packages"),
            "toolchain": require_array(identity["runtime_attestation"], "retained attestation"),
        },
    )


__all__ = [
    "INTERPRETED_ROUTE_CONTRACTS",
    "InterpretedRouteContract",
    "assemble_interpreted_producer",
    "build_runtime_query_script",
    "interpreted_route_contract",
    "verify_interpreted_identity_contract",
    "verify_interpreted_producer_contract",
    "verify_observed_runtime_facts",
]

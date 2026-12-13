"""Strict execution-observation receipts for COV-001 retained evidence."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_architecture, coverage_artifacts
from ..coverage_core.coverage_gate import CoverageError
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_execution import coverage_environment, coverage_python_runtime
from ..coverage_execution.coverage_environment_hosts import (
    julia_test_child,
    staged_test_executable,
    triton_c_compiler,
)
from ..gate_registry import RegistryError, load_json_object
from ..registry_values import contained_path
from ..test_reuse import selection as reuse_selection
from ..test_reuse.approved import declared_differences
from . import coverage_raw_bindings
from .coverage_raw_reuse import REUSE_CONTEXT_FIELDS as _REUSE_CONTEXT_FIELDS

_ENV_UNSET_ARGUMENT_COUNT = 2
_ROOT_NAMES = frozenset({"DOTNET_CLI_HOME", "PATH", "TMPDIR", "NUGET_PACKAGES"})
_TRITON_CACHE_CLEANUP = ("rm", "-rf", "--", "build/coverage/python_triton/triton-cache")


def current_reuse_context(
    root: Path, *, child_environment: Mapping[str, str] | None = None
) -> Mapping[str, object]:
    """Bind clean source and the actual closed test configuration, not ambient CI labels."""
    git = _reuse_host(root, "git")
    try:
        source, records = coverage_raw_bindings.reuse_source_identity(root, git)
    except (coverage_artifacts.CoverageArtifactError, OSError) as error:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", str(error)) from error
    if records:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "reuse source is not clean")
    affinity = sorted(os.sched_getaffinity(0))
    local: dict[str, object] = {
        "repository_root": root.resolve().as_posix(),
        "cpu_affinity": affinity,
    }
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    execution_policy = _mapping(decision.get("execution"), "coverage execution")
    closed = _closed_test_environment(root)
    if child_environment is not None and dict(child_environment) != dict(closed):
        raise CoverageError(
            "COV001_STALE_INTEGRITY_RECEIPT", "actual closed test environment differs"
        )
    semantic_environment = {
        name: Path(value).relative_to(root.resolve()).as_posix()
        if name in _ROOT_NAMES and Path(value).is_relative_to(root.resolve())
        else value
        for name, value in closed.items()
    }
    execution: dict[str, object] = {
        "environment": semantic_environment,
        "processor_count": len(affinity),
        "triton_child": _mapping(execution_policy.get("environment"), "environment").get(
            coverage_environment.PYTHON_TRITON_CHILD_ID
        ),
    }
    python = (root / ".venv/bin/python").resolve(strict=True)
    dotnet = _reuse_host(root, "dotnet")
    hosts = {
        "running_python": Path(sys.executable).resolve(strict=True),
        "selected_python": python,
        "dotnet": dotnet,
        "git": git,
    }
    if execution["triton_child"] is not None:
        hosts["triton_c_compiler"] = triton_c_compiler(root)
    runtime = coverage_raw_bindings.reuse_runtime_identity(root, hosts, sys.version)

    def digest(value: object) -> str:
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    return {
        "source_commit": source[1],
        "source_tree": source[2],
        "runtime_sha256": digest(runtime),
        "execution_environment_sha256": digest(execution),
        "local_environment_sha256": digest(local),
    }


def _reuse_host(root: Path, name: str) -> Path:
    """Locate staged hosts in closed children; this is not an authorization receipt.

    Actual host bytes remain in the captured runtime digest. The existing generation/build
    verifier still authenticates the receipt chain before granting reuse.
    """
    try:
        return coverage_environment.resolve_executable_host(name, os.environ)
    except FileNotFoundError:
        if name == "git":
            try:
                return staged_test_executable(root, name)
            except (OSError, RegistryError) as error:
                raise CoverageError(
                    "COV001_STALE_INTEGRITY_RECEIPT", "staged git locator differs"
                ) from error
        else:
            receipt = load_json_object(root / coverage_dotnet_build.BUILD_RECEIPT_PATH)
            identity = _mapping(
                _mapping(receipt.get("local"), "build local").get("dotnet_host"), "dotnet host"
            )
            value = identity.get("path")
        if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_file():
            raise CoverageError(
                "COV001_STALE_INTEGRITY_RECEIPT", "staged host locator is invalid"
            ) from None
        return Path(value).resolve(strict=True)


def validate_reuse_context_shape(value: object) -> None:
    """Historical evidence can be readable without becoming eligible for current reuse."""
    if (
        not isinstance(value, dict)
        or set(value) != _REUSE_CONTEXT_FIELDS
        or any(
            not isinstance(item, str)
            or len(item) != (40 if key.startswith("source_") else 64)
            or set(item) - set("0123456789abcdef")
            for key, item in value.items()
        )
    ):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "coverage test reuse context differs")


def validate_reuse_context(value: object, expected: Mapping[str, object]) -> None:
    """Reuse always requires equality, as well as the historical shape constraints."""
    validate_reuse_context_shape(value)
    if value != expected:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "coverage test reuse context differs")


def reuse_observation(
    proof: Mapping[str, object],
    command: tuple[str, ...],
    coverage_id: str,
    *,
    repository_root: Path,
) -> Mapping[str, object]:
    """Match only the approved ordinary selection to its successful covered observation."""
    rows = proof.get("commands")
    matches = (
        [row for row in rows if isinstance(row, dict) and row.get("id") == coverage_id]
        if isinstance(rows, list)
        else []
    )
    if (
        len(matches) != 1
        or type(matches[0].get("observed_exit")) is not int
        or matches[0].get("observed_exit") != 0
    ):
        raise RegistryError("coverage test reuse observation is missing or unsuccessful")
    covered = matches[0].get("argv")
    if (
        not isinstance(covered, list)
        or not covered
        or not all(isinstance(item, str) for item in covered)
    ):
        raise RegistryError("coverage test reuse argv is invalid")
    actual, ordinary_environment = ordinary_test_command(repository_root, command, coverage=True)
    covered_command = tuple(cast(list[str], covered))
    covered_environment = _closed_test_environment(repository_root)
    if covered_command[0] == ".venv/bin/python":
        covered_environment = dict(
            julia_test_child(repository_root, covered_environment, coverage=True)
        )
    if coverage_id == "python_triton_coverage_run":
        covered_environment = coverage_environment.python_triton_child(
            repository_root, covered_environment, prepare=False
        )
    sdk_child = coverage_python_runtime.child_for_command(coverage_id)
    if sdk_child is not None:
        covered_environment = dict(
            coverage_python_runtime.child_environment(
                repository_root, sdk_child, covered_environment
            )
        )
    if _executable_identity(repository_root, actual[0]) != _executable_identity(
        repository_root, covered_command[0]
    ):
        raise RegistryError("coverage test reuse executable differs")
    if dict(ordinary_environment) != dict(covered_environment):
        raise RegistryError("coverage test reuse effective environment differs")
    covered_argv = cast(list[str], covered)
    same = (
        reuse_selection.same_python_selection(
            actual, covered_argv, declared_differences(repository_root, coverage_id)
        )
        if "pytest" in actual and "pytest" in covered_argv
        else False
    )
    if not same:
        raise RegistryError("coverage test reuse scope or configuration differs")
    return coverage_raw_bindings.reused_test_disposition(
        proof["coverage_input_sha256"], coverage_id
    )


def _closed_test_environment(root: Path, *, prepare: bool = False) -> Mapping[str, str]:
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    host = _reuse_host(root, "dotnet")
    content = host.read_bytes()
    return coverage_environment.closed_test_environment(
        root,
        _mapping(decision.get("execution"), "coverage execution"),
        prepare=prepare,
        host=coverage_environment.DotnetHost(
            host, len(content), hashlib.sha256(content).hexdigest()
        ),
        runner_environment=os.environ,
    )


def _executable_identity(root: Path, token: str) -> tuple[str, str]:
    try:
        host = (
            _reuse_host(root, token) if token == "dotnet" else (root / token).resolve(strict=True)
        )
        if not host.is_file():
            raise OSError("not an executable file")
        return host.as_posix(), hashlib.sha256(host.read_bytes()).hexdigest()
    except OSError as error:
        raise RegistryError("coverage test reuse executable cannot be authenticated") from error


def ordinary_test_command(
    root: Path, command: tuple[str, ...], *, coverage: bool, prepare: bool = False
) -> tuple[tuple[str, ...], Mapping[str, str]]:
    """Apply literal env prefixes to the same closed base used by actual normal execution."""
    environment = dict(_closed_test_environment(root, prepare=prepare))
    remaining = _apply_environment_prefix(command, environment)
    if remaining[0] == ".venv/bin/python":
        environment = dict(julia_test_child(root, environment, coverage=coverage))
    environment, remaining = _sdk_test_child(root, environment, remaining, prepare=prepare)
    if "TRITON_CACHE_DIR" in environment:
        declared = "build/coverage/python_triton/triton-cache"
        if environment["TRITON_CACHE_DIR"] == declared:
            environment["TRITON_CACHE_DIR"] = (root / declared).as_posix()
        if environment["TRITON_CACHE_DIR"] != (root / declared).as_posix():
            raise RegistryError("ordinary test cache differs from the authenticated fresh root")
        environment = dict(
            coverage_environment.python_triton_child(root, environment, prepare=prepare)
        )
    if remaining[0] == "rm":
        if (
            tuple(remaining) != _TRITON_CACHE_CLEANUP
            or contained_path(root, _TRITON_CACHE_CLEANUP[-1], "ordinary Triton cache cleanup")
            != root.resolve() / _TRITON_CACHE_CLEANUP[-1]
        ):
            raise RegistryError(
                "Only the exact registered Triton cache cleanup is admitted. Why: recursive "
                "deletion must not target unrelated files. Fix its argv or symlink redirect; "
                "do not broaden the target or child PATH. This boundary is non-waivable."
            )
        remaining[0] = coverage_environment.resolve_executable_host("rm", os.environ).as_posix()
    if remaining[0] == "dotnet":
        remaining[0] = _reuse_host(root, "dotnet").as_posix()
    elif prepare:
        coverage_environment.stage_test_git_executable(root, os.environ, include_rust=True)
    if remaining[0] == "node":
        remaining[0] = coverage_environment.resolve_executable_host("node", os.environ).as_posix()
    return tuple(remaining), environment


def _sdk_test_child(
    root: Path, environment: dict[str, str], remaining: list[str], *, prepare: bool
) -> tuple[dict[str, str], list[str]]:
    """A JAX or IREE test runs in its SDK child; only a launch adds its own scratch folder."""
    sdk_child = coverage_python_runtime.RUNTIME_CHILDREN.get(remaining[0])
    if sdk_child is None:
        return environment, remaining
    allow_rocm_device = (
        sdk_child == "python_jax_coverage_child"
        and coverage_python_runtime.is_rocm_device_environment(environment)
    )
    child = coverage_python_runtime.child_environment(
        root, sdk_child, environment, allow_rocm_device=allow_rocm_device
    )
    if not prepare:  # a comparison stays exact
        return dict(child), remaining
    isolated, argv = coverage_python_runtime.isolated_run(sdk_child, child, remaining)
    return dict(isolated), list(argv)


def _apply_environment_prefix(command: tuple[str, ...], environment: dict[str, str]) -> list[str]:
    remaining = list(command)
    if remaining and remaining[0] == "env":
        remaining.pop(0)
        while remaining and remaining[0] == "-u" and len(remaining) >= _ENV_UNSET_ARGUMENT_COUNT:
            environment.pop(remaining[1], None)
            del remaining[:2]
        while remaining and "=" in remaining[0] and not remaining[0].startswith("-"):
            name, value = remaining.pop(0).split("=", 1)
            environment[name] = value
    if not remaining or remaining[0].startswith("-"):
        raise RegistryError("coverage test reuse env prefix is unsupported")
    return remaining


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverageError("COV001_INVALID_INPUT", f"{label} must be an object")
    return cast(Mapping[str, object], value)


@dataclass(frozen=True, slots=True)
class SupplementalExecutionEvidence:
    """Raw bytes beyond the merged Python report and their shared input bindings."""

    input_digests: Mapping[str, object]
    dotnet_raw_bytes: bytes | None = None
    rust_raw_bytes: bytes | None = None
    canonical_suite_raw_bytes: bytes | None = None
    cpp_raw_bytes: bytes | None = None
    julia_raw_bytes: bytes | None = None
    julia_bridge_raw_bytes: bytes | None = None
    python_core_required: bool = False
    repository_root: Path | None = None


def _validate_architecture(
    receipt: Mapping[str, object], evidence: SupplementalExecutionEvidence, fields: set[str]
) -> None:
    digests = evidence.input_digests
    arch_keys = {"active_arch_001_sha256", "architecture_conformance_artifact_set_sha256"}
    if evidence.dotnet_raw_bytes is None and not (
        arch_keys & set(digests) or "architecture_conformance" in receipt
    ):
        return
    fields.add("architecture_conformance")
    try:
        coverage_architecture.validate_receipt_binding(
            receipt.get("architecture_conformance"), digests
        )
    except coverage_architecture.ArchitectureArtifactSetDriftError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    except coverage_dotnet_build.DotnetBuildError as error:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", str(error)) from error


def _validate_dotnet(
    receipt: Mapping[str, object], evidence: SupplementalExecutionEvidence, fields: set[str]
) -> None:
    _validate_architecture(receipt, evidence, fields)
    if evidence.dotnet_raw_bytes is None:
        return
    fields.add("dotnet_lifecycle")
    artifacts = evidence.input_digests.get("dotnet_consumed_artifacts")
    if (
        not isinstance(artifacts, list)
        or len(artifacts) != coverage_artifacts.DOTNET_ARTIFACT_COUNT
    ):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", ".NET artifacts differ")
    if receipt.get("dotnet_lifecycle") != coverage_artifacts.DOTNET_LIFECYCLE_VERDICTS:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", ".NET lifecycle differs")


def _raw_binding(
    python_bytes: bytes, evidence: SupplementalExecutionEvidence
) -> Mapping[str, object]:
    if (evidence.julia_raw_bytes is None) != (evidence.julia_bridge_raw_bytes is None):
        raise CoverageError(
            "COV001_INVALID_INPUT", "partial Julia native/bridge execution evidence"
        )
    bindings: dict[str, object] = {
        "python": coverage_artifacts.binding_for_bytes("python", python_bytes)
    }
    if evidence.canonical_suite_raw_bytes is not None:
        bindings["python_canonical_suite"] = coverage_artifacts.binding_for_bytes(
            "python_canonical_suite", evidence.canonical_suite_raw_bytes
        )
    if evidence.dotnet_raw_bytes is not None:
        bindings["dotnet"] = coverage_artifacts.binding_for_bytes(
            "dotnet", evidence.dotnet_raw_bytes
        )
    if evidence.rust_raw_bytes is not None:
        bindings["rust"] = coverage_artifacts.binding_for_bytes("rust", evidence.rust_raw_bytes)
    if evidence.cpp_raw_bytes is not None:
        bindings["cpp"] = coverage_artifacts.binding_for_bytes("cpp", evidence.cpp_raw_bytes)
    if evidence.julia_raw_bytes is not None:
        bindings["julia"] = coverage_artifacts.binding_for_bytes("julia", evidence.julia_raw_bytes)
    if evidence.julia_bridge_raw_bytes is not None:
        bindings["julia_reactant_bridge"] = coverage_artifacts.binding_for_bytes(
            "julia_reactant_bridge", evidence.julia_bridge_raw_bytes
        )
    if len(bindings) == 1:
        return cast(Mapping[str, object], bindings["python"])
    return {name: bindings[name] for name in sorted(bindings)}


def load_execution_observations(
    path: Path,
    expected_input: str,
    commands: Sequence[Mapping[str, object]],
    raw_bytes: bytes,
    supplemental: SupplementalExecutionEvidence | None = None,
) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    evidence = supplemental or SupplementalExecutionEvidence({})
    receipt = load_json_object(path)
    expected_commands = commands[:-1]
    raw_observations = receipt.get("commands")
    fields = {"commands", "coverage_input_sha256", "raw_coverage", "status"}
    if "test_reuse_context" in receipt:
        fields.add("test_reuse_context")
        validate_reuse_context_shape(receipt["test_reuse_context"])
    _validate_dotnet(receipt, evidence, fields)
    if (
        set(receipt) != fields
        or receipt.get("coverage_input_sha256") != expected_input
        or receipt.get("status") != "passed"
        or not isinstance(raw_observations, list)
        or len(raw_observations) != len(expected_commands)
    ):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "execution receipt differs")
    observations: list[Mapping[str, object]] = []
    for raw_observation, command in zip(raw_observations, expected_commands, strict=True):
        observation = _mapping(raw_observation, "execution observation")
        module = importlib.import_module("kamerton_quality.coverage_execution.coverage_python_core")
        module.validate_command_observation(
            observation, command, evidence.python_core_required, evidence.repository_root
        )
        observations.append(observation)
    expected_raw = _raw_binding(raw_bytes, evidence)
    if receipt.get("raw_coverage") != expected_raw:
        raise CoverageError("COV001_TAMPERED_RAW", "raw coverage output binding differs")
    return receipt, tuple(observations)


__all__ = [
    "_REUSE_CONTEXT_FIELDS",
    "SupplementalExecutionEvidence",
    "current_reuse_context",
    "load_execution_observations",
    "ordinary_test_command",
    "reuse_observation",
    "validate_reuse_context",
    "validate_reuse_context_shape",
]

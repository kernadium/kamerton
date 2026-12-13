"""Registry-derived deterministic .NET builds and authenticated executable binding."""

from __future__ import annotations

import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kamerton_smoke.envelope import EngineRegistryError, load_engine_ids

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
    sha256_file,
)
from ..models import BenchmarkCell
from .dotnet_adapters import dotnet_adapter, resolve_executable

_LAYOUT_PATH = Path("spec/dotnet-package-layout.json")
_ENGINE_REGISTRY_PATH = Path("spec/engines.json")
_QUALITY_GATE_PATH = Path("spec/quality-gates.json")
_DECLARED_ROOT_INPUTS = (
    "Directory.Build.props",
    "Directory.Packages.props",
    "global.json",
    "spec/dotnet-package-layout.json",
    "spec/engines.json",
    "spec/quality-gates.json",
)
_GIT_IDENTITY_COUNT = 2


@dataclass(frozen=True, slots=True)
class EngineBinding:
    engine_id: str
    backend_id: str
    executable_path: Path
    executable_fd: int
    executable_byte_count: int
    executable_sha256: str
    engine_assembly_sha256: str
    source_commit: str
    source_tree: str
    engine_registry_sha256: str
    package_layout_sha256: str
    quality_gate_sha256: str
    build_command_sha256: str
    build_input_files: tuple[JsonObject, ...]
    build_input_closure_sha256: str
    build_output_files: tuple[JsonObject, ...]
    build_output_closure_sha256: str
    sdk_version: str


def prepare_engine(repository_root: Path, cell: BenchmarkCell) -> EngineBinding:
    root = repository_root.resolve(strict=True)
    _verify_engine_source_clean(root)
    _verify_registered_engine(root, cell.engine_id)
    layout = load_json(root / _LAYOUT_PATH, "dotnet package layout")
    executable_path, output_root, sdk_version = _resolve_executable(root, layout, cell)
    build_command = _registered_build_command(root, cell.engine_id)
    input_files = _build_input_closure(root)
    _run_registered_build(root, build_command)
    if input_files != _build_input_closure(root):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "build input closure changed during build")
    output_files = _directory_closure(root, output_root, "build output")
    descriptor = _open_executable(root, executable_path.relative_to(root))
    try:
        executable_bytes, executable_sha = _descriptor_identity(descriptor)
        executable_relative = executable_path.relative_to(root).as_posix()
        executable_record = _find_record(output_files, executable_relative)
        if (
            executable_record["byte_count"] != executable_bytes
            or executable_record["sha256"] != executable_sha
        ):
            raise BenchmarkError("BENCH_ENGINE_EXECUTABLE", "executable/output closure differs")
        assembly = _find_record(
            output_files,
            (output_root / dotnet_adapter(cell.engine_id).assembly_name)
            .relative_to(root)
            .as_posix(),
        )
        commit, tree = _git_identities(root)
        return EngineBinding(
            cell.engine_id,
            cell.backend_id,
            executable_path,
            descriptor,
            executable_bytes,
            executable_sha,
            require_string(assembly["sha256"], "engine assembly digest"),
            commit,
            tree,
            sha256_file(root / _ENGINE_REGISTRY_PATH),
            sha256_file(root / _LAYOUT_PATH),
            sha256_file(root / _QUALITY_GATE_PATH),
            sha256_bytes(canonical_json_bytes(list(build_command))),
            input_files,
            _closure_digest(input_files),
            output_files,
            _closure_digest(output_files),
            sdk_version,
        )
    except BaseException:
        os.close(descriptor)
        raise


def binding_document(binding: EngineBinding, repository_root: Path) -> JsonObject:
    return {
        "backend_id": binding.backend_id,
        "build_command_sha256": binding.build_command_sha256,
        "build_input_closure_sha256": binding.build_input_closure_sha256,
        "build_input_files": list(binding.build_input_files),
        "build_output_closure_sha256": binding.build_output_closure_sha256,
        "build_output_files": list(binding.build_output_files),
        dotnet_adapter(binding.engine_id).assembly_field: binding.engine_assembly_sha256,
        "engine_id": binding.engine_id,
        "engine_registry_sha256": binding.engine_registry_sha256,
        "executable_byte_count": binding.executable_byte_count,
        "executable_path": binding.executable_path.relative_to(repository_root).as_posix(),
        "executable_sha256": binding.executable_sha256,
        "package_layout_sha256": binding.package_layout_sha256,
        "quality_gate_sha256": binding.quality_gate_sha256,
        "sdk_version": binding.sdk_version,
        "source_commit": binding.source_commit,
        "source_tree": binding.source_tree,
    }


def reverify_engine(binding: EngineBinding) -> None:
    byte_count, digest = _descriptor_identity(binding.executable_fd)
    if byte_count != binding.executable_byte_count or digest != binding.executable_sha256:
        raise BenchmarkError("BENCH_ENGINE_EXECUTABLE", "opened executable changed during run")


def verify_engine_binding(raw: JsonObject) -> None:
    """Replay the retained build closures and exact producer-assembly receipt."""

    binding = require_object(raw["binding"], "execution binding")
    if raw["binding_sha256"] != sha256_bytes(canonical_json_bytes(binding)):
        raise BenchmarkError("BENCH_BINDING_REPLAY", "execution binding digest differs")
    inputs = require_array(binding.get("build_input_files"), "build input closure")
    outputs = require_array(binding.get("build_output_files"), "build output closure")
    for label, values, digest_name in (
        ("input", inputs, "build_input_closure_sha256"),
        ("output", outputs, "build_output_closure_sha256"),
    ):
        paths = [
            require_string(require_object(item, f"build {label}")["path"], "build path")
            for item in values
        ]
        if paths != sorted(set(paths)) or binding.get(digest_name) != sha256_bytes(
            canonical_json_bytes(values)
        ):
            raise BenchmarkError("BENCH_BINDING_REPLAY", f"build {label} closure differs")
    output_records = [require_object(item, "build output") for item in outputs]
    records = {require_string(item["path"], "build output path"): item for item in output_records}
    executable_path = require_string(binding.get("executable_path"), "executable path")
    executable = records.get(executable_path)
    if executable is None or (
        executable.get("sha256") != binding.get("executable_sha256")
        or executable.get("byte_count") != binding.get("executable_byte_count")
    ):
        raise BenchmarkError("BENCH_BINDING_REPLAY", "executable receipt differs")
    adapter = dotnet_adapter(require_string(binding.get("engine_id"), "binding engine"))
    assembly_path = PurePosixPath(executable_path).with_name(adapter.assembly_name).as_posix()
    assembly = records.get(assembly_path)
    if assembly is None or assembly.get("sha256") != binding.get(adapter.assembly_field):
        raise BenchmarkError("BENCH_BINDING_REPLAY", "producer assembly receipt differs")


def verify_capability_scope(
    raw: JsonObject,
    request: JsonObject,
    report: JsonObject,
    evidence: JsonObject,
) -> tuple[JsonObject, str]:
    """Join capability producer and device scope to request and build identities."""

    require_object(report["capabilities"], "engine capabilities")
    provenance = require_object(report.get("provenance"), "engine provenance")
    binding = require_object(raw["binding"], "raw binding")
    requested = require_object(request["requested_execution"], "requested execution")
    if any(binding.get(field) != requested.get(field) for field in ("engine_id", "backend_id")):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability build and request scope differ")
    producer = require_string(evidence.get("producer_identity_sha256"), "evidence producer")
    if provenance != {
        "snapshots": [],
        "train_steps": [],
        "selftest": None,
        "update_evidence": None,
        "source_state_configuration_sha256": None,
    }:
        raise BenchmarkError("BENCH_ENGINE_REPORT", "capability report provenance differs")
    adapter = dotnet_adapter(require_string(binding.get("engine_id"), "binding engine"))
    if producer != binding[adapter.assembly_field]:
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability evidence producer differs")
    device = require_object(evidence.get("device_key"), "capability evidence device")
    fields = ("engine_id", "backend_id", "provider_id", "device_id")
    target = require_object(device.get("target_identity"), "capability evidence target")
    if any(device.get(field) != requested.get(field) for field in fields) or (
        requested.get("target_id") != "cpu" or target.get("scheme") != "dotnet_rid"
    ):
        raise BenchmarkError("BENCH_ENGINE_EVIDENCE", "capability evidence request scope differs")
    return device, producer


def capability_reference_matches(
    reference: JsonObject,
    output: JsonObject,
    producer: str,
    pointer: str,
    scope: JsonObject,
) -> bool:
    device = scope.get("executed_device_identity")
    engine_id = (
        require_string(require_object(device, "evidence device").get("engine_id"), "engine")
        if device is not None
        else require_string(
            require_object(scope.get("capability_predicate"), "evidence predicate").get(
                "predicate_id"
            ),
            "predicate id",
        ).split(".", 1)[0]
    )
    fields = (
        ("evidence_path", "path"),
        ("evidence_media_type", "media_type"),
        ("evidence_byte_count", "byte_count"),
        ("evidence_sha256", "sha256"),
    )
    return (
        reference.get("producer_identity_sha256") == producer
        and reference.get("producer_exit_code") == 0
        and reference.get("producer_argv")
        == [
            dotnet_adapter(engine_id).executable_name,
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ]
        and reference.get("evidence_json_pointer") == pointer
        and all(reference.get(left) == output.get(right) for left, right in fields)
        and all(reference.get(field) == value for field, value in scope.items())
    )


def _build_input_closure(repository_root: Path) -> tuple[JsonObject, ...]:
    command = ["git", "ls-files", "--", "src/dotnet", *_DECLARED_ROOT_INPUTS]
    completed = _git_source_query(repository_root, command)
    paths = tuple(sorted(filter(None, completed.stdout.splitlines())))
    if completed.returncode != 0 or not paths or not set(_DECLARED_ROOT_INPUTS).issubset(paths):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "declared build input closure is incomplete")
    records: list[JsonObject] = []
    for relative in paths:
        path = repository_root / relative
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError("BENCH_ENGINE_SOURCE", f"invalid build input: {relative}")
        records.append(_file_record(repository_root, path))
    return tuple(records)


def _directory_closure(
    repository_root: Path,
    directory: Path,
    description: str,
) -> tuple[JsonObject, ...]:
    if directory.is_symlink() or not directory.is_dir():
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"{description} directory is unavailable")
    records: list[JsonObject] = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise BenchmarkError("BENCH_ENGINE_BUILD", f"{description} has an invalid node")
        if path.is_file():
            records.append(_file_record(repository_root, path))
    if not records:
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"{description} is empty")
    return tuple(records)


def _file_record(repository_root: Path, path: Path) -> JsonObject:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        byte_count, digest = _descriptor_identity(descriptor)
    finally:
        os.close(descriptor)
    return {
        "byte_count": byte_count,
        "path": path.relative_to(repository_root).as_posix(),
        "sha256": digest,
    }


def _descriptor_identity(descriptor: int) -> tuple[int, str]:
    return descriptor_identity(descriptor, error_code="BENCH_ENGINE_EXECUTABLE")


def _open_executable(repository_root: Path, relative: Path) -> int:
    descriptor: int | None = None
    parent = os.open(
        repository_root,
        os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
    )
    try:
        for part in relative.parts[:-1]:
            replacement = os.open(
                part,
                os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=parent,
            )
            os.close(parent)
            parent = replacement
        descriptor = os.open(
            relative.parts[-1],
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent,
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or not metadata.st_mode & 0o111:
            raise OSError("registered engine is not an executable regular file")
        return descriptor
    except OSError as caught_error:
        if descriptor is not None:
            os.close(descriptor)
        raise BenchmarkError(
            "BENCH_ENGINE_EXECUTABLE", "registered engine is unavailable"
        ) from caught_error
    finally:
        os.close(parent)


def _closure_digest(records: tuple[JsonObject, ...]) -> str:
    return sha256_bytes(canonical_json_bytes(list(records)))


def _find_record(records: tuple[JsonObject, ...], path: str) -> JsonObject:
    matches = [record for record in records if record["path"] == path]
    if len(matches) != 1:
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"build output is missing: {path}")
    return matches[0]


def _verify_registered_engine(repository_root: Path, engine_id: str) -> None:
    try:
        engines = load_engine_ids(
            repository_root / _ENGINE_REGISTRY_PATH, repository_root=repository_root
        )
    except EngineRegistryError as error:
        raise BenchmarkError("BENCH_ENGINE_REGISTRY", str(error)) from error
    if engine_id not in engines:
        raise BenchmarkError("BENCH_ENGINE_REGISTRY", "engine must occur exactly once")


def _resolve_executable(
    repository_root: Path,
    layout: JsonObject,
    cell: BenchmarkCell,
) -> tuple[Path, Path, str]:
    return resolve_executable(
        repository_root, layout, cell.engine_id, cell.backend_id, cell.requested_execution
    )


def _registered_build_command(repository_root: Path, engine_id: str) -> tuple[str, ...]:
    registry = load_json(repository_root / _QUALITY_GATE_PATH, "quality-gate registry")
    for value in require_array(registry.get("components"), "quality components"):
        component = require_object(value, "quality component")
        if component.get("component_id") != engine_id:
            continue
        gates = require_object(component.get("gates"), "component gates")
        commands = require_array(gates.get("build"), "build commands")
        if len(commands) != 1:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD", "development execution requires one build command"
            )
        command = tuple(
            require_string(argument, "build argument")
            for argument in require_array(commands[0], "build command")
        )
        if command:
            return command
    raise BenchmarkError("BENCH_ENGINE_BUILD", "engine has no registered build gate")


def _run_registered_build(repository_root: Path, command: tuple[str, ...]) -> None:
    try:
        completed = subprocess.run(
            command,
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.TimeoutExpired) as caught_error:
        raise BenchmarkError("BENCH_ENGINE_BUILD", "registered build did not run") from caught_error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout)[-2000:]
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"registered build failed: {detail.strip()}")


def _verify_engine_source_clean(repository_root: Path) -> None:
    command = ["git", "status", "--porcelain", "--untracked-files=all", "--", "src/dotnet"]
    command.extend(_DECLARED_ROOT_INPUTS)
    completed = _git_source_query(repository_root, command)
    if completed.returncode != 0 or completed.stdout:
        raise BenchmarkError(
            "BENCH_ENGINE_SOURCE", ".NET build closure must be committed and clean"
        )


def _git_identities(repository_root: Path) -> tuple[str, str]:
    completed = _git_source_query(repository_root, ["git", "rev-parse", "HEAD", "HEAD^{tree}"])
    identities = completed.stdout.splitlines()
    if completed.returncode != 0 or len(identities) != _GIT_IDENTITY_COUNT:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "cannot resolve commit and tree")
    return identities[0], identities[1]


def _git_source_query(root: Path, command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )


__all__ = ["EngineBinding", "binding_document", "prepare_engine", "reverify_engine"]

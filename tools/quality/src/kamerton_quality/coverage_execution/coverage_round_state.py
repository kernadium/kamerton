"""Atomic run journal for the exact active COV-001 .NET round."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_evidence.coverage_raw_bindings import (
    CPP_RETAINED_NAME,
    DOTNET_RETAINED_NAME,
    JULIA_BRIDGE_RETAINED_NAME,
    JULIA_RETAINED_NAME,
    PYTHON_CANONICAL_SUITE_RETAINED_NAME,
    PYTHON_RETAINED_NAME,
    RUST_RETAINED_NAME,
    CoverageArtifactError,
    _object,
    sha256_bytes,
)

ROUND_STATE_NAME = "round-state.json"
ROUND_STATE_PATH = f"{coverage_dotnet_build.BUILD_ROOT}/{ROUND_STATE_NAME}"
STATE_TEMP_NAME = f".{ROUND_STATE_NAME}.pending"
_SCHEMA = "kamerton.coverage-dotnet-round-state/v1"
_FIELDS = {
    "build_artifact_paths",
    "commands",
    "observed_exits",
    "prebuild_input_sha256",
    "round_id",
    "schema",
}
_COMMAND_FIELDS = {"argv", "id"}
_DOTNET_ROUND_COMMAND_IDS = (
    "dotnet_restore_locked",
    "dotnet_build_release",
    "dotnet_coverlet_data_types_json",
    "dotnet_coverlet_educational_json",
    "dotnet_coverlet_optimized_json",
    "dotnet_coverlet_random_number_generation_json",
    "dotnet_coverlet_tensorpack_json",
)
_ALL_COMMAND_IDS = frozenset(_DOTNET_ROUND_COMMAND_IDS)
_EXIT_FIELDS = {"build", "restore", "test"}
_HEX = frozenset("0123456789abcdef")
_DIGEST_LENGTH = 64


def path(root: Path) -> Path:
    return root / ROUND_STATE_PATH


def temporary_path(root: Path) -> Path:
    return path(root).parent / STATE_TEMP_NAME


def require_safe_roots(root: Path) -> None:
    candidates = (
        root / coverage_dotnet_build.BUILD_ROOT / "failed",
        root / coverage_dotnet_build.OFFLINE_FEED_ROOT,
        *coverage_dotnet_build.restore_paths(root),
        *coverage_dotnet_build.consumed_paths(root),
    )
    directories: set[Path] = {root}
    for candidate in candidates:
        current = candidate if candidate.suffix == "" else candidate.parent
        while current != root:
            directories.add(current)
            current = current.parent
    for directory in sorted(directories, key=lambda item: len(item.parts)):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise coverage_dotnet_build.DotnetBuildError(
                f"unsafe .NET coverage ancestor: {directory}"
            )


def sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write(target: Path, content: bytes, temporary_name: str, *, create: bool) -> None:
    parent = target.parent
    if parent.is_symlink() or not parent.is_dir():
        raise coverage_dotnet_build.DotnetBuildError("round-state parent is unsafe")
    temporary = parent / temporary_name
    if temporary.exists() or temporary.is_symlink():
        raise coverage_dotnet_build.DotnetBuildError("round-state temporary file exists")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if create:
            os.link(temporary, target)
            temporary.unlink()
        else:
            temporary.replace(target)
        sync_directory(parent)
    except FileExistsError as error:
        raise coverage_dotnet_build.DotnetBuildError("round-state already exists") from error
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def valid_exits(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == _EXIT_FIELDS
        and all(
            item is None or (isinstance(item, int) and not isinstance(item, bool))
            for item in value.values()
        )
    )


def _commands(commands: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    selected = [command for command in commands if command.get("id") in _ALL_COMMAND_IDS]
    ids = tuple(command.get("id") for command in selected)
    valid = ids == _DOTNET_ROUND_COMMAND_IDS and all(
        isinstance(command.get("argv"), list)
        and all(isinstance(item, str) for item in cast(list[object], command["argv"]))
        for command in selected
    )
    if not valid:
        raise coverage_dotnet_build.DotnetBuildError("round-state command identity differs")
    return [{"argv": command["argv"], "id": command["id"]} for command in selected]


def _document(
    prebuild_sha256: str,
    commands: Sequence[Mapping[str, object]],
    observed_exits: Mapping[str, int | None],
) -> Mapping[str, object]:
    if len(prebuild_sha256) != _DIGEST_LENGTH or set(prebuild_sha256) - _HEX:
        raise coverage_dotnet_build.DotnetBuildError("round-state input identity differs")
    selected_commands = _commands(commands)
    base: dict[str, object] = {
        "build_artifact_paths": [
            item.as_posix() for item in coverage_dotnet_build.consumed_paths(Path())
        ],
        "commands": selected_commands,
        "prebuild_input_sha256": prebuild_sha256,
        "schema": _SCHEMA,
    }
    if not valid_exits(observed_exits):
        raise coverage_dotnet_build.DotnetBuildError("round-state exits differ")
    identity = hashlib.sha256(rfc8785.dumps(cast(Any, base))).hexdigest()
    return {**base, "observed_exits": dict(observed_exits), "round_id": identity}


def load_path(journal: Path) -> Mapping[str, object]:
    if journal.is_symlink() or not journal.is_file():
        raise coverage_dotnet_build.DotnetBuildError("round-state journal is unsafe")
    content = journal.read_bytes()
    try:
        raw = loads_unique_json(content.decode("utf-8", errors="strict"))
    except (UnicodeError, StrictJsonError) as error:
        raise coverage_dotnet_build.DotnetBuildError("round-state journal is invalid") from error
    if not isinstance(raw, dict) or set(raw) != _FIELDS or content != rfc8785.dumps(cast(Any, raw)):
        raise coverage_dotnet_build.DotnetBuildError("round-state journal fields differ")
    commands = raw.get("commands")
    command_ids = (
        tuple(item.get("id") for item in commands if isinstance(item, dict))
        if isinstance(commands, list)
        else ()
    )
    base = {key: raw[key] for key in _FIELDS - {"observed_exits", "round_id"}}
    valid = (
        raw.get("schema") == _SCHEMA
        and isinstance(raw.get("prebuild_input_sha256"), str)
        and len(cast(str, raw["prebuild_input_sha256"])) == _DIGEST_LENGTH
        and not set(cast(str, raw["prebuild_input_sha256"])) - _HEX
        and isinstance(commands, list)
        and command_ids == _DOTNET_ROUND_COMMAND_IDS
        and all(
            isinstance(item, dict)
            and set(item) == _COMMAND_FIELDS
            and isinstance(item.get("argv"), list)
            and all(isinstance(arg, str) for arg in cast(list[object], item["argv"]))
            for item in commands
        )
        and raw.get("build_artifact_paths")
        == [item.as_posix() for item in coverage_dotnet_build.consumed_paths(Path())]
        and valid_exits(raw.get("observed_exits"))
        and raw.get("round_id") == hashlib.sha256(rfc8785.dumps(cast(Any, base))).hexdigest()
    )
    if not valid:
        raise coverage_dotnet_build.DotnetBuildError("round-state journal identity differs")
    return cast(Mapping[str, object], raw)


def load(root: Path) -> Mapping[str, object]:
    return load_path(path(root))


def begin(root: Path, prebuild_sha256: str, commands: Sequence[Mapping[str, object]]) -> None:
    require_safe_roots(root)
    journal = path(root)
    journal.parent.mkdir(parents=True, exist_ok=True)
    document = _document(prebuild_sha256, commands, dict.fromkeys(_EXIT_FIELDS))
    atomic_write(journal, rfc8785.dumps(cast(Any, document)), STATE_TEMP_NAME, create=True)


def record_exit(root: Path, name: str, observed_exit: int) -> None:
    document = dict(load(root))
    exits = dict(cast(Mapping[str, int | None], document["observed_exits"]))
    valid = (
        name in _EXIT_FIELDS
        and isinstance(observed_exit, int)
        and not isinstance(observed_exit, bool)
        and exits[name] in (None, observed_exit)
    )
    if not valid:
        raise coverage_dotnet_build.DotnetBuildError("round-state exit update differs")
    exits[name] = observed_exit
    document["observed_exits"] = exits
    atomic_write(path(root), rfc8785.dumps(cast(Any, document)), STATE_TEMP_NAME, create=False)


def recover_temporary(root: Path) -> None:
    journal = path(root)
    temporary = temporary_path(root)
    if not temporary.exists() and not temporary.is_symlink():
        return
    if temporary.is_symlink() or not temporary.is_file():
        raise coverage_dotnet_build.DotnetBuildError("round-state temporary file is unsafe")
    if journal.exists() or journal.is_symlink():
        current = load(root)
        try:
            pending = load_path(temporary)
        except coverage_dotnet_build.DotnetBuildError:
            temporary.unlink()
            sync_directory(journal.parent)
            return
        immutable = _FIELDS - {"observed_exits"}
        if any(current[field] != pending[field] for field in immutable):
            raise coverage_dotnet_build.DotnetBuildError("round-state transition identity differs")
        old = cast(Mapping[str, int | None], current["observed_exits"])
        new = cast(Mapping[str, int | None], pending["observed_exits"])
        forward = {name for name in _EXIT_FIELDS if old[name] is None and new[name] is not None}
        stale = {name for name in _EXIT_FIELDS if old[name] is not None and new[name] is None}
        conflict = any(
            old[name] is not None and new[name] not in (None, old[name]) for name in _EXIT_FIELDS
        )
        if conflict or len(forward) > 1 or (forward and stale):
            raise coverage_dotnet_build.DotnetBuildError("round-state exit transition differs")
        if forward:
            temporary.replace(journal)
        else:
            temporary.unlink()
        sync_directory(journal.parent)
        return
    try:
        load_path(temporary)
    except coverage_dotnet_build.DotnetBuildError:
        temporary.unlink()
        sync_directory(journal.parent)
        return
    temporary.rename(journal)
    sync_directory(journal.parent)


BASE_EVIDENCE_NAMES = ("SHA256SUMS", "coverage-report.json", PYTHON_RETAINED_NAME)
DOTNET_EVIDENCE_NAMES = (
    *BASE_EVIDENCE_NAMES[:2],
    DOTNET_RETAINED_NAME,
    PYTHON_RETAINED_NAME,
    *coverage_dotnet_build.BUILD_EVIDENCE_NAMES,
)


def expected_evidence_names(dotnet_active: bool) -> tuple[str, ...]:
    return DOTNET_EVIDENCE_NAMES if dotnet_active else BASE_EVIDENCE_NAMES


def _evidence_names(directory: Path, extras: Sequence[str] = ()) -> tuple[str, ...]:
    names = {path.name for path in directory.iterdir()} - set(extras)
    for candidate in (BASE_EVIDENCE_NAMES, DOTNET_EVIDENCE_NAMES):
        if names == set(candidate):
            return (*candidate, *extras)
    raise CoverageArtifactError("coverage evidence file denominator differs")


def known_evidence_extras(directory: Path) -> tuple[str, ...]:
    """Name the retained reports a generation adds to its base profile, in retention order.

    Active language and subfloor collectors add python-canonical-suite-coverage.json,
    rust-llvm-cov.json, cpp-llvm-cov.json, julia-native-lcov.info and
    julia-reactant-bridge-llvm-cov.json when present; base profiles omit them.
    """

    names = (
        PYTHON_CANONICAL_SUITE_RETAINED_NAME,
        RUST_RETAINED_NAME,
        CPP_RETAINED_NAME,
        JULIA_RETAINED_NAME,
        JULIA_BRIDGE_RETAINED_NAME,
    )
    return tuple(
        name for name in names if (directory / name).exists() or (directory / name).is_symlink()
    )


def evidence_has_dotnet(directory: Path) -> bool:
    return DOTNET_RETAINED_NAME in _evidence_names(directory, known_evidence_extras(directory))


def retained_payloads(directory: Path, dotnet_active: bool) -> tuple[Path, ...]:
    names = expected_evidence_names(dotnet_active)
    return tuple(directory / name for name in names if name != "SHA256SUMS")


def write_sums(directory: Path, retained_paths: Sequence[Path]) -> None:
    lines = [
        f"{sha256_bytes(path.read_bytes())}  {path.name}\n"
        for path in sorted(retained_paths, key=lambda item: item.name)
    ]
    (directory / "SHA256SUMS").write_text("".join(lines), encoding="ascii")


def validate_evidence_directory(
    directory: Path,
    dotnet_active: bool | None = None,
    extras: Sequence[str] = (),
) -> tuple[Path, ...]:
    if directory.is_symlink() or not directory.is_dir():
        raise CoverageArtifactError("coverage evidence is not a real directory")
    names = _evidence_names(directory, extras)
    if dotnet_active is not None and names != (*expected_evidence_names(dotnet_active), *extras):
        raise CoverageArtifactError("coverage evidence activation differs")
    entries = tuple(directory / name for name in names)
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise CoverageArtifactError("coverage evidence entry is not regular")
    payloads = tuple(directory / name for name in names if name != "SHA256SUMS")
    expected_sums = "".join(
        f"{sha256_bytes(path.read_bytes())}  {path.name}\n"
        for path in sorted(payloads, key=lambda item: item.name)
    )
    try:
        sums = (directory / "SHA256SUMS").read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise CoverageArtifactError("coverage evidence checksums are unreadable") from error
    if sums != expected_sums:
        raise CoverageArtifactError("coverage evidence checksums differ")
    return entries


def current_report_runtime(report: Mapping[str, object]) -> Mapping[str, object]:
    """Require the installed generation's pinned SDK, never an archived exemption."""
    digests = _object(report.get("input_digests"), "normalized input digests")
    bound = _object(digests.get("dotnet_build_receipt"), "current .NET receipt")
    runtime = _object(bound.get("runtime"), "current .NET runtime")
    requirements = coverage_dotnet_build.RUNTIME_REQUIREMENTS
    if not all(runtime.get(name) == expected for name, expected in requirements.items()):
        raise CoverageArtifactError(
            "current .NET runtime differs from the pinned SDK. Restore the declared SDK; "
            "do not reuse another report or rewrite its runtime fields. "
            "Runtime integrity is non-waivable."
        )
    return requirements


def retain_new(directory: Path, payloads: Mapping[str, bytes]) -> bool:
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{directory.name}-", dir=directory.parent
    ) as raw_temp:
        temporary = Path(raw_temp)
        retained = []
        for name, content in payloads.items():
            path = temporary / name
            path.write_bytes(content)
            retained.append(path)
        write_sums(temporary, retained)
        try:
            temporary.rename(directory)
        except FileExistsError:
            return False
    return True


def prepare_pending_directory(repository_root: Path, input_sha256: str) -> Path:
    pending_root = repository_root / "build/coverage/evidence-pending"
    if pending_root.is_symlink() or (pending_root.exists() and not pending_root.is_dir()):
        raise CoverageArtifactError("unsafe pending evidence root")
    pending = pending_root / input_sha256
    if pending.is_symlink():
        raise CoverageArtifactError("unsafe pending evidence directory")
    if pending.exists():
        if not pending.is_dir():
            raise CoverageArtifactError("pending evidence is not a directory")
        shutil.rmtree(pending)
    return pending

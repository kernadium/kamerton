"""Lossless failed-round dispositions for active COV-001 .NET coverage."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import StrictJsonError, loads_unique_json

from ..coverage_core import coverage_artifacts
from ..coverage_dotnet import coverage_dotnet_build
from . import coverage_round_state

_FAILURE_FIELDS = {"artifacts", "observed_exits", "prebuild_input_sha256"}
_EXIT_FIELDS = {"build", "restore", "test"}
_ROW_FIELDS = {"byte_count", "name", "sha256"}
_HEX = frozenset("0123456789abcdef")
_DIGEST_LENGTH = 64
_ORDINAL_LENGTH = 8
_FAILURE_TEMP_NAME = ".failure.json.pending"


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sources(root: Path) -> Mapping[str, Path]:
    build = root / coverage_dotnet_build.BUILD_ROOT
    paths = (
        root / coverage_artifacts.DOTNET_RAW_PATH,
        *(build / name for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES),
    )
    return {path.name: path for path in paths}


def _rows(payloads: Mapping[str, bytes]) -> list[Mapping[str, object]]:
    return [
        {"byte_count": len(content), "name": name, "sha256": _digest(content)}
        for name, content in sorted(payloads.items())
    ]


def _manifest(
    prebuild_sha256: str,
    observed_exits: Mapping[str, int | None],
    payloads: Mapping[str, bytes],
) -> bytes:
    if (
        len(prebuild_sha256) != _DIGEST_LENGTH
        or set(prebuild_sha256) - _HEX
        or not coverage_round_state.valid_exits(observed_exits)
    ):
        raise coverage_dotnet_build.DotnetBuildError("failed-round identity is invalid")
    document = {
        "artifacts": _rows(payloads),
        "observed_exits": dict(observed_exits),
        "prebuild_input_sha256": prebuild_sha256,
    }
    return rfc8785.dumps(cast(Any, document))


def _expected_payloads(
    root: Path, attempt: Path
) -> tuple[Mapping[str, tuple[int, str]], str, Mapping[str, int | None]]:
    manifest_path = attempt / "failure.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise coverage_dotnet_build.DotnetBuildError("failed-round manifest is unsafe")
    manifest = manifest_path.read_bytes()
    try:
        raw = loads_unique_json(manifest.decode("utf-8"))
    except (UnicodeError, StrictJsonError) as error:
        raise coverage_dotnet_build.DotnetBuildError("failed-round manifest is invalid") from error
    if not isinstance(raw, dict) or set(raw) != _FAILURE_FIELDS:
        raise coverage_dotnet_build.DotnetBuildError("failed-round manifest fields differ")
    rows = raw.get("artifacts")
    exits = raw.get("observed_exits")
    prebuild = raw.get("prebuild_input_sha256")
    valid = (
        isinstance(rows, list)
        and coverage_round_state.valid_exits(exits)
        and isinstance(prebuild, str)
        and len(prebuild) == _DIGEST_LENGTH
        and not set(prebuild) - _HEX
        and manifest == rfc8785.dumps(cast(Any, raw))
        and _digest(manifest) == attempt.parent.name
    )
    if not valid:
        raise coverage_dotnet_build.DotnetBuildError("failed-round manifest identity differs")
    expected: dict[str, tuple[int, str]] = {}
    for row in cast(list[object], rows):
        if not isinstance(row, dict) or set(row) != _ROW_FIELDS:
            raise coverage_dotnet_build.DotnetBuildError("failed-round artifact row differs")
        name, count, digest = row.get("name"), row.get("byte_count"), row.get("sha256")
        if (
            not isinstance(name, str)
            or name not in _sources(root)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or not isinstance(digest, str)
            or len(digest) != _DIGEST_LENGTH
            or bool(set(digest) - _HEX)
            or name in expected
        ):
            raise coverage_dotnet_build.DotnetBuildError("failed-round artifact identity differs")
        expected[name] = (count, digest)
    if list(expected) != sorted(expected):
        raise coverage_dotnet_build.DotnetBuildError("failed-round artifact order differs")
    return expected, cast(str, prebuild), cast(Mapping[str, int | None], exits)


def _require_identity(path: Path, identity: tuple[int, str]) -> None:
    if path.is_symlink() or not path.is_file():
        raise coverage_dotnet_build.DotnetBuildError("failed-round artifact is unsafe")
    content = path.read_bytes()
    if (len(content), _digest(content)) != identity:
        raise coverage_dotnet_build.DotnetBuildError("failed-round artifact bytes differ")


def _finish_journal(root: Path, attempt: Path, prebuild: str, exits: object) -> None:
    journal = coverage_round_state.path(root)
    retained = attempt / coverage_round_state.ROUND_STATE_NAME
    active = retained if retained.exists() else journal
    if not active.exists() and not active.is_symlink():
        return
    state = coverage_round_state.load_path(active)
    if state.get("prebuild_input_sha256") != prebuild or state.get("observed_exits") != exits:
        raise coverage_dotnet_build.DotnetBuildError("round-state failure identity differs")
    if active == journal:
        journal.rename(retained)


def _finish_attempt(root: Path, attempt: Path) -> None:
    if attempt.is_symlink() or not attempt.is_dir():
        raise coverage_dotnet_build.DotnetBuildError("failed-round attempt is unsafe")
    entries = tuple(attempt.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise coverage_dotnet_build.DotnetBuildError("failed-round entry is unsafe")
    expected, prebuild, exits = _expected_payloads(root, attempt)
    sources = _sources(root)
    for name, identity in expected.items():
        retained = attempt / name
        if retained.exists() or retained.is_symlink():
            _require_identity(retained, identity)
            continue
        _require_identity(sources[name], identity)
        sources[name].rename(retained)
    retained_journal = attempt / coverage_round_state.ROUND_STATE_NAME
    _finish_journal(root, attempt, prebuild, exits)
    coverage_round_state.sync_directory(root / coverage_dotnet_build.BUILD_ROOT)
    coverage_round_state.sync_directory(attempt)
    names = {path.name for path in attempt.iterdir()}
    allowed = {"failure.json", *expected}
    if retained_journal.exists():
        allowed.add(coverage_round_state.ROUND_STATE_NAME)
    if names != allowed:
        raise coverage_dotnet_build.DotnetBuildError("failed-round denominator differs")


def _attempt_ordinal(name: str, *, pending: bool = False) -> int | None:
    suffix = ".pending" if pending else ""
    if suffix and not name.endswith(suffix):
        return None
    stem = name.removesuffix(suffix)
    raw = stem.removeprefix("attempt-")
    valid = stem == f"attempt-{raw}" and len(raw) == _ORDINAL_LENGTH and raw.isdecimal()
    return int(raw) if valid else None


def _recover_pending(bucket: Path, pending: Path) -> None:
    if pending.is_symlink() or not pending.is_dir():
        raise coverage_dotnet_build.DotnetBuildError("failed-round pending attempt is unsafe")
    final = bucket / pending.name.removesuffix(".pending")
    if final.exists() or final.is_symlink():
        raise coverage_dotnet_build.DotnetBuildError("failed-round attempt collision")
    entries = tuple(pending.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise coverage_dotnet_build.DotnetBuildError("failed-round pending entry is unsafe")
    manifest = pending / "failure.json"
    temporary = pending / _FAILURE_TEMP_NAME
    if not manifest.exists() and not manifest.is_symlink():
        if set(entries) - {temporary}:
            raise coverage_dotnet_build.DotnetBuildError("failed-round pending fields differ")
        if temporary.exists():
            temporary.unlink()
        pending.rmdir()
        return
    if temporary.exists() or temporary.is_symlink():
        if temporary.read_bytes() != manifest.read_bytes():
            raise coverage_dotnet_build.DotnetBuildError("failed-round manifest transition differs")
        temporary.unlink()
        coverage_round_state.sync_directory(pending)
    pending.rename(final)
    coverage_round_state.sync_directory(bucket)


def _recover_bucket(root: Path, bucket: Path) -> None:
    invalid = (
        bucket.is_symlink()
        or not bucket.is_dir()
        or len(bucket.name) != _DIGEST_LENGTH
        or bool(set(bucket.name) - _HEX)
    )
    if invalid:
        raise coverage_dotnet_build.DotnetBuildError("failed-round bucket is unsafe")
    for child in tuple(bucket.iterdir()):
        if _attempt_ordinal(child.name, pending=True) is not None:
            _recover_pending(bucket, child)
    attempts = sorted(bucket.iterdir(), key=lambda path: path.name)
    ordinals = [_attempt_ordinal(path.name) for path in attempts]
    if ordinals != list(range(len(attempts))):
        raise coverage_dotnet_build.DotnetBuildError("failed-round attempt census differs")
    for attempt in attempts:
        _finish_attempt(root, attempt)


def recover_incomplete(root: Path) -> None:
    failed = root / coverage_dotnet_build.BUILD_ROOT / "failed"
    if not failed.exists() and not failed.is_symlink():
        return
    if failed.is_symlink() or not failed.is_dir():
        raise coverage_dotnet_build.DotnetBuildError("failed-round root is unsafe")
    for bucket in failed.iterdir():
        _recover_bucket(root, bucket)


def round_residue(root: Path) -> tuple[str, ...]:
    paths = (
        *_sources(root).values(),
        coverage_round_state.path(root),
        coverage_round_state.temporary_path(root),
    )
    residue: list[str] = []
    for path in paths:
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            raise coverage_dotnet_build.DotnetBuildError("canonical .NET round residue is unsafe")
        residue.append(path.name)
    return tuple(residue)


def recover_round(root: Path) -> None:
    coverage_round_state.require_safe_roots(root)
    recover_incomplete(root)
    coverage_round_state.recover_temporary(root)
    state_path = coverage_round_state.path(root)
    if state_path.exists() or state_path.is_symlink():
        state = coverage_round_state.load(root)
        quarantine_round(
            root,
            cast(str, state["prebuild_input_sha256"]),
            cast(Mapping[str, int | None], state["observed_exits"]),
        )
    residue = round_residue(root)
    if residue:
        raise coverage_dotnet_build.DotnetBuildError(
            f"canonical .NET artifacts lack a round journal: {sorted(residue)}"
        )


def quarantine_round(
    root: Path, prebuild_sha256: str, observed_exits: Mapping[str, int | None]
) -> Path:
    coverage_round_state.require_safe_roots(root)
    recover_incomplete(root)
    state_path = coverage_round_state.path(root)
    if state_path.exists() or state_path.is_symlink():
        state = coverage_round_state.load(root)
        if state.get("prebuild_input_sha256") != prebuild_sha256 or state.get(
            "observed_exits"
        ) != dict(observed_exits):
            raise coverage_dotnet_build.DotnetBuildError("round-state failure identity differs")
    sources = _sources(root)
    payloads: dict[str, bytes] = {}
    for name, path in sources.items():
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            raise coverage_dotnet_build.DotnetBuildError("failed-round artifact is unsafe")
        payloads[name] = path.read_bytes()
    manifest = _manifest(prebuild_sha256, observed_exits, payloads)
    bucket = root / coverage_dotnet_build.BUILD_ROOT / "failed" / _digest(manifest)
    bucket.mkdir(parents=True, exist_ok=True)
    _recover_bucket(root, bucket)
    ordinal = len(tuple(bucket.iterdir()))
    pending = bucket / f"attempt-{ordinal:08d}.pending"
    final = bucket / f"attempt-{ordinal:08d}"
    pending.mkdir()
    coverage_round_state.atomic_write(
        pending / "failure.json", manifest, _FAILURE_TEMP_NAME, create=True
    )
    pending.rename(final)
    coverage_round_state.sync_directory(bucket)
    _finish_attempt(root, final)
    return final


def clear_successful_round(root: Path) -> None:
    sources = (*_sources(root).values(), coverage_round_state.path(root))
    for path in sources:
        if path.is_symlink() or not path.is_file():
            raise coverage_dotnet_build.DotnetBuildError(
                f"successful-round artifact is absent: {path.name}"
            )
    for path in sources:
        path.unlink()
    coverage_round_state.sync_directory(root / coverage_dotnet_build.BUILD_ROOT)


begin_round = coverage_round_state.begin
record_exit = coverage_round_state.record_exit

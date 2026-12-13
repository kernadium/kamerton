"""Write, compare and retire generated sites; never touch a path the builder cannot prove it owns.

A rebuild moves the previous output aside and keeps it. Older copies are removed only when their
manifest proves the builder wrote them: every file present is listed there with its digest and
nothing else is present. Only those listed files are deleted, then the emptied folders, deepest
first. A symlink anywhere, an unlisted or changed file, a folder that holds no listed file, or any
other doubt leaves the copy in place, and the copy is reported instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from .build import MANIFEST, SCHEMA, products
from .narration.audio import NarrationAudioConfig
from .results import ResultsPin, ResultsRequirement


@dataclass(frozen=True)
class SiteBuildOptions:
    """Optional inputs for local site building and checking."""

    photo_engine_root: Path | None = None
    results_requirement: ResultsRequirement = "partial"
    narration_audio: NarrationAudioConfig | None = None


_PREVIOUS = ".previous-"
_STAGE_PREFIX = "docs-site-stage-"
_STAGE_ATTEMPTS = 32


def output_path(root: Path, supplied: Path) -> Path:
    output = supplied if supplied.is_absolute() else root / supplied
    build_root = root / "build"
    if any(
        parent.is_symlink() for parent in (output, *output.parents) if parent.is_relative_to(root)
    ):
        raise ValueError("documentation output has a symlink ancestor")
    if (
        output.is_symlink()
        or output == build_root
        or not output.resolve().is_relative_to(build_root.resolve())
    ):
        raise ValueError("documentation output must be a contained child below build/")
    return output


def _manifest(folder: Path) -> dict[str, object] | None:
    marker = folder / MANIFEST
    if marker.is_symlink() or not marker.is_file():
        return None
    try:
        document = json.loads(marker.read_bytes())
    except UnicodeDecodeError, json.JSONDecodeError:
        return None
    schema = document.get("schema") if isinstance(document, dict) else None
    return document if schema == SCHEMA else None


def _owned_files(folder: Path) -> tuple[list[Path], list[Path]] | None:
    """(files, folders) when the manifest proves every entry ours, else None."""
    document = _manifest(folder)
    listed = document.get("outputs") if document is not None else None
    if folder.is_symlink() or not folder.is_dir() or not isinstance(listed, dict):
        return None
    files: list[Path] = []
    folders: list[Path] = []
    for current, names, leaves in os.walk(folder, followlinks=False):
        folders.extend(Path(current) / name for name in names)
        files.extend(Path(current) / name for name in leaves)
    relative = {path.relative_to(folder).as_posix(): path for path in files}
    # Only the folders that hold listed files: an empty or extra folder is not ours to remove.
    holders = {parent for name in listed for parent in Path(name).parents if parent.parts}
    proved = (
        set(relative) == {*listed, MANIFEST}
        and {path.relative_to(folder) for path in folders} == holders
        and not any(path.is_symlink() for path in (*folders, *files))
        and all(
            name == MANIFEST or hashlib.sha256(path.read_bytes()).hexdigest() == listed[name]
            for name, path in relative.items()
        )
    )
    return (files, folders) if proved else None


def _remove_owned(folder: Path) -> bool:
    proved = _owned_files(folder)
    if proved is None:
        return False
    files, folders = proved
    for path in files:
        path.unlink()
    for path in sorted(folders, key=lambda item: len(item.parts), reverse=True):
        path.rmdir()
    folder.rmdir()
    return True


def prune_previous(output: Path, keep: Path) -> tuple[Path, ...]:
    """Remove older owned copies beside ``keep``; return the copies left because of doubt."""
    left: list[Path] = []
    for candidate in sorted(output.parent.glob(output.name + _PREVIOUS + "*")):
        if candidate == keep:
            continue
        try:
            removed = _remove_owned(candidate)
        except OSError:
            removed = False
        if not removed:
            left.append(candidate)
    return tuple(left)


def _create_stage(parent: Path) -> Path:
    """Create a unique staging directory whose permissions respect the process umask."""
    for _ in range(_STAGE_ATTEMPTS):
        candidate = parent / f"{_STAGE_PREFIX}{uuid.uuid4().hex}"
        try:
            candidate.mkdir(mode=0o777, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError(f"could not create a unique staging directory under {parent}")


def write_site(
    root: Path,
    supplied: Path,
    results_pin: ResultsPin | None = None,
    *,
    options: SiteBuildOptions | None = None,
    narration_audio: NarrationAudioConfig | None = None,
) -> tuple[Path, tuple[Path, ...]]:
    """Build into ``supplied``; return it and any previous copies left because of doubt."""
    output = output_path(root, supplied)
    resolved = SiteBuildOptions() if options is None else options
    audio = narration_audio if narration_audio is not None else resolved.narration_audio
    rendered = products(
        root,
        results_pin,
        photo_engine_root=resolved.photo_engine_root,
        results_requirement=resolved.results_requirement,
        narration_audio=audio,
    )
    if output.exists() and _manifest(output) is None:
        raise ValueError("existing output is not an owned generated documentation site")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = _create_stage(output.parent)
    for name, payload in rendered.items():
        destination = stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    kept = output.with_name(output.name + _PREVIOUS + uuid.uuid4().hex)
    if output.exists():
        # Keep the previous output recoverably; older copies go only when provably ours.
        output.rename(kept)
    stage.rename(output)
    return output, prune_previous(output, kept)


def check_site(
    root: Path,
    supplied: Path,
    results_pin: ResultsPin | None = None,
    *,
    options: SiteBuildOptions | None = None,
    narration_audio: NarrationAudioConfig | None = None,
) -> None:
    output = output_path(root, supplied)
    resolved = SiteBuildOptions() if options is None else options
    audio = narration_audio if narration_audio is not None else resolved.narration_audio
    expected = products(
        root,
        results_pin,
        photo_engine_root=resolved.photo_engine_root,
        results_requirement=resolved.results_requirement,
        narration_audio=audio,
    )
    if any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("documentation contains a symlink")
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    differences = site_differences(output, actual, expected)
    if differences:
        raise ValueError("documentation differs from current declared inputs: " + differences)


def site_differences(output: Path, actual: set[str], expected: dict[str, bytes]) -> str:
    """What separates the files on disk from the expected site: the missing files, the extra
    files and the first file whose bytes differ, with its first differing line; "" if none."""
    parts: list[str] = []
    missing = sorted(set(expected) - actual)
    extra = sorted(actual - set(expected))
    if missing:
        parts.append("missing " + ", ".join(missing))
    if extra:
        parts.append("extra " + ", ".join(extra))
    changed = next(
        (name for name in sorted(set(expected) & actual) if _read(output / name) != expected[name]),
        None,
    )
    if changed is not None:
        parts.append(_first_difference(changed, _read(output / changed), expected[changed]))
    return "; ".join(parts)


def _read(path: Path) -> bytes:
    return b"" if path.is_symlink() else path.read_bytes()


def _line_text(lines: list[bytes], index: int) -> str:
    return lines[index].decode("utf-8", "replace")[:200] if index < len(lines) else "(end)"


def _first_difference(name: str, found: bytes, wanted: bytes) -> str:
    found_lines, wanted_lines = found.splitlines(), wanted.splitlines()
    line = next(
        (
            index
            for index, (left, right) in enumerate(zip(found_lines, wanted_lines, strict=False))
            if left != right
        ),
        min(len(found_lines), len(wanted_lines)),
    )
    return (
        f"first differing file {name}, line {line + 1}: "
        f"expected {_line_text(wanted_lines, line)!r}, found {_line_text(found_lines, line)!r}"
    )

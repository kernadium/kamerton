"""Verified Git identities for an explicitly declared consumed-input closure."""

from __future__ import annotations

import importlib
import json
import os
import re
import stat
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .envelope import DuplicateJsonKeyError, object_without_duplicate_keys
from .input_ownership import (
    GENERATED_OUTPUT_PATTERNS,
    SourceInputError,
    materialize_answer_inputs,
)
from .process import StagedExecutableError, selected_executable

_OBJECT_ID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", flags=re.ASCII)
_OPAQUE_VERSION_DIGEST = re.compile(
    r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", flags=re.ASCII | re.IGNORECASE
)
VERSION_CATEGORIES = ("spec_versions", "file_format_versions", "protocol_versions")

__all__ = [
    "VERSION_CATEGORIES",
    "SourceInputError",
    "SourceInputTree",
    "input_tree_file",
    "input_tree_paths",
    "project_consumed_versions",
    "python_project_inputs",
    "tracked_input_paths",
    "untracked_input_candidates",
    "verified_input_tree",
    "verify_input_tree_object",
]


@dataclass(frozen=True, slots=True)
class SourceInputTree:
    """A runtime consumed-input tree, materialized locally without private retained refs."""

    tree: str
    object_format: str
    file_count: int
    commit: str


@dataclass(frozen=True, slots=True)
class _GitSource:
    root: Path
    executable: Path

    def run(self, *arguments: str, content: bytes | None = None) -> bytes:
        # Repository selectors, replacement refs and caller-injected Git config are not authority.
        environment = {
            name: value for name, value in os.environ.items() if not name.startswith("GIT_")
        }
        try:
            result = subprocess.run(
                (
                    str(self.executable),
                    "--no-optional-locks",
                    "--no-replace-objects",
                    "-C",
                    str(self.root),
                    *arguments,
                ),
                input=content,
                capture_output=True,
                env=environment,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SourceInputError("cannot query consumed-input Git objects") from error
        if result.returncode:
            raise SourceInputError("consumed-input Git object query failed")
        return result.stdout


def _source(root: Path, git_executable: Path | None) -> _GitSource:
    if git_executable is None:
        try:
            git_executable = Path(selected_executable(root, "git")).resolve(strict=True)
        except (OSError, StagedExecutableError) as error:
            raise SourceInputError(f"Git executable is unavailable: {error}") from error
    if (
        not git_executable.is_absolute()
        or git_executable.is_symlink()
        or not git_executable.is_file()
        or git_executable.resolve(strict=True) != git_executable
        or not os.access(git_executable, os.X_OK)
    ):
        raise SourceInputError("Git executable is not an absolute resolved executable")
    source = _GitSource(root.resolve(strict=True), git_executable)
    observed = source.run("rev-parse", "--show-toplevel").rstrip(b"\n")
    if observed != os.fsencode(source.root):
        raise SourceInputError("source root is not the actual Git worktree root")
    return source


def _paths(values: Sequence[str]) -> tuple[str, ...]:
    paths = tuple(values)
    if not paths or any(not isinstance(path, str) for path in paths):
        raise SourceInputError("consumed-input paths must be nonempty strings")
    if paths != tuple(sorted(set(paths), key=lambda path: path.encode("utf-8"))):
        raise SourceInputError("consumed-input paths must be bytewise sorted and unique")
    for path in paths:
        parsed = PurePosixPath(path)
        if (
            not path
            or parsed.is_absolute()
            or parsed.as_posix() != path
            or any(part in ("", ".", "..") for part in parsed.parts)
            or any(character in path for character in ("\0", "\n", "\r", "\\"))
        ):
            raise SourceInputError("consumed-input path is not canonical and relative")
    return paths


def _committed_entries(source: _GitSource, commit: str) -> dict[str, tuple[bytes, bytes]]:
    entries: dict[str, tuple[bytes, bytes]] = {}
    try:
        for record in source.run("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not record:
                continue
            metadata, encoded_path = record.split(b"\t", 1)
            mode, kind, object_id = metadata.split(b" ")
            path = encoded_path.decode("utf-8")
            if kind == b"blob" and mode in (b"100644", b"100755"):
                entries[path] = (mode, object_id)
    except (UnicodeError, ValueError) as error:
        raise SourceInputError("committed input tree contains malformed entries") from error
    return entries


def _require_worktree_input(source: _GitSource, path: str, entry: tuple[bytes, bytes]) -> None:
    target = source.root
    try:
        for part in PurePosixPath(path).parts:
            target /= part
            if target.is_symlink():
                raise SourceInputError("consumed-input path traverses a symlink")
        metadata = target.stat()
        if not stat.S_ISREG(metadata.st_mode):
            raise SourceInputError("consumed input is not a regular file")
        mode = b"100755" if metadata.st_mode & 0o111 else b"100644"
        object_id = source.run("hash-object", "--stdin", content=target.read_bytes()).strip()
        if (mode, object_id) != entry:
            raise SourceInputError(f"consumed input differs from its exact commit: {path}")
    except OSError as error:
        raise SourceInputError(f"consumed input is unavailable: {path}") from error


def _tree(source: _GitSource, entries: dict[str, tuple[bytes, bytes]]) -> str:
    directories: dict[str, dict[str, tuple[bytes, bytes]]] = {"": {}}
    for path, entry in entries.items():
        parts = path.split("/")
        parent = ""
        for part in parts[:-1]:
            parent = parent + "/" + part if parent else part
            directories.setdefault(parent, {})
        directories[parent][parts[-1]] = entry
    for directory in sorted(
        directories, key=lambda path: len(PurePosixPath(path).parts), reverse=True
    ):
        rows = directories[directory]
        content = b"".join(
            mode + b" " + name.encode("utf-8") + b"\0" + bytes.fromhex(object_id.decode("ascii"))
            for name, (mode, object_id) in sorted(
                rows.items(),
                key=lambda row: (row[0] + ("/" if row[1][0] == b"40000" else "")).encode("utf-8"),
            )
        )
        identity = source.run("hash-object", "-w", "-t", "tree", "--stdin", content=content).strip()
        if not directory:
            return identity.decode("ascii")
        parent, _, name = directory.rpartition("/")
        directories[parent][name] = (b"40000", identity)
    raise SourceInputError("consumed-input tree is empty")


def verified_input_tree(
    root: Path,
    consumed_paths: Sequence[str],
    *,
    revision: str = "HEAD",
    verify_worktree: bool = True,
    git_executable: Path | None = None,
) -> SourceInputTree:
    """Project exact committed inputs; optionally refuse every consumed worktree difference.

    The existing owner supplies its actual read set, including any untracked/ignored
    candidate input. This function never substitutes rerun selection for that read set.
    Replay of a retained old build uses its original revision, without relabelling it.
    """
    paths = _paths(consumed_paths)
    if revision != "HEAD" and _OBJECT_ID.fullmatch(revision) is None:
        raise SourceInputError("source revision must be HEAD or an exact Git object ID")
    source = _source(root, git_executable)
    commit = source.run("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").strip()
    if _OBJECT_ID.fullmatch(commit.decode("ascii")) is None:
        raise SourceInputError("source commit is malformed")
    object_format = source.run("rev-parse", "--show-object-format").strip().decode("ascii")
    if object_format not in ("sha1", "sha256"):
        raise SourceInputError("source Git object format is unsupported")
    entries = _committed_entries(source, commit.decode("ascii"))
    selected: dict[str, tuple[bytes, bytes]] = {}
    if verify_worktree:
        source.run(
            "diff", "--cached", "--exit-code", "--no-ext-diff", commit.decode("ascii"), "--", *paths
        )

    answers = materialize_answer_inputs(
        source.root,
        paths,
        lambda path: source.run("cat-file", "blob", commit.decode("ascii") + ":" + path),
        lambda payload: source.run("hash-object", "-w", "--stdin", content=payload).strip(),
        retained_entries=None if verify_worktree else entries,
    )
    for path in paths:
        if path in answers:
            if path in entries and entries[path] != answers[path]:
                raise SourceInputError(f"consumed answer differs from its exact commit: {path}")
            selected[path] = answers[path]
            continue
        if path not in entries:
            raise SourceInputError(f"consumed input is untracked, ignored or unsupported: {path}")
        selected[path] = entries[path]
        if verify_worktree:
            _require_worktree_input(source, path, selected[path])
    tree = _tree(source, selected)
    return SourceInputTree(tree, object_format, len(paths), commit.decode("ascii"))


def verify_input_tree_object(
    root: Path, tree: str, consumed_paths: Sequence[str], *, git_executable: Path | None = None
) -> None:
    """Resolve locally materialized runtime inputs; transport clones must recompute them."""
    paths = _paths(consumed_paths)
    if _OBJECT_ID.fullmatch(tree) is None:
        raise SourceInputError("consumed-input tree ID is malformed")
    source = _source(root, git_executable)
    try:
        source.run("cat-file", "-e", tree + "^{tree}")
    except SourceInputError as error:
        raise SourceInputError(
            "runtime consumed-input tree is absent in this clone. Recompute it from the "
            "actual producing checkout before verification; do not trust a source hash or "
            "reuse a report without its source objects. This integrity invariant is non-waivable."
        ) from error
    entries = _committed_entries(source, tree)
    if set(entries) != set(paths) or _tree(source, entries) != tree:
        raise SourceInputError("consumed-input tree paths or identity differ")
    for _mode, object_id in entries.values():
        source.run("cat-file", "-e", object_id.decode("ascii") + "^{blob}")


def untracked_input_candidates(
    root: Path, *, git_executable: Path | None = None
) -> tuple[str, ...]:
    """Include ignored new inputs; exclude only the existing declared generated outputs."""
    source = _source(root, git_executable)
    content = source.run(
        "ls-files",
        "--others",
        "-z",
        *(f"--exclude={pattern}" for pattern in GENERATED_OUTPUT_PATTERNS),
    )
    return tuple(path.decode("utf-8") for path in content.split(b"\0") if path)


def input_tree_paths(
    root: Path, tree: str, *, git_executable: Path | None = None
) -> tuple[str, ...]:
    if _OBJECT_ID.fullmatch(tree) is None:
        raise SourceInputError("consumed-input tree ID is malformed")
    return tuple(sorted(_committed_entries(_source(root, git_executable), tree)))


def input_tree_file(
    root: Path, tree: str, path: str, *, git_executable: Path | None = None
) -> bytes:
    _paths((path,))
    if _OBJECT_ID.fullmatch(tree) is None:
        raise SourceInputError("consumed-input tree ID is malformed")
    return _source(root, git_executable).run("cat-file", "blob", tree + ":" + path)


def tracked_input_paths(root: Path, *, git_executable: Path | None = None) -> tuple[str, ...]:
    """Enumerate the actual index; capture separately authenticates every selected input."""
    return tuple(
        path.decode("utf-8")
        for path in _source(root, git_executable).run("ls-files", "-z").split(b"\0")
        if path
    )


def _is_python_producer_path(path: str, roots: tuple[str, ...]) -> bool:
    shared_map = importlib.import_module("kamerton_smoke.shared_code_map")
    return not shared_map.is_non_python_shared_code_path(path) and any(
        path.startswith(owner + "/") for owner in roots
    )


def python_project_inputs(
    root: Path,
    engine_id: str,
    layout: Mapping[str, object],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Discover actual Python owner roots, including replay from a retained subset tree."""
    # Loaded lazily so importing kamerton_smoke.source_inputs keeps its exact five-module seam.
    python_layout = importlib.import_module("kamerton_smoke.python_layout")
    try:
        resolved = python_layout.resolve_python_producer_package(engine_id, layout)
    except python_layout.PythonLayoutError as error:
        raise SourceInputError(str(error)) from error
    production = resolved.production_root
    _paths((production,))
    native = PurePosixPath(production).parent
    roots = (
        "canonical-reference/src",
        str(native),
        "src/python/shared/src",
        "tools/test-harness/src",
        "tools/quality/src",
    )
    version_path = resolved.versions_path
    _paths((version_path,))
    metadata = {
        "spec/python-package-layout.json",
        "spec/quality-gates.json",
        version_path,
    }
    project_inputs = {
        ".python-version",
        "pyproject.toml",
        "canonical-reference/pyproject.toml",
        (native.parent / "pyproject.toml").as_posix(),
    }
    available = (
        tracked_input_paths(root, git_executable=git_executable)
        if source_tree is None
        else input_tree_paths(root, source_tree, git_executable=git_executable)
    )
    if source_tree is None:
        for path in untracked_input_candidates(root, git_executable=git_executable):
            if "__pycache__" not in PurePosixPath(path).parts and _is_python_producer_path(
                path, roots
            ):
                raise SourceInputError(f"uncommitted producer source: {path}")
    selected_paths = metadata | {
        path
        for path in available
        if path in project_inputs
        or path.startswith("requirements/")
        or _is_python_producer_path(path, roots)
    }
    return _paths(tuple(sorted(selected_paths, key=lambda path: path.encode("utf-8"))))


def _version_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and all("!" <= item <= "~" for item in value)


def _version_document(payload: bytes) -> dict[str, dict[str, str]]:
    try:
        document = json.loads(payload, object_pairs_hook=object_without_duplicate_keys)
    except DuplicateJsonKeyError as error:
        raise SourceInputError("source-owned versions contain duplicate names") from error
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise SourceInputError("source-owned version JSON is malformed") from error
    if not isinstance(document, dict) or set(document) != set(VERSION_CATEGORIES):
        raise SourceInputError("source-owned version categories are incomplete or unknown")
    for mapping in document.values():
        if not isinstance(mapping, dict) or any(
            not _version_identifier(key)
            or not _version_identifier(value)
            or value.isdecimal()
            or _OPAQUE_VERSION_DIGEST.fullmatch(value) is not None
            for key, value in mapping.items()
        ):
            raise SourceInputError("source-owned versions require explicit semantic identifiers")
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    if canonical != payload:
        raise SourceInputError("source-owned version JSON is not canonical")
    return document


def _consumer_version_keys(value: object) -> dict[str, list[str]]:
    if not isinstance(value, dict) or set(value) != set(VERSION_CATEGORIES):
        raise SourceInputError("consumer version-key categories are incomplete or unknown")
    for names in value.values():
        if not isinstance(names, list) or any(not _version_identifier(name) for name in names):
            raise SourceInputError("consumer version keys must be explicit identifier lists")
        if names != sorted(set(names)):
            raise SourceInputError("consumer version keys must be sorted and unique")
    return value


def project_consumed_versions(
    root: Path,
    consumed_paths: Sequence[str],
    declaration: Mapping[str, object],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Project actual interpreted meanings from one source input, not a duplicated version map.

    The caller binds these paths with verified_input_tree; selecting values alone is not proof.
    Replay reads the original Git blob, never today's declaration or source resource.
    """
    path = declaration.get("versions_path")
    if not isinstance(path, str) or path not in _paths(consumed_paths):
        raise SourceInputError("semantic version resource is not an actual consumed input")
    _paths((path,))
    if source_tree is None:
        target = root
        for part in PurePosixPath(path).parts:
            target /= part
            if target.is_symlink():
                raise SourceInputError("source-owned version resource traverses a symlink")
        payload = target.read_bytes()
    else:
        payload = input_tree_file(root, source_tree, path, git_executable=git_executable)
    document = _version_document(payload)
    keys = _consumer_version_keys(declaration.get("version_keys"))
    if any(not set(names).issubset(document[category]) for category, names in keys.items()):
        raise SourceInputError("consumer requests an unknown source-owned semantic version")
    return {
        category: {name: document[category][name] for name in keys[category]}
        for category in VERSION_CATEGORIES
    }

"""Benchmark-owned Git source-tree and consumed-version identity calculation."""

from __future__ import annotations

import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kamerton_smoke.input_ownership import (
    GENERATED_OUTPUT_PATTERNS,
    SourceInputError,
    materialize_answer_inputs,
)

from ..jsonio import JsonObject, load_json, parse_json_bytes
from .benchmark_source_versions import project_versions_from_payload
from .git_runner import (
    HEX_OBJECT_ID_PATTERN as _HEX_OBJECT_ID,
)
from .git_runner import (
    BenchmarkSourceError,
    GitRunner,
    open_git_runner,
)

REGULAR_BLOB_MODES = frozenset({"100644", "100755"})


@dataclass(frozen=True, slots=True)
class BenchmarkSourceTree:
    """Verified Git tree identity for one declared engine consumed-input closure."""

    tree: str
    object_format: str
    file_count: int
    commit: str


def _open_runner(root: Path, git_executable: Path | None) -> GitRunner:
    return open_git_runner(root, git_executable=git_executable)


def validate_consumed_paths(values: Sequence[str]) -> tuple[str, ...]:
    ordered = tuple(values)
    if not ordered or any(not isinstance(item, str) for item in ordered):
        raise BenchmarkSourceError("consumed paths must be non-empty strings")
    canonical_order = tuple(sorted(set(ordered), key=lambda item: item.encode("utf-8")))
    if ordered != canonical_order:
        raise BenchmarkSourceError("consumed paths must be unique and UTF-8 sorted")
    for item in ordered:
        posix = PurePosixPath(item)
        if (
            not item
            or posix.is_absolute()
            or posix.as_posix() != item
            or any(segment in {"", ".", ".."} for segment in posix.parts)
            or any(char in item for char in ("\0", "\n", "\r", "\\"))
        ):
            raise BenchmarkSourceError("consumed path is not canonical and relative")
    return ordered


def _tree_entries(runner: GitRunner, target: str) -> dict[str, tuple[str, str, str]]:
    entries: dict[str, tuple[str, str, str]] = {}
    raw = runner.execute("ls-tree", "-r", "-z", target)
    try:
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            header, raw_path = entry.split(b"\t", 1)
            mode_bytes, kind_bytes, oid_bytes = header.split(b" ")
            mode = mode_bytes.decode("ascii")
            kind = kind_bytes.decode("ascii")
            oid = oid_bytes.decode("ascii")
            rel_path = raw_path.decode("utf-8")
            entries[rel_path] = (mode, kind, oid)
    except (UnicodeError, ValueError) as error:
        raise BenchmarkSourceError("Git tree listing contains malformed entries") from error
    return entries


def _tree_blobs(runner: GitRunner, target: str) -> dict[str, tuple[str, str]]:
    return {
        rel_path: (mode, oid)
        for rel_path, (mode, kind, oid) in _tree_entries(runner, target).items()
        if kind == "blob" and mode in REGULAR_BLOB_MODES
    }


def _assemble_git_tree(runner: GitRunner, blobs: Mapping[str, tuple[str, str]]) -> str:
    """Build the exact Git tree object bottom-up using native ``git mktree -z``."""
    if not blobs:
        raise BenchmarkSourceError("cannot construct an empty consumed-input tree")
    nodes: dict[str, dict[str, tuple[str, str, str]]] = {"": {}}
    for rel_path, (mode, oid) in blobs.items():
        segments = rel_path.split("/")
        folder = ""
        for part in segments[:-1]:
            folder = f"{folder}/{part}" if folder else part
            nodes.setdefault(folder, {})
        nodes[folder][segments[-1]] = (mode, "blob", oid)
    depth_sorted = sorted(
        nodes,
        key=lambda folder: (len(PurePosixPath(folder).parts), folder),
        reverse=True,
    )
    for folder in depth_sorted:
        records = bytearray()
        for leaf_name, (mode, kind, oid) in nodes[folder].items():
            records.extend(f"{mode} {kind} {oid}\t{leaf_name}\x00".encode())
        tree_oid = (
            runner.execute("mktree", "-z", stdin_bytes=bytes(records)).strip().decode("ascii")
        )
        if not folder:
            return tree_oid
        parent, _, child_name = folder.rpartition("/")
        nodes[parent][child_name] = ("040000", "tree", tree_oid)
    raise BenchmarkSourceError("failed to materialize root tree object")


def _verify_live_file(runner: GitRunner, rel_path: str, expected: tuple[str, str]) -> None:
    current = runner.worktree
    try:
        for segment in PurePosixPath(rel_path).parts:
            current /= segment
            if current.is_symlink():
                raise BenchmarkSourceError(f"consumed path traverses symlink: {rel_path}")
        info = current.stat()
        if not stat.S_ISREG(info.st_mode):
            raise BenchmarkSourceError(f"consumed path is not a regular file: {rel_path}")
        file_mode = "100755" if info.st_mode & 0o111 else "100644"
        blob_oid = (
            runner.execute("hash-object", "--stdin", stdin_bytes=current.read_bytes())
            .strip()
            .decode("ascii")
        )
        if (file_mode, blob_oid) != expected:
            raise BenchmarkSourceError(f"worktree file differs from commit: {rel_path}")
    except OSError as error:
        raise BenchmarkSourceError(f"cannot read consumed input: {rel_path}") from error


def _select_verified_blobs(
    runner: GitRunner,
    paths: tuple[str, ...],
    committed: Mapping[str, tuple[str, str]],
    materialized: Mapping[str, tuple[bytes, bytes]],
    *,
    verify_worktree: bool,
) -> dict[str, tuple[str, str]]:
    selected: dict[str, tuple[str, str]] = {}
    for rel_path in paths:
        if rel_path in materialized:
            raw_mode, raw_oid = materialized[rel_path]
            answer_entry = (raw_mode.decode("ascii"), raw_oid.decode("ascii"))
            if rel_path in committed and committed[rel_path] != answer_entry:
                raise BenchmarkSourceError(f"answer input disagrees with commit: {rel_path}")
            selected[rel_path] = answer_entry
            continue
        if rel_path not in committed:
            raise BenchmarkSourceError(f"consumed input absent from commit: {rel_path}")
        selected[rel_path] = committed[rel_path]
        if verify_worktree:
            _verify_live_file(runner, rel_path, selected[rel_path])
    return selected


def verified_input_tree(
    root: Path,
    consumed_paths: Sequence[str],
    *,
    revision: str = "HEAD",
    verify_worktree: bool = True,
    git_executable: Path | None = None,
) -> BenchmarkSourceTree:
    """Compute an exact Git tree identity over declared inputs using benchmark-owned code."""
    paths = validate_consumed_paths(consumed_paths)
    if revision != "HEAD" and _HEX_OBJECT_ID.fullmatch(revision) is None:
        raise BenchmarkSourceError("revision must be HEAD or an exact Git object ID")
    runner = _open_runner(root, git_executable)
    commit = (
        runner.execute("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
        .strip()
        .decode("ascii")
    )
    if _HEX_OBJECT_ID.fullmatch(commit) is None:
        raise BenchmarkSourceError("resolved commit ID is malformed")
    obj_format = runner.execute("rev-parse", "--show-object-format").strip().decode("ascii")
    if obj_format not in {"sha1", "sha256"}:
        raise BenchmarkSourceError("unsupported Git object format")
    committed = _tree_blobs(runner, commit)
    if verify_worktree:
        runner.execute("diff", "--cached", "--exit-code", "--no-ext-diff", commit, "--", *paths)
    raw_committed = {
        key: (mode.encode("ascii"), oid.encode("ascii")) for key, (mode, oid) in committed.items()
    }
    try:
        materialized = materialize_answer_inputs(
            runner.worktree,
            paths,
            lambda rel: runner.execute("cat-file", "blob", f"{commit}:{rel}"),
            lambda data: runner.execute("hash-object", "-w", "--stdin", stdin_bytes=data).strip(),
            retained_entries=None if verify_worktree else raw_committed,
        )
    except SourceInputError as error:
        raise BenchmarkSourceError(str(error)) from error
    selected = _select_verified_blobs(
        runner, paths, committed, materialized, verify_worktree=verify_worktree
    )
    tree_oid = _assemble_git_tree(runner, selected)
    return BenchmarkSourceTree(tree_oid, obj_format, len(paths), commit)


def verify_input_tree_object(
    root: Path, tree: str, consumed_paths: Sequence[str], *, git_executable: Path | None = None
) -> None:
    """Authenticate a materialized Git tree object and every constituent blob."""
    paths = validate_consumed_paths(consumed_paths)
    if _HEX_OBJECT_ID.fullmatch(tree) is None:
        raise BenchmarkSourceError("tree object ID is malformed")
    runner = _open_runner(root, git_executable)
    try:
        runner.execute("cat-file", "-e", f"{tree}^{{tree}}")
    except BenchmarkSourceError as error:
        raise BenchmarkSourceError(
            "consumed-input tree object is absent in this clone; recompute it from the "
            "producing checkout before verification"
        ) from error
    entries = _tree_entries(runner, tree)
    blobs = {
        rel_path: (mode, oid)
        for rel_path, (mode, kind, oid) in entries.items()
        if kind == "blob" and mode in REGULAR_BLOB_MODES
    }
    if (
        len(blobs) != len(entries)
        or set(blobs) != set(paths)
        or _assemble_git_tree(runner, blobs) != tree
    ):
        raise BenchmarkSourceError("tree object paths or canonical tree digest differ")
    for _mode, blob_oid in blobs.values():
        runner.execute("cat-file", "-e", f"{blob_oid}^{{blob}}")


def untracked_input_candidates(
    root: Path, *, git_executable: Path | None = None
) -> tuple[str, ...]:
    """List untracked or ignored files outside declared generated-output directories."""
    runner = _open_runner(root, git_executable)
    listing = runner.execute(
        "ls-files",
        "--others",
        "-z",
        *(f"--exclude={pattern}" for pattern in GENERATED_OUTPUT_PATTERNS),
    )
    return tuple(item.decode("utf-8") for item in listing.split(b"\0") if item)


def tracked_input_paths(root: Path, *, git_executable: Path | None = None) -> tuple[str, ...]:
    """Enumerate Git-tracked paths from the worktree index."""
    listing = _open_runner(root, git_executable).execute("ls-files", "-z")
    return tuple(item.decode("utf-8") for item in listing.split(b"\0") if item)


def index_entries(
    root: Path, *, git_executable: Path | None = None
) -> tuple[tuple[str, str, str], ...]:
    """Enumerate ``(path, mode, stage)`` tuples from the Git worktree index."""
    raw = _open_runner(root, git_executable).execute("ls-files", "--stage", "-z")
    entries: list[tuple[str, str, str]] = []
    try:
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            header, raw_path = entry.split(b"\t", 1)
            mode_bytes, _oid_bytes, stage_bytes = header.split(b" ")
            entries.append(
                (
                    raw_path.decode("utf-8"),
                    mode_bytes.decode("ascii"),
                    stage_bytes.decode("ascii"),
                )
            )
    except (UnicodeError, ValueError) as error:
        raise BenchmarkSourceError("Git index listing contains malformed entries") from error
    return tuple(entries)


def tree_entries(
    root: Path, tree: str, *, git_executable: Path | None = None
) -> dict[str, tuple[str, str, str]]:
    """Return ``path -> (mode, kind, oid)`` entries from a verified Git tree object."""
    if _HEX_OBJECT_ID.fullmatch(tree) is None:
        raise BenchmarkSourceError("tree object ID is malformed")
    return _tree_entries(_open_runner(root, git_executable), tree)


def input_tree_paths(
    root: Path, tree: str, *, git_executable: Path | None = None
) -> tuple[str, ...]:
    """Return sorted blob paths contained inside a materialized Git tree object."""
    if _HEX_OBJECT_ID.fullmatch(tree) is None:
        raise BenchmarkSourceError("tree object ID is malformed")
    return tuple(sorted(_tree_blobs(_open_runner(root, git_executable), tree)))


def commit_tree_object(root: Path, revision: str, *, git_executable: Path | None = None) -> str:
    """Resolve the complete root Git tree object ID for HEAD or an exact commit ID."""
    if revision != "HEAD" and _HEX_OBJECT_ID.fullmatch(revision) is None:
        raise BenchmarkSourceError("revision must be HEAD or an exact Git object ID")
    tree_oid = (
        _open_runner(root, git_executable)
        .execute("rev-parse", "--verify", "--end-of-options", f"{revision}^{{tree}}")
        .strip()
        .decode("ascii")
    )
    if _HEX_OBJECT_ID.fullmatch(tree_oid) is None:
        raise BenchmarkSourceError("resolved commit tree ID is malformed")
    return tree_oid


def input_tree_file(
    root: Path, tree: str, path: str, *, git_executable: Path | None = None
) -> bytes:
    """Read raw blob bytes for one path inside a verified Git tree object."""
    validate_consumed_paths((path,))
    if _HEX_OBJECT_ID.fullmatch(tree) is None:
        raise BenchmarkSourceError("tree object ID is malformed")
    return _open_runner(root, git_executable).execute("cat-file", "blob", f"{tree}:{path}")


def source_json(
    root: Path, path: str, tree: str | None, git_executable: Path | None = None
) -> JsonObject:
    """Read a source-owned JSON input from the live tree or an authenticated Git tree object."""
    return (
        load_json(root / path, "source-owned build input")
        if tree is None
        else parse_json_bytes(
            input_tree_file(root, tree, path, git_executable=git_executable),
            "original source-owned build input",
        )
    )


def project_consumed_versions(
    root: Path,
    consumed_paths: Sequence[str],
    declaration: Mapping[str, object],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> JsonObject:
    """Read and project source-owned semantic versions independently from live or tree bytes."""
    versions_path = declaration.get("versions_path")
    if not isinstance(versions_path, str) or versions_path not in validate_consumed_paths(
        consumed_paths
    ):
        raise BenchmarkSourceError("versions_path is absent from declared consumed inputs")
    validate_consumed_paths((versions_path,))
    if source_tree is None:
        current = root
        for segment in PurePosixPath(versions_path).parts:
            current /= segment
            if current.is_symlink():
                raise BenchmarkSourceError("versions_path traverses a symlink")
        payload = current.read_bytes()
    else:
        payload = input_tree_file(root, source_tree, versions_path, git_executable=git_executable)
    try:
        return project_versions_from_payload(payload, declaration)
    except ValueError as error:
        raise BenchmarkSourceError(str(error)) from error


__all__ = [
    "REGULAR_BLOB_MODES",
    "BenchmarkSourceError",
    "BenchmarkSourceTree",
    "commit_tree_object",
    "index_entries",
    "input_tree_file",
    "input_tree_paths",
    "project_consumed_versions",
    "source_json",
    "tracked_input_paths",
    "tree_entries",
    "untracked_input_candidates",
    "validate_consumed_paths",
    "verified_input_tree",
    "verify_input_tree_object",
]

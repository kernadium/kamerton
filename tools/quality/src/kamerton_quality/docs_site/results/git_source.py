"""Exact Git object loading and verified public source provenance for preview results."""

from __future__ import annotations

import hashlib
import os
import re
from functools import cache
from pathlib import Path

from kamerton_benchmark.runtime.git_runner import (
    SHA1_OBJECT_ID_PATTERN,
    BenchmarkSourceError,
    GitRunner,
    open_git_runner,
)

from .reproduction import ReleasedCode

_COMMIT_TREE = re.compile(rb"tree ([0-9a-f]{40}|[0-9a-f]{64})\n")
_RESULTS_TREE = re.compile(rb"040000 tree ([0-9a-f]{40})\tresults\0")
_RUN_DURATIONS_TREE = re.compile(rb"040000 tree ([0-9a-f]{40})\trun-durations\0")


def open_results_checkout(root: Path, checkout: Path) -> GitRunner:
    try:
        return open_git_runner(checkout, tool_root=root)
    except BenchmarkSourceError:
        raise ValueError("results checkout is unavailable or not a Git worktree root") from None


def commit_root_tree(runner: GitRunner, revision: str, *, message: str) -> str:
    commit_bytes = object_bytes(runner, "commit", revision)
    root_tree = _COMMIT_TREE.match(commit_bytes)
    if root_tree is None or len(root_tree[1]) != len(revision):
        raise ValueError(message)
    tree_id = root_tree[1].decode("ascii")
    object_bytes(runner, "tree", tree_id)
    return tree_id


def _subtree_blob_entries(
    runner: GitRunner,
    revision: str,
    directory: str,
    pattern: re.Pattern[bytes],
    *,
    invalid_message: str,
) -> list[bytes]:
    try:
        commit = runner.execute_result("cat-file", "-t", revision)
    except BenchmarkSourceError:
        raise ValueError("results revision cannot be queried from Git") from None
    if commit.returncode:
        raise ValueError("results revision is unavailable in the results checkout")
    if commit.stdout != b"commit\n":
        raise ValueError("the results pin does not name a Git commit")
    tree_id = commit_root_tree(
        runner, revision, message="results commit lacks an exact Git root tree"
    )
    try:
        entries = runner.execute("ls-tree", "-z", tree_id, "--", directory)
    except BenchmarkSourceError:
        raise ValueError("cannot read the results commit tree") from None
    if not entries:
        return []
    subtree = pattern.fullmatch(entries)
    if subtree is None:
        raise ValueError(invalid_message)
    subtree_id = subtree[1].decode("ascii")
    object_bytes(runner, "tree", subtree_id)
    try:
        files = runner.execute("ls-tree", "-z", subtree_id)
    except BenchmarkSourceError:
        raise ValueError(f"cannot read the {directory} files from Git") from None
    return files.split(b"\0")[:-1]


def result_blob_entries(runner: GitRunner, revision: str) -> list[bytes]:
    return _subtree_blob_entries(
        runner,
        revision,
        "results",
        _RESULTS_TREE,
        invalid_message="results directory is not a regular Git tree",
    )


def run_duration_blob_entries(runner: GitRunner, revision: str) -> list[bytes]:
    return _subtree_blob_entries(
        runner,
        revision,
        "run-durations",
        _RUN_DURATIONS_TREE,
        invalid_message="run-durations directory is not a regular Git tree",
    )


def object_bytes(runner: GitRunner, kind: str, identity: str) -> bytes:
    try:
        content = runner.execute("cat-file", kind, identity)
    except BenchmarkSourceError:
        raise ValueError("cannot read exact Git object bytes at results revision") from None
    header = f"{kind} {len(content)}\0".encode("ascii")
    hash_bytes = hashlib.sha1 if SHA1_OBJECT_ID_PATTERN.fullmatch(identity) else hashlib.sha256
    if hash_bytes(header + content, usedforsecurity=False).hexdigest() != identity:
        raise ValueError("cannot read exact Git object bytes at results revision")
    return content


def _released_code_at(
    runner: GitRunner, revision: str, *, unavailable_message: str
) -> ReleasedCode:
    try:
        tree_id = commit_root_tree(
            runner, revision, message="public source commit lacks an exact Git root tree"
        )
    except BenchmarkSourceError, ValueError:
        raise ValueError(unavailable_message) from None

    def entry(path: str) -> tuple[bytes, bytes, bytes] | None:
        try:
            data = runner.execute_result(
                "--literal-pathspecs", "ls-tree", "-z", revision, "--", path
            )
        except BenchmarkSourceError:
            return None
        header, _, name = data.stdout.partition(b"\t")
        match = re.fullmatch(rb"([0-7]+) (blob|tree) ([0-9a-f]+)", header)
        if data.returncode or name != os.fsencode(path) + b"\0" or match is None:
            return None
        return match[1], match[2], match[3]

    @cache
    def read_file(path: str) -> bytes | None:
        leaf = entry(path)
        if leaf is None or leaf[:2] not in {(b"100644", b"blob"), (b"100755", b"blob")}:
            return None
        return object_bytes(runner, "blob", leaf[2].decode("ascii"))

    @cache
    def contains_scope(scope: str) -> bool:
        leaf = entry(scope)
        return leaf is not None and leaf[:2] == (b"040000", b"tree")

    return ReleasedCode(revision, tree_id, read_file, contains_scope)


def _verify_strict_ancestor(runner: GitRunner, earlier_revision: str, revision: str) -> None:
    if earlier_revision == revision:
        raise ValueError(
            "earlier public source commit must be a strict ancestor of the pinned "
            "public source commit"
        )
    try:
        ancestry = runner.execute_result("merge-base", "--is-ancestor", earlier_revision, revision)
    except BenchmarkSourceError:
        raise ValueError(
            "earlier public source ancestry cannot be verified in this source checkout"
        ) from None
    if ancestry.returncode == 1:
        raise ValueError(
            "earlier public source commit is not an ancestor of the pinned public source commit"
        )
    if ancestry.returncode != 0:
        raise ValueError(
            "earlier public source ancestry cannot be verified in this source checkout"
        )


def released_sources(
    root: Path, revision: str | None, earlier_revision: str | None = None
) -> tuple[ReleasedCode | None, ReleasedCode | None]:
    if revision is None:
        if earlier_revision is not None:
            raise ValueError("earlier public source revision requires a public source revision")
        return None, None
    try:
        runner = open_git_runner(root, tool_root=root)
    except BenchmarkSourceError:
        raise ValueError(
            "verified public source commit is unavailable in this source checkout"
        ) from None
    pinned = _released_code_at(
        runner,
        revision,
        unavailable_message="verified public source commit is unavailable in this source checkout",
    )
    if earlier_revision is None:
        return pinned, None
    earlier = _released_code_at(
        runner,
        earlier_revision,
        unavailable_message="earlier public source commit is unavailable in this source checkout",
    )
    _verify_strict_ancestor(runner, earlier_revision, revision)
    return pinned, earlier

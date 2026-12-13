"""Verified Git commit, root tree, and VERSION binding for public result export."""

from __future__ import annotations

from pathlib import Path

from ...jsonio import BenchmarkError, JsonObject, require_object, require_string
from ...runtime.benchmark_source_tree import commit_tree_object
from ...runtime.git_runner import HEX_OBJECT_ID_PATTERN, BenchmarkSourceError, open_git_runner


def _checkout_source_fields(report: JsonObject) -> tuple[str | None, bool | None]:
    checkout = report.get("source_checkout")
    if not isinstance(checkout, dict):
        return None, None
    raw_commit = checkout.get("commit")
    raw_match = checkout.get("commit_matches_bound_source")
    return (
        raw_commit if isinstance(raw_commit, str) else None,
        raw_match if isinstance(raw_match, bool) else None,
    )


def bundle_source_commit(raw: JsonObject, report: JsonObject) -> str | None:
    binding = require_object(raw.get("binding"), "bundle binding")
    bound_commit = binding.get("source_commit")
    checkout_commit, matches_bound = _checkout_source_fields(report)
    if matches_bound is False:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "verified bundle source differs from its recorded checkout commit",
        )
    if bound_commit is not None:
        commit = require_string(bound_commit, "bundle source commit")
        if HEX_OBJECT_ID_PATTERN.fullmatch(commit) is None:
            raise BenchmarkError("BENCH_PUBLIC_RESULT", "bundle source commit is invalid")
        if checkout_commit is not None and checkout_commit != commit:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                "bundle checkout commit differs from bound source commit",
            )
        return commit
    if (
        matches_bound is True
        and checkout_commit is not None
        and HEX_OBJECT_ID_PATTERN.fullmatch(checkout_commit) is not None
    ):
        return checkout_commit
    return None


def verified_bundle_source(root: Path, bundle_commit: str | None) -> tuple[str, str, str]:
    """Verify commit object, root Git tree ID, and matching VERSION; refuse absent commit."""
    if bundle_commit is None:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT_VERSION",
            "verified bundle does not record a source commit to verify VERSION",
        )
    checkout_version = (root / "VERSION").read_text(encoding="ascii").strip()
    try:
        runner = open_git_runner(root)
        if runner.execute("cat-file", "-t", bundle_commit).strip() != b"commit":
            raise BenchmarkSourceError("bundle source revision is not a Git commit")
        bundle_tree = commit_tree_object(root, bundle_commit)
        committed = runner.execute("show", f"{bundle_commit}:VERSION")
        bundle_version = committed.decode("ascii").strip()
    except (BenchmarkSourceError, UnicodeDecodeError) as error:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT_VERSION",
            "bundle source commit or its VERSION file is unavailable in repository",
        ) from error
    if bundle_version != checkout_version:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT_VERSION",
            "exporting checkout VERSION differs from bundle source commit VERSION",
        )
    return bundle_version, bundle_commit, bundle_tree


def checkout_head_source(root: Path) -> tuple[str, str, str]:
    """Resolve verified (version, HEAD commit, HEAD root tree) for no-bundle public rows."""
    try:
        runner = open_git_runner(root)
        head_commit = (
            runner.execute("rev-parse", "--verify", "--end-of-options", "HEAD^{commit}")
            .strip()
            .decode("ascii")
        )
        if HEX_OBJECT_ID_PATTERN.fullmatch(head_commit) is None:
            raise BenchmarkSourceError("exporting checkout HEAD commit is invalid")
    except (BenchmarkSourceError, UnicodeDecodeError) as error:
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            "exporting checkout HEAD commit or root tree is unavailable",
        ) from error
    return verified_bundle_source(root, head_commit)


def _bind_context_object_id(
    context: JsonObject,
    field: str,
    expected: str,
    *,
    label: str,
    target_label: str,
) -> None:
    entry = require_object(context.get(field), f"run context {label}")
    status = entry.get("status")
    if status == "recorded":
        claimed = require_string(entry.get("value"), f"public {label}")
        if claimed != expected:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT", f"{label} differs from verified {target_label}"
            )
        return
    if status != "not_recorded" or entry.get("value") is not None:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", f"{label} is not a verified public object id")
    context[field] = {"status": "recorded", "value": expected}


def bind_source_object_ids(
    context: JsonObject,
    expected_commit: str,
    expected_tree: str,
    *,
    commit_label: str,
    tree_label: str,
) -> JsonObject:
    bound: JsonObject = dict(context)
    for field, expected, label, target_label in (
        ("source_revision", expected_commit, "source revision", commit_label),
        ("source_tree", expected_tree, "source tree", tree_label),
    ):
        _bind_context_object_id(bound, field, expected, label=label, target_label=target_label)
    return bound

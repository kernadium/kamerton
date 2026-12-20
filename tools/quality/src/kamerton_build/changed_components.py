"""Shared components that a change against the comparison reference touches.

A scoped check selects the engines of its family. The shared components (the harness, the quality
tools, the canonical reference, the TUI) belong to no family, so a change to one of them would
reach the merge unchecked. A component counts as changed when a file under its registered path
differs from the comparison reference, in a commit, in the working tree, or as a new file.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import shared_tools
from .registry import BuildError


def _git_names(root: Path, *arguments: str) -> list[str]:
    try:
        result = subprocess.run(
            [shared_tools.git_executable(root), "-C", str(root), *arguments],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise BuildError(
            f"Cannot list the files changed against the comparison reference ({error}); "
            "no shared component can be left out.",
            2,
        ) from error
    try:
        listing = result.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BuildError(
            "A changed file has a name that is not valid UTF-8; "
            "no shared component can be left out.",
            2,
        ) from error
    return [name for name in listing.split("\0") if name]


def changed_paths(root: Path, comparison_ref: str) -> list[str]:
    """Files that differ from the reference (committed, staged or edited) and new files.

    The comparison is against the reference itself, not against its merge base with HEAD.
    """
    return [
        *_git_names(root, "diff", "--no-renames", "--name-only", "-z", comparison_ref, "--"),
        *_git_names(root, "ls-files", "--others", "--exclude-standard", "-z"),
    ]


def _matches_folder(name: str, folder: str) -> bool:
    return name == folder or name.startswith(folder.rstrip("/") + "/")


def _matches_shared(name: str, identifier: str, folder: str, shared: Sequence[str]) -> bool:
    if "docs_site" in shared:
        input_ownership = importlib.import_module("kamerton_smoke.input_ownership")
        docs_owners = input_ownership.docs_site_consumers(name)
        if docs_owners is not None:
            return identifier in docs_owners
    shared_code_map = importlib.import_module("kamerton_smoke.shared_code_map")
    rule = shared_code_map.shared_code_rule(name)
    if rule is not None:
        return identifier in rule.consumers
    if name.startswith("src/") and identifier in shared_code_map.SHARED_SOURCE_CONSUMERS:
        return True
    if identifier in shared_code_map.cross_family_source_consumers(name):
        return True
    if _matches_folder(folder, "src/python") and _matches_folder(name, "src/python/shared"):
        return True
    return _matches_folder(name, folder)


def changed_shared(
    root: Path,
    components: Sequence[Mapping[str, Any]],
    shared: Sequence[str],
    comparison_ref: str,
) -> set[str]:
    """The shared components touched by changed paths or engine source changes.

    Any `src/` change selects `canonical_reference`, `quality_tools`, and `smoke_harness`
    fail-closed because those shared suites read live family source and manifests across
    languages. Scoped family checks select only components in `shared`; cross-family
    engine-to-engine consumers (such as shared fixtures or C++ lint configs) are resolved
    by full change selection via `kamerton_smoke.input_ownership.input_consumers`.
    """
    paths = changed_paths(root, comparison_ref)
    changed = set()
    for component in components:
        identifier = component["component_id"]
        if identifier not in shared:
            continue
        folder = component.get("path")
        if not isinstance(folder, str) or not folder:
            raise BuildError(
                f"Shared component {identifier} has no registered path; "
                "its changes cannot be traced, so it cannot be skipped.",
                2,
            )
        if any(_matches_shared(name, identifier, folder, shared) for name in paths):
            changed.add(identifier)
    return changed


def changed_file_checks(root: Path, comparison_ref: str | None) -> bool:
    """The source audits and test-contract checks of every language, on the changed files."""
    if comparison_ref is None:
        return True
    integrity = importlib.import_module("kamerton_quality.checker_controls.integrity_findings")
    # A deleted file holds no finding; only the files that are still there are read.
    changed = [name for name in changed_paths(root, comparison_ref) if (root / name).is_file()]
    findings = integrity.findings_on_changed_files(root, changed)
    for notice in integrity.unaudited_kind_notices(changed):
        print(notice, file=sys.stderr)
    for notice in integrity.tolerance_annotation_notices(root, changed):
        print(notice, file=sys.stderr)
    for notice in integrity.admitted_suppression_notices(root, changed):
        print(notice, file=sys.stderr)
    for finding in findings:
        print(finding, file=sys.stderr)
    return not findings


_ENGINE_RUNTIME_PREFIX = "build/quality/"
_ENGINE_RUNTIME_SUFFIX = "/runtime/bin/python"


def _runtime_engine_id(token: str) -> str | None:
    if not (token.startswith(_ENGINE_RUNTIME_PREFIX) and token.endswith(_ENGINE_RUNTIME_SUFFIX)):
        return None
    engine = token.removeprefix(_ENGINE_RUNTIME_PREFIX).removesuffix(_ENGINE_RUNTIME_SUFFIX)
    return engine if engine and "/" not in engine else None


def referenced_engine_runtimes(
    gates: Mapping[str, Sequence[tuple[str, ...]]],
) -> tuple[str, ...]:
    """Engine runtimes named inside selected gate commands."""
    tokens = (token for commands in gates.values() for command in commands for token in command)
    return tuple(dict.fromkeys(engine for token in tokens if (engine := _runtime_engine_id(token))))


def require_engine_runtime(root: Path, engine_id: str, verified: set[str]) -> None:
    """Authenticate an engine's locked runtime once per check invocation."""
    if engine_id in verified:
        return
    bootstrap = importlib.import_module("kamerton_quality.bootstrap")
    try:
        bootstrap.require_engine_runtime(root, engine_id)
    except (RuntimeError, OSError) as error:
        raise BuildError(str(error) + f"; run setup --engine {engine_id}.") from error
    verified.add(engine_id)

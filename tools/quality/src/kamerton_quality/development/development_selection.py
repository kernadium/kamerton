"""Development selection from genuine earlier PASS commits; never whole-run coverage evidence."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from kamerton_build import shared_tools
from kamerton_smoke.input_ownership import GENERATED_OUTPUT_PATTERNS, input_consumers

from ..coverage_core import coverage_gate
from ..coverage_evidence import coverage_raw_reuse
from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..gate_registry import QualityComponent, RegistryError
from .development_runtime import RuntimeIdentity, changed_version_consumers, runtime_projection
from .selection_explanation import (
    FALLBACK_ALL_FAMILIES,
    classify_path,
    format_selection_reason,
)

__all__ = ["RuntimeIdentity", "input_consumers"]

_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
# Ignore only known generated outputs, not gitignore rules: an ignored new fixture/vendor
# input must still be seen. No source/data suffix exclusions are permitted here.
_OUTPUTS = GENERATED_OUTPUT_PATTERNS


@dataclass(frozen=True, slots=True)
class Selection:
    run: frozenset[str]
    kept: Mapping[str, str]
    requires_full: bool = False
    triggers: tuple[str, ...] = ()
    component_triggers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def landing_note(self) -> str:
        earlier = ", ".join(
            f"{component}@{commit}" for component, commit in sorted(self.kept.items())
        )
        return (
            f"run components: {', '.join(sorted(self.run))}; "
            f"kept EARLIER PASS evidence: {earlier or 'none'}"
        )

    def selection_reason(self) -> str:
        return format_selection_reason(self.run, self.kept.keys(), self.triggers)


def _git(root: Path, *arguments: str) -> tuple[str, ...]:
    result = subprocess.run(
        (selected_test_executable(root, "git"), *arguments),
        cwd=root,
        check=False,
        shell=False,
        capture_output=True,
        timeout=30,
    )
    if result.returncode:
        raise RegistryError("development selection Git input is unavailable")
    return tuple(value for value in result.stdout.decode("utf-8").split("\0") if value)


def _untracked(root: Path) -> tuple[str, ...]:
    paths = _git(
        root, "ls-files", "--others", "-z", *(f"--exclude={pattern}" for pattern in _OUTPUTS)
    )
    return tuple(
        path
        for path in paths
        if not coverage_raw_reuse._generated_julia_coverage(root, "?? " + path)
    )


def _consumers(
    path: str, components: Sequence[QualityComponent], *, instrumented: bool = False
) -> frozenset[str]:
    return (
        input_consumers(path, components, instrumented=True)
        if instrumented
        else input_consumers(path, components)
    )


def component_input_digests(
    root: Path,
    components: Sequence[QualityComponent],
    owners: frozenset[str],
    identity: RuntimeIdentity,
    *,
    instrumented: bool = False,
) -> Mapping[str, str]:
    return _input_digests(
        root, components, owners, identity, "retained" if instrumented else "ordinary"
    )


def current_component_inputs(
    root: Path,
    components: Sequence[QualityComponent],
    owners: frozenset[str],
    identity: RuntimeIdentity,
) -> Mapping[str, str]:
    """Capture current instrumented inputs truthfully, including unknown metadata."""
    return _input_digests(root, components, owners, identity, "fresh")


def _input_digests(
    root: Path,
    components: Sequence[QualityComponent],
    owners: frozenset[str],
    identity: RuntimeIdentity,
    context: Literal["ordinary", "retained", "fresh"],
) -> Mapping[str, str]:
    """Hash the declared consumers' complete read set, without an unrelated Git HEAD."""
    if not identity.observed() or not owners or owners - {row.component_id for row in components}:
        raise RegistryError("component input closure is unavailable")
    paths = sorted(set(_git(root, "ls-files", "-z")) | set(_untracked(root)))
    result: dict[str, str] = {}
    for relative in paths:
        if not owners & _consumers(relative, components, instrumented=context != "ordinary"):
            continue
        path = root / relative
        if path.is_symlink():
            # A shared-tools locator is bound by the immutable install it names; any other
            # link stays refused, so no link can carry unbound bytes into the census.
            install = shared_tools.install_digest(path)
            if install is None:
                raise RegistryError(f"component input is not a regular file: {relative}")
            result[relative] = hashlib.sha256(b"shared-tool\0" + install.encode()).hexdigest()
            continue
        if not path.is_file():
            raise RegistryError(f"component input is not a regular file: {relative}")
        content = path.read_bytes()
        result[relative] = hashlib.sha256(
            str(path.stat().st_mode & 0o777).encode() + b"\0" + content
        ).hexdigest()
    if not result:
        raise RegistryError("component input closure is empty")
    runtime = runtime_projection(
        identity, owners, instrumented=context != "ordinary", for_reuse=context != "fresh"
    )
    result["runtime"] = hashlib.sha256(coverage_gate.canonical_json_bytes(runtime)).hexdigest()
    return result


def select_components(
    root: Path,
    components: Sequence[QualityComponent],
    baselines: Mapping[str, str],
    identities: tuple[RuntimeIdentity | None, RuntimeIdentity | None],
    *,
    instrumented: bool = False,
) -> Selection:
    """Compare EACH genuine PASS baseline with actual tracked worktree plus new inputs.

    The existing landing context supplies only genuinely passed commits, never failed runs.
    Missing/invalid/unbound state runs; this function cannot bless arbitrary old logs.
    """
    all_components = frozenset(component.component_id for component in components)
    runtime_changes, requires_full = changed_version_consumers(
        *identities, all_components, instrumented=instrumented
    )
    if requires_full:
        return Selection(
            all_components,
            {},
            requires_full=True,
            triggers=(FALLBACK_ALL_FAMILIES, "runtime:shared"),
        )
    run = set(runtime_changes)
    triggers = {f"runtime:{identifier}" for identifier in runtime_changes}
    per_component: dict[str, set[str]] = {
        identifier: {f"runtime:{identifier}"} for identifier in runtime_changes
    }
    try:
        new_inputs = _untracked(root)
        diffs: dict[str, tuple[str, ...]] = {}
        for component in components:
            identifier = component.component_id
            baseline = baselines.get(identifier, "")
            if not isinstance(baseline, str) or _COMMIT.fullmatch(baseline) is None:
                run.add(identifier)
                triggers.add("baseline:missing")
                per_component.setdefault(identifier, set()).add("baseline:missing")
                continue
            if baseline not in diffs:
                _git(root, "cat-file", "-e", baseline + "^{commit}")
                # No rename pairing can hide the old owner: renames appear as deletion+addition.
                diffs[baseline] = (
                    _git(
                        root,
                        "diff",
                        "--no-ext-diff",
                        "--no-renames",
                        "--name-only",
                        "-z",
                        baseline,
                        "--",
                    )
                    + new_inputs
                )
            for path in diffs[baseline]:
                affected = _consumers(path, components, instrumented=instrumented)
                if affected == all_components:
                    return Selection(all_components, {}, triggers=(FALLBACK_ALL_FAMILIES,))
                if identifier in affected:
                    run.add(identifier)
                    category = classify_path(path, components, instrumented=instrumented)
                    triggers.add(category)
                    per_component.setdefault(identifier, set()).add(category)
    except RegistryError, OSError, UnicodeError, ValueError, subprocess.TimeoutExpired:
        return Selection(
            all_components,
            {},
            triggers=(FALLBACK_ALL_FAMILIES, "git:unavailable"),
        )
    return Selection(
        frozenset(run),
        {
            identifier: commit
            for identifier, commit in baselines.items()
            if identifier in all_components - run
        },
        triggers=tuple(sorted(triggers)) if run else ("unchanged",),
        component_triggers={
            identifier: tuple(sorted(values)) for identifier, values in per_component.items()
        },
    )

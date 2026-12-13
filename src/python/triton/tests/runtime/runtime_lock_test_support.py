"""The ROCm runtime lock the bootstrap installs, parsed and checked against what Triton declares.

``requirements/Triton-rocm-runtime.lock.txt`` pins every distribution of the runtime venv with one
sha256 each. It must agree with four other declarations: the build backend in ``pyproject.toml``,
the ten distributions the producer identity records, the test-support lock Triton binds into
its producer, and the toolchain each hardware-debt entry was measured with (a pin change makes
those measured words stale). ``parse_runtime_lock`` rejects a malformed lock by rule id;
``lock_alignment_findings`` names every disagreement.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[5]
RUNTIME_LOCK_PATH: Final = REPOSITORY_ROOT / "requirements/python_triton-rocm-runtime.lock.txt"
TEST_SUPPORT_LOCK_PATH: Final = REPOSITORY_ROOT / "requirements/python_triton-test-support.lock.txt"
_REQUIREMENT: Final = re.compile(r"([a-z0-9][a-z0-9-]*)==(\S+) \\\Z")
_HASH: Final = re.compile(r"    --hash=sha256:([0-9a-f]{64})\Z")


class RuntimeLockError(ValueError):
    """A lock that breaks one named rule."""

    def __init__(self, rule_id: str, detail: str) -> None:
        super().__init__(f"{rule_id}: {detail}")
        self.rule_id = rule_id


@dataclass(frozen=True, slots=True)
class Pin:
    """One locked distribution: its exact version and archive sha256."""

    version: str
    sha256: str


def parse_runtime_lock(text: str) -> dict[str, Pin]:
    """Parse ``name==version \\`` / ``--hash=sha256:`` pairs, sorted, unique, one hash each."""

    lines = [line for line in text.splitlines() if not line.startswith("#")]
    if not lines or len(lines) % 2:
        raise RuntimeLockError("LOCK_SHAPE", f"{len(lines)} requirement lines")
    pins: dict[str, Pin] = {}
    for requirement, digest in zip(lines[::2], lines[1::2], strict=True):
        named, hashed = _REQUIREMENT.fullmatch(requirement), _HASH.fullmatch(digest)
        if named is None or hashed is None:
            raise RuntimeLockError("LOCK_ROW", f"{requirement!r} / {digest!r}")
        if named.group(1) in pins:
            raise RuntimeLockError("LOCK_DUPLICATE", named.group(1))
        pins[named.group(1)] = Pin(named.group(2), hashed.group(1))
    if list(pins) != sorted(pins):
        raise RuntimeLockError("LOCK_ORDER", "distributions are not sorted by name")
    return pins


def lock_alignment_findings(
    pins: Mapping[str, Pin],
    *,
    build_requirement: str,
    producer_packages: tuple[str, ...],
    test_support: Mapping[str, Pin],
    measured_toolchains: Mapping[str, Mapping[str, str]],
) -> list[str]:
    """Name every disagreement between the runtime lock and python_triton's other declarations."""

    findings: list[str] = []
    backend_name, _, backend_version = build_requirement.partition("==")
    pinned_backend = pins.get(backend_name)
    if pinned_backend is None or pinned_backend.version != backend_version:
        findings.append(f"LOCK_BUILD_BACKEND: {build_requirement} is not the locked {backend_name}")
    findings.extend(
        f"LOCK_PRODUCER_PACKAGE: {name} is recorded by the producer but not locked"
        for name in producer_packages
        if name not in pins
    )
    findings.extend(
        f"LOCK_TEST_SUPPORT: {name} {pin.version} differs from the runtime lock"
        for name, pin in sorted(test_support.items())
        if pins.get(name) != pin
    )
    for entry_id, toolchain in sorted(measured_toolchains.items()):
        findings.extend(
            f"LOCK_MEASURED_TOOLCHAIN: {entry_id} measured {name} {version}, the lock pins "
            f"{pins[name].version if name in pins else 'nothing'}"
            for name, version in sorted(toolchain.items())
            if name not in pins or pins[name].version != version
        )
    return findings


__all__ = [
    "REPOSITORY_ROOT",
    "RUNTIME_LOCK_PATH",
    "TEST_SUPPORT_LOCK_PATH",
    "Pin",
    "RuntimeLockError",
    "lock_alignment_findings",
    "parse_runtime_lock",
]

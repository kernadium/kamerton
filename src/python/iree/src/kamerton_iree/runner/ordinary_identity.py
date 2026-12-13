"""Committed source/runtime facts for the python_iree protocol runner."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.consumed_versions import ConsumedVersions
from kamerton_canonical.runner.protocol.report_records import freeze_protocol_json_object
from kamerton_python_shared.runner.record_projection import ProducerFactsFields
from kamerton_python_shared.source_identity import (
    bound_namespace,
    committed_sources,
    git_output,
    producer_source_metadata,
)

_ROOTS = ("canonical-reference/src", "src/python/iree/src", "src/python/shared/src")
_LOCK_PATHS = ("requirements/python_iree-runtime.lock.txt", "requirements/quality.lock.txt")
_PACKAGES = ("iree-base-compiler", "iree-base-runtime", "ml-dtypes", "numpy", "rfc8785")


@dataclass(frozen=True, slots=True)
class ProducerExpectations:
    """Frozen source/runtime identity checked before protocol report publication."""

    consumed_versions: ConsumedVersions
    producer_identity: object


def _git(root: Path, *arguments: str) -> bytes:
    return git_output(root, list(arguments)).encode("ascii")


def _source_payloads(root: Path, revision: str) -> dict[str, bytes]:
    paths = set(git_output(root, ["ls-files", "--", *_ROOTS]).splitlines())
    for source in _ROOTS:
        for path in (root / source).rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.relative_to(root).as_posix() not in paths
            ):
                raise RuntimeError("python_iree execution source contains an uncommitted file")
    paths.update(_LOCK_PATHS)
    actual_revision, payloads = committed_sources(root, tuple(sorted(paths)))
    if actual_revision != revision:
        raise RuntimeError("python_iree producer source revision changed during authentication")
    return payloads


def _import_closure(root: Path) -> None:
    owners = (
        ("kamerton_canonical", _ROOTS[0]),
        ("kamerton_iree", _ROOTS[1]),
        ("kamerton_python_shared", _ROOTS[2]),
    )
    for name, module in tuple(sys.modules.items()):
        for package, source in owners:
            if name != package and not name.startswith(package + "."):
                continue
            expected = root / source / package
            origin = getattr(module, "__file__", None)
            if isinstance(origin, str):
                if not Path(origin).resolve().is_relative_to(expected):
                    raise RuntimeError(
                        f"python_iree project import is outside its committed owner: {name}"
                    )
            elif bound_namespace(root, expected, name, module):
                continue
            else:
                raise RuntimeError(
                    f"python_iree executable project import lacks a source identity: {name}"
                )


def _current_producer_facts() -> tuple[ConsumedVersions, dict[str, object]]:
    """Sample authenticated source/runtime facts once before any wire projection."""
    root = Path(__file__).resolve().parents[6]
    _import_closure(root)
    revision = _git(root, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    source, meanings = producer_source_metadata(root, "python_iree", _ROOTS)
    payloads = _source_payloads(root, revision)
    versions = {name: importlib.metadata.version(name) for name in _PACKAGES}
    if platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 14):
        raise RuntimeError("python_iree ordinary source requires CPython 3.14")
    versions["CPython"] = platform.python_version()
    producer: dict[str, object] = {
        "implementation": {
            "projection_id": "stablehlo_iree",
            "family_id": "python_iree",
            "engine_id": "python_iree",
            "registered": True,
        },
        "source": source,
        "toolchain": [
            {"name": name, "version": version} for name, version in sorted(versions.items())
        ],
        "dependency_locks": {
            "files": [
                {"path": path, "sha256": hashlib.sha256(payloads[path]).hexdigest()}
                for path in _LOCK_PATHS
            ],
            "absence_reason": None,
        },
        "build_artifacts": {
            "files": [],
            "absence_reason": (
                "Interpreted private python_iree application; per-invocation StableHLO/VMFB "
                "and actual HAL identities remain in the owned route records."
            ),
        },
    }
    return meanings, producer


def current_producer_document() -> dict[str, object]:
    """Expose the authenticated producer document to capabilities and session queries."""
    return _current_producer_facts()[1]


def current_producer_facts() -> ProducerFactsFields:
    """Expose authenticated producer and consumed-version facts for phase snapshots."""
    meanings, producer = _current_producer_facts()
    return ProducerFactsFields(producer=producer, consumed_versions=meanings)


def current_producer_expectations() -> ProducerExpectations:
    """Freeze actual source/runtime facts; never trust caller-supplied producer strings."""
    meanings, producer = _current_producer_facts()
    return ProducerExpectations(
        consumed_versions=meanings,
        producer_identity=freeze_protocol_json_object(producer),
    )

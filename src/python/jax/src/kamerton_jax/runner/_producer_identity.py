"""Measured committed-source and runtime facts for the preview python_jax JIT producer."""

import hashlib
import platform
from dataclasses import dataclass
from pathlib import Path

import jax
from kamerton_python_shared.runner.record_projection import ProducerFactsFields
from kamerton_python_shared.source_identity import (
    ProducerFactsCollector,
    ProducerSourceBindings,
    python_runtime_package_versions,
)
from kamerton_python_shared.source_identity import (
    committed_sources as _committed_sources,
)
from kamerton_python_shared.source_identity import (
    git_output as _git,
)
from kamerton_python_shared.source_identity import (
    operative_decision_payload as _family_operative_decision_payload,
)

_SOURCE_ROOTS = ("canonical-reference/src", "src/python/jax/src", "src/python/shared/src")
_LOCK_PATHS = ("requirements/python_jax-rocm-runtime.lock.txt", "requirements/quality.lock.txt")
_RUNTIME_PACKAGES = (
    "jax",
    "jaxlib",
    "jax-rocm10-plugin",
    "jax-rocm10-pjrt",
    "ml-dtypes",
    "numpy",
    "opt-einsum",
    "rfc8785",
    "scipy",
)


@dataclass(frozen=True, slots=True)
class ProducerFacts(ProducerFactsFields):
    """Exact facts sampled before execution, then reauthenticated before publication."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _toolchain() -> list[dict[str, str]]:
    versions = python_runtime_package_versions(_RUNTIME_PACKAGES)
    if jax.__version__ != versions["jax"]:
        raise RuntimeError("executed JAX must match its provider metadata")
    versions.update(CPython=platform.python_version())
    return [{"name": name, "version": version} for name, version in sorted(versions.items())]


def _native_producer_parts(payloads: dict[str, bytes]) -> dict[str, object]:
    return {
        "implementation": {
            "projection_id": "python",
            "family_id": "python_jax",
            "engine_id": "python_jax",
            "registered": True,
        },
        "toolchain": _toolchain(),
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
                "Interpreted Python application with runtime JAX JIT; "
                "no persisted application build artifact."
            ),
        },
    }


_source_bindings = ProducerSourceBindings("kamerton_jax", _SOURCE_ROOTS, _LOCK_PATHS, "python_jax")
_producer_collector = ProducerFactsCollector(
    _source_bindings.require_import_roots,
    _source_bindings.paths,
    _committed_sources,
    _git,
    _native_producer_parts,
    ProducerFacts,
    _LOCK_PATHS,
)


def producer_facts() -> ProducerFacts:
    """Refuse missing facts; never accept caller-supplied source or provenance digests."""

    return _producer_collector.collect(_repository_root(), _SOURCE_ROOTS)


def operative_decision_payload(decision_id: str) -> bytes:
    """Keep the engine root decision while sharing the exact committed-byte mechanism."""
    return _family_operative_decision_payload(_repository_root(), decision_id)

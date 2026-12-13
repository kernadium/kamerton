"""Measured committed-source and runtime facts for the registered python_triton JIT producer."""

from dataclasses import dataclass
from pathlib import Path

from kamerton_python_shared.producer_records.torch_runtime import (
    interpreted_torch_parts,
    observed_torch_toolchain,
)
from kamerton_python_shared.runner.record_projection import ProducerFactsFields
from kamerton_python_shared.source_identity import (
    ProducerFactsCollector,
    ProducerSourceBindings,
)
from kamerton_python_shared.source_identity import (
    committed_sources as _committed_sources,
)
from kamerton_python_shared.source_identity import (
    git_output as _git,
)
from kamerton_python_shared.source_identity import (
    operative_decision_payload as _operative_decision_payload,
)

from kamerton_triton._internal import capability_runtime

_SOURCE_ROOTS = ("canonical-reference/src", "src/python/triton/src", "src/python/shared/src")
_LOCK_PATH = "requirements/python_triton-test-support.lock.txt"


@dataclass(frozen=True, slots=True)
class ProducerFacts(ProducerFactsFields):
    """Exact facts sampled before execution, then reauthenticated before publication."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _toolchain() -> list[dict[str, str]]:
    return observed_torch_toolchain(*capability_runtime.runtime_versions())


def operative_decision_payload(decision_id: str) -> bytes:
    """Return one protected decision file only when it equals its committed HEAD blob."""

    return _operative_decision_payload(_repository_root(), decision_id)


def _native_producer_parts(payloads: dict[str, bytes]) -> dict[str, object]:
    return interpreted_torch_parts(
        "python_triton",
        registered=True,
        toolchain=_toolchain(),
        committed_locks=payloads,
        build_absence_reason=(
            "Interpreted Python application with runtime Triton JIT; "
            "no persisted application build artifact."
        ),
    )


_source_bindings = ProducerSourceBindings(
    "kamerton_triton", _SOURCE_ROOTS, (_LOCK_PATH,), "python_triton"
)
_producer_collector = ProducerFactsCollector(
    _source_bindings.require_import_roots,
    _source_bindings.paths,
    _committed_sources,
    _git,
    _native_producer_parts,
    ProducerFacts,
    (_LOCK_PATH,),
)


def producer_facts() -> ProducerFacts:
    """Refuse missing facts; never accept caller-supplied source or provenance digests."""

    return _producer_collector.collect(_repository_root(), _SOURCE_ROOTS)

"""Retained-cache host orchestration with native validation and backward bindings."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.producer_records.reader import CacheProducerReader
from kamerton_python_shared.runner.record_projection import content_identity
from kamerton_python_shared.runner.report_projection import (
    OrdinaryOperationCapture,
    ordinary_capture_provenance,
)


class _CacheParameterArtifact(Protocol):
    @property
    def parameter_fingerprint(self) -> str: ...


@dataclass(frozen=True, slots=True)
class CacheParameterAdmission[Artifact: _CacheParameterArtifact]:
    """Join retained cache identities before native state upload or backward execution."""

    read: Callable[[RequestArtifactReference, Path], bytes]
    authenticate: Callable[[bytes, str], Artifact]
    rebind_generation: Callable[[Artifact, str], Artifact]
    refusal: Callable[[str], Exception]
    configuration_sha256: str
    inventory_sha256: Callable[[], str]

    def capture(
        self,
        request: ParsedRequest,
        directory: Path,
        original: dict[str, RequestArtifactReference],
        snapshot: dict[str, Any],
    ) -> tuple[dict[str, RequestArtifactReference], bytes, Artifact]:
        if (
            snapshot["configuration_sha256"] != self.configuration_sha256
            or snapshot["parameter_inventory_sha256"] != self.inventory_sha256()
        ):
            raise self.refusal("cache complete configuration or parameter inventory differs")
        references = {item.name: item for item in request.inputs}
        if content_identity(references["parameters"]) != content_identity(original["parameters"]):
            raise self.refusal("cache producer parameters differ from supplied parameters")
        payload = self.read(references["parameters"], directory)
        artifact = self.authenticate(payload, references["parameters"].sha256)
        if artifact.parameter_fingerprint != snapshot["parameter_fingerprint_sha256"]:
            raise self.refusal("cache parameter fingerprint differs")
        rebound = self.rebind_generation(artifact, snapshot["parameter_generation_id"])
        return references, payload, rebound


@dataclass(frozen=True, slots=True)
class RetainedBackwardPublication:
    """Project actual native publication references, never regenerate cache or graph bytes."""

    declared_artifacts: Callable[
        [dict[str, bytes]],
        tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]],
    ]
    phase_identity: Callable[
        [
            tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
            tuple[RequestArtifactReference, bytes],
        ],
        dict[str, object],
    ]

    def project(
        self,
        request: ParsedRequest,
        original_input: RequestArtifactReference,
        payloads: dict[str, bytes],
    ) -> dict[str, object]:
        _artifacts, outputs = self.declared_artifacts(payloads)
        gradient = next(item for item in outputs if item.name == "gradient_snapshot")
        return self.phase_identity(
            (request, request.verb, (*request.inputs, original_input)),
            (gradient, payloads["gradient_snapshot"]),
        )


@dataclass(frozen=True, slots=True)
class CacheExecutionBindings[Admission, Configuration, Records, Facts, Publication]:
    admit: Callable[[ParsedRequest, Path, Publication], Admission]
    read: Callable[[RequestArtifactReference, Path], bytes]
    producer: CacheProducerReader
    facts: Callable[[], Facts]
    require_producer: Callable[
        [
            ParsedRequest,
            dict[str, Any],
            dict[str, RequestArtifactReference],
            dict[str, Any],
            tuple[Facts, bytes],
        ],
        None,
    ]
    authenticate: Callable[
        [bytes, RequestArtifactReference, dict[str, Any]], tuple[Configuration, Records]
    ]
    require_execution: Callable[[ParsedRequest, Admission, Configuration], None]
    backward: Callable[
        [
            ParsedRequest,
            Admission,
            Path,
            dict[str, RequestArtifactReference],
            dict[str, Any],
            Records,
            Facts,
        ],
        tuple[dict[str, bytes], dict[str, object]],
    ]
    artifacts: Callable[
        [ParsedRequest, Admission, dict[str, bytes]],
        tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]],
    ]

    def capture(
        self,
        request: ParsedRequest,
        directory: Path,
        publication: Publication,
    ) -> OrdinaryOperationCapture:
        """Read/authenticate retained bytes before native work, then recheck the actual producer."""

        admission = self.admit(request, directory, publication)
        references = {item.name: item for item in request.inputs}
        cache = self.read(references["activation_cache"], directory)
        report, original, snapshot = self.producer.read(request, directory)
        facts = self.facts()
        self.require_producer(request, report, original, snapshot, (facts, cache))
        configuration, records = self.authenticate(cache, references["activation_cache"], snapshot)
        self.require_execution(request, admission, configuration)
        if request.verb == "dump-activations":
            payloads, published = {"activation_cache": cache}, snapshot
        else:
            payloads, published = self.backward(
                request,
                admission,
                directory,
                original,
                snapshot,
                records,
                facts,
            )
        artifacts, outputs = self.artifacts(request, admission, payloads)
        if self.facts() != facts:
            raise RuntimeError("producer source/runtime changed during cache consumption")
        return OrdinaryOperationCapture(
            artifacts,
            outputs,
            ordinary_capture_provenance(None, [published]),
        )

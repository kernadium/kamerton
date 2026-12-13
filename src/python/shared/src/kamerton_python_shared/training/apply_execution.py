"""Ordinary optimizer-apply orchestration with native admission and execution bindings."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_canonical.runner.protocol.update_records import state_identity
from kamerton_python_shared.runner.record_projection import optimizer_apply_provenance
from kamerton_python_shared.runner.report_projection import OrdinaryOperationCapture


class _Generation(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TrainingComposition[Request, Forward, Backward, Parameters: _Generation, State, Result]:
    """Sequence native graph/apply operations and publish only their complete returned pair."""

    forward: Callable[[Request], Forward]
    backward: Callable[[Request, Forward], Backward]
    apply: Callable[[Request, Backward], tuple[Parameters, State]]
    publish: Callable[[Forward, Backward, str, Parameters, State], Result]

    def execute(self, request: Request, parameters: Parameters) -> Result:
        forward = self.forward(request)
        source_generation = parameters.parameter_generation_id
        backward = self.backward(request, forward)
        next_parameters, next_state = self.apply(request, backward)
        return self.publish(forward, backward, source_generation, next_parameters, next_state)


class _Descriptor(Protocol):
    @property
    def configuration_sha256(self) -> str: ...


class _StateInputs(Protocol):
    @property
    def descriptor(self) -> _Descriptor: ...

    @property
    def parameters(self) -> _Generation: ...


class _ApplyInputs(Protocol):
    @property
    def state(self) -> _StateInputs: ...

    @property
    def update_count(self) -> int: ...


@dataclass(frozen=True, slots=True)
class AppliedPayloads:
    payloads: dict[str, bytes]
    generation: str
    update_count: int


@dataclass(frozen=True, slots=True)
class ApplyExecutionBindings[Admission, Inputs: _ApplyInputs, Facts, Publication]:
    admit: Callable[[ParsedRequest, Path, Publication], Admission]
    facts: Callable[[], Facts]
    inputs: Callable[[ParsedRequest, Admission, Path, Facts], Inputs]
    execute: Callable[[Admission, Inputs], AppliedPayloads]
    artifacts: Callable[
        [ParsedRequest, Admission, dict[str, bytes]],
        tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]],
    ]
    producer_changed: str

    def capture(
        self,
        request: ParsedRequest,
        directory: Path,
        publication: Publication,
    ) -> OrdinaryOperationCapture:
        """Preflight inputs/producer before execution, then recheck the actual source."""

        admission = self.admit(request, directory, publication)
        facts = self.facts()
        inputs = self.inputs(request, admission, directory, facts)
        applied = self.execute(admission, inputs)
        artifacts, outputs = self.artifacts(request, admission, applied.payloads)
        freeze = next(item for item in request.inputs if item.name == "freeze_selection")
        provenance = optimizer_apply_provenance(
            inputs.state.descriptor.configuration_sha256,
            lambda: state_identity(
                request.inputs,
                inputs.state.parameters.parameter_generation_id,
                after=False,
                update_count=inputs.update_count,
            ),
            lambda: state_identity(
                outputs,
                applied.generation,
                after=True,
                update_count=applied.update_count,
            ),
            freeze,
        )
        if self.facts() != facts:
            raise RuntimeError(self.producer_changed)
        return OrdinaryOperationCapture(artifacts, outputs, provenance)

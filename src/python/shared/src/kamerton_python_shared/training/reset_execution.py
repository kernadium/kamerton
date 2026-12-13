"""Ordinary reset capture joins with native admission, execution and output custody."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.configuration import plan_parameter_shapes as canonical_plan
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.initialization.values import materialize_host_reset_parameters
from kamerton_python_shared.neuron_reset.material import require_retained_reset_materials
from kamerton_python_shared.producer_records.reader import ProducerRecordReader
from kamerton_python_shared.runner.report_projection import (
    OrdinaryOperationCapture,
    ordinary_capture_provenance,
)


@dataclass(frozen=True, slots=True)
class ResetExecutionBindings[Admission, Inputs, Facts, Publication]:
    admit: Callable[[ParsedRequest, Path, Publication], Admission]
    inputs: Callable[[ParsedRequest, Admission, Path], Inputs]
    capture_native: Callable[
        [ParsedRequest, Admission, Inputs],
        tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]],
    ]
    source_configuration: Callable[[Inputs], str]
    # JAX sampled producer facts around ordinary reset; Triton relied on native reset admission.
    # Preserve that existing policy, rather than silently adding or removing an authority check.
    recheck_producer: Callable[[], Facts] | None

    def capture(
        self,
        request: ParsedRequest,
        directory: Path,
        publication: Publication,
    ) -> OrdinaryOperationCapture:
        """Admit/capture one native reset and retain its original producer-recheck policy."""

        admission = self.admit(request, directory, publication)
        facts = self.recheck_producer() if self.recheck_producer is not None else None
        inputs = self.inputs(request, admission, directory)
        artifacts, outputs = self.capture_native(request, admission, inputs)
        if self.recheck_producer is not None and self.recheck_producer() != facts:
            raise RuntimeError("producer source/runtime changed during reset")
        return OrdinaryOperationCapture(
            artifacts,
            outputs,
            ordinary_capture_provenance(self.source_configuration(inputs), []),
        )


@dataclass(frozen=True, slots=True)
class ResetHistoryAuthenticator[Configuration]:
    """Authenticate retained reset event and ledger evidence without mutating live state."""

    reader: ProducerRecordReader
    canonical_model: Callable[[Configuration], ModelConfiguration]
    optimizer_variant: Callable[[Configuration], str]
    derive_post_generation: Callable[[NeuronResetEvent], str]
    refusal: Callable[[str], Exception]
    messages: tuple[str, str]

    def authenticate_reset_event(
        self,
        configuration: Configuration,
        reference: RequestArtifactReference,
        payload: bytes,
        *,
        expected_seed: str | None,
    ) -> NeuronResetEvent:
        """Decode the existing exact event and verify generation and material evidence."""

        model = self.canonical_model(configuration)
        event = self.reader.decode_reset_event(model, reference, payload, expected_seed)
        self.reader.require_reset_event_generation(
            event, self.derive_post_generation, self.messages[0]
        )
        require_retained_reset_materials(
            event,
            lambda coordinates: materialize_host_reset_parameters(
                model, canonical_plan(model), int(event.parameter_seed[2:], 16), coordinates
            ),
            lambda: self.refusal(self.messages[1]),
        )
        return event

    def require_reset_ledger(
        self,
        configuration: Configuration,
        event: NeuronResetEvent,
        ledger: NeuronResetGenerationLedger,
        initialization: InitializationRecord,
        references: dict[str, RequestArtifactReference],
    ) -> None:
        """Join the last event to the current ledger, preserving its historical parameter ID."""

        model = self.canonical_model(configuration)
        self.reader.require_reset_ledger(
            event,
            (initialization, self.optimizer_variant(configuration), references),
            (
                ledger,
                lambda prior: encode_neuron_reset_generation_ledger(canonical_plan(model), prior),
            ),
        )

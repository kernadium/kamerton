"""PROTOCOL-001 parameter-fingerprint, state-lineage, cache-report, and gradient-report joins."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Protocol

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import NeuronResetEvent
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.optimizer.state_persistence.state_artifact import OptimizerStateArtifact
from kamerton_canonical.runner.protocol.initialization_record import decode_initialization_record
from kamerton_canonical.runner.protocol.record_formats import (
    TRAIN_INPUT_FORMATS,
    TRAIN_OUTPUT_FORMATS,
)
from kamerton_canonical.runner.protocol.record_identity import same_initial_payload
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorRecord,
    tensorpack_inventory,
)
from kamerton_python_shared.initialization.values import materialize_host_reset_parameters
from kamerton_python_shared.neuron_reset.material import require_retained_reset_materials
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.optimizer.reset.values import post_generation_projection
from kamerton_python_shared.optimizer.state.values import optimizer_reset_generation
from kamerton_python_shared.parameters.captured_bytes import captured_parameter_fingerprint
from kamerton_python_shared.producer_records.gradient_joins import (
    GradientAuthorityFields,
    GradientCaptureReaders,
    GradientReportReader,
    require_gradient_record_inventory,
)
from kamerton_python_shared.producer_records.reader import (
    CacheSnapshotContext,
    ProducerRecordReader,
)
from kamerton_python_shared.producer_records.state_joins import (
    ResetProducerFormats,
    StateLineage,
    StateProducerReader,
)
from kamerton_python_shared.runner.artifact_formats import (
    PROTOCOL_CONTRACT,
    PROTOCOL_FORMAT,
    TENSORPACK_FORMAT,
)
from kamerton_python_shared.runner.record_projection import (
    PayloadInventoryReader,
    PhaseSnapshotReaders,
    ProducerFactsFields,
    content_identity,
    parameter_inventory_sha256,
    project_phase_snapshot,
    source_transaction_identity,
)
from kamerton_python_shared.training.apply_records import (
    ApplyStateReaders,
    authenticated_apply_state,
    require_apply_parameter_lineage,
)
from kamerton_python_shared.training.state_records import (
    InitialStateFields,
    TrainingStateReaders,
    require_initialization_lineage,
)
from numpy.typing import NDArray

from .ordinary_admission import (
    AdmittedRequest,
    AuthenticatedSource,
    artifact_budget,
    decode_tensorpack_records,
    parameter_budget,
    record_to_array,
)
from .ordinary_report import (
    GraphSourceFormatError,
    GraphSourceNonFiniteError,
    ProtocolRecordError,
)
from .ordinary_route import (
    GraphAdmissionError,
    private_execution_expectation,
    resolved_private_execution,
)

_POST_RESET_GENERATION_DOMAIN = b"kamerton:python_iree:optimizer-reset-parameter:v1\0"
_SOURCE_TX_DOMAIN = b"kamerton:python_iree:source-transaction:v1\0"
_LINEAGE_ROLES = frozenset({"parameter_state_report", "last_reset_event"})
_RESET_INPUT_FORMATS = {
    role: TRAIN_INPUT_FORMATS[role]
    for role in (
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
        "initialization_record",
    )
} | {"reset_selection": PROTOCOL_FORMAT}
_RESET_OUTPUT_FORMATS = {
    role: TRAIN_OUTPUT_FORMATS[role]
    for role in (
        "next_parameters",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_neuron_reset_ledger",
    )
} | {"neuron_reset_event": PROTOCOL_FORMAT}
_RESET_FORMATS = ResetProducerFormats(
    _RESET_INPUT_FORMATS, _RESET_OUTPUT_FORMATS, PROTOCOL_CONTRACT
)

_reader = ProducerRecordReader(ProtocolRecordError)
_state_reader = StateProducerReader(_reader)
_gradient_reader = GradientReportReader(_reader, TENSORPACK_FORMAT)


@dataclass(frozen=True, slots=True)
class ParameterIdentity:
    """Verified parameter generation id and content fingerprint for one protocol operation."""

    parameter_generation_id: str
    parameter_fingerprint: str


@dataclass(frozen=True, slots=True)
class JoinedCacheAuthority:
    """Verified forward-cache producer parameter authority and original input identity."""

    parameters: ParameterIdentity
    original_input: RequestArtifactReference


class FreshStateCheck(Protocol):
    """Verify update-zero initial optimizer state records match canonical initial storage."""

    def __call__(
        self,
        configuration: ConfigurationRecord,
        records: tuple[TensorRecord, ...],
        *,
        verb: str,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class DecodedStateInputs:
    """Decoded optimizer descriptor, state records, base parameter identity, and fresh check."""

    descriptor: OptimizerStateArtifact
    state_records: tuple[TensorRecord, ...]
    parameters: ParameterIdentity
    require_fresh: FreshStateCheck


def parameter_fingerprint_of(
    configuration: ConfigurationRecord,
    parameters_by_name: Mapping[str, NDArray[Any]],
) -> str:
    """Compute canonical GRAPH-001 host parameter fingerprint, refusing shape/dtype mismatch."""
    plan = plan_parameter_shapes(configuration.model_configuration)
    try:
        return captured_parameter_fingerprint(plan, parameters_by_name)
    except ValueError as error:
        raise GraphSourceFormatError(f"parameter fingerprint failed: {error}") from error


def phase_snapshot(
    phase: tuple[ParsedRequest, str, tuple[RequestArtifactReference, ...]],
    configuration: ConfigurationRecord,
    facts: ProducerFactsFields,
    parameters: ParameterIdentity,
    payload: tuple[RequestArtifactReference, bytes],
) -> dict[str, object]:
    """Project one closed PROTOCOL-001 phase snapshot for activation_cache or gradient_snapshot."""
    plan = plan_parameter_shapes(configuration.model_configuration)
    return project_phase_snapshot(
        phase,
        facts,
        parameters,
        payload,
        PhaseSnapshotReaders(
            lambda: hashlib.sha256(serialize_configuration(configuration)).hexdigest(),
            lambda: parameter_inventory_sha256(plan),
            resolved_private_execution,
            PayloadInventoryReader(
                tensorpack_inventory, artifact_budget(configuration, payload[0].name)
            ).read,
        ),
    )


def _authenticate_reset_event(
    configuration: ConfigurationRecord,
    reference: RequestArtifactReference,
    payload: bytes,
    *,
    expected_seed: str | None,
) -> NeuronResetEvent:
    event = _reader.decode_reset_event(
        configuration.model_configuration, reference, payload, expected_seed
    )
    _reader.require_reset_event_generation(
        event,
        lambda item: optimizer_reset_generation(
            _POST_RESET_GENERATION_DOMAIN, post_generation_projection(item)
        ),
        "reset event generation differs from python_iree projection",
    )
    require_retained_reset_materials(
        event,
        lambda coordinates: materialize_host_reset_parameters(
            configuration.model_configuration,
            plan_parameter_shapes(configuration.model_configuration),
            int(event.parameter_seed[2:], 16),
            coordinates,
        ),
        lambda: GraphAdmissionError("reset event material digest differs from rematerialization"),
    )
    return event


def _require_private_producer_route(payload: bytes) -> None:
    document = _reader.producer_document(payload)
    requested = RequestedExecution(**document["requested_execution"])
    resolved = RequestedExecution(**document["resolved_execution"])
    if resolved != requested:
        raise GraphAdmissionError("parameter_state_report resolved a different private route")
    private_execution_expectation(requested)


def adopt_parameter_authority(
    request: ParsedRequest,
    configuration: ConfigurationRecord,
    sources: Mapping[str, AuthenticatedSource],
    parameters: ParameterIdentity,
    *,
    state_lineage: StateLineage | None = None,
) -> ParameterIdentity:
    """Join optional parameter_state_report/last_reset_event without trusting bare claims."""
    if "parameter_state_report" not in sources:
        if "last_reset_event" in sources:
            raise GraphAdmissionError("last_reset_event requires parameter_state_report")
        return parameters
    _require_private_producer_route(sources["parameter_state_report"].payload)
    return _state_reader.parameters_from_artifacts(
        request,
        state_lineage,
        parameters,
        _RESET_FORMATS,
        (
            lambda reference: sources[reference.name].payload,
            lambda reference, payload: _authenticate_reset_event(
                configuration, reference, payload, expected_seed=None
            ),
            lambda generation: replace(parameters, parameter_generation_id=generation),
        ),
    )


def authenticate_cache_producer(
    admitted: AdmittedRequest,
    sources: Mapping[str, AuthenticatedSource],
    parameters: ParameterIdentity,
    facts: ProducerFactsFields,
) -> JoinedCacheAuthority:
    """Authenticate activation_cache_report, payload inventory, parameters, and lineage."""
    request = admitted.request
    configuration = admitted.configuration
    document = _reader.cache_producer_document(sources["activation_cache_report"].payload)
    report, original_inputs, snapshot = _reader.cache_producer_records(request, document)
    inventory_reader = PayloadInventoryReader(
        tensorpack_inventory, artifact_budget(configuration, "activation_cache")
    ).read
    _reader.require_cache_snapshot_projection(
        request,
        report,
        original_inputs,
        snapshot,
        CacheSnapshotContext.from_material(
            (facts, sources["activation_cache"].payload),
            (resolved_private_execution, inventory_reader),
        ),
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    if snapshot["configuration_sha256"] != admitted.configuration_sha256 or snapshot[
        "parameter_inventory_sha256"
    ] != parameter_inventory_sha256(plan):
        raise GraphAdmissionError("cache complete configuration or parameter inventory differs")
    if content_identity(sources["parameters"].reference) != content_identity(
        original_inputs["parameters"]
    ):
        raise GraphAdmissionError("cache producer parameters differ from supplied parameters")
    if parameters.parameter_fingerprint != snapshot["parameter_fingerprint_sha256"]:
        raise GraphAdmissionError("cache parameter fingerprint differs from supplied parameters")
    supplied_lineage = set(sources) & _LINEAGE_ROLES
    if supplied_lineage != (set(original_inputs) & _LINEAGE_ROLES) or any(
        content_identity(sources[role].reference) != content_identity(original_inputs[role])
        for role in supplied_lineage
    ):
        raise GraphAdmissionError("cache lineage differs from its forward producer")
    adopted = adopt_parameter_authority(request, configuration, sources, parameters)
    if adopted.parameter_generation_id != snapshot["parameter_generation_id"]:
        raise GraphAdmissionError("cache parameter generation differs from parameter authority")
    return JoinedCacheAuthority(parameters=adopted, original_input=original_inputs["input"])


def _build_initial_state_fields(
    configuration: ConfigurationRecord,
    sources: Mapping[str, AuthenticatedSource],
    decoded: DecodedStateInputs,
) -> InitialStateFields[ParameterIdentity, OptimizerStateArtifactPayloads, TensorRecord]:
    plan = plan_parameter_shapes(configuration.model_configuration)
    try:
        ledger = decode_neuron_reset_generation_ledger(plan, sources["neuron_reset_ledger"].payload)
        init_src = sources["initialization_record"]
        initialization = decode_initialization_record(
            init_src.payload,
            expected_byte_count=len(init_src.payload),
            expected_sha256=init_src.reference.sha256,
        )
    except (CanonicalReferenceError, OptimizerError) as error:
        raise ProtocolRecordError("io_or_format_error", 4, str(error)) from error
    payloads = OptimizerStateArtifactPayloads(
        descriptor_bytes=sources["optimizer_state"].payload,
        state_tensorpack_bytes=sources["optimizer_state_tensorpack"].payload,
        neuron_reset_generation_ledger_bytes=sources["neuron_reset_ledger"].payload,
        state_resource_budget=artifact_budget(configuration, "optimizer_state_tensorpack"),
    )
    return InitialStateFields(
        canonical=configuration,
        parameters=decoded.parameters,
        descriptor=decoded.descriptor,
        optimizer_payloads=payloads,
        records=decoded.state_records,
        initialization=initialization,
        ledger=ledger,
    )


def _historical_reset_event(
    configuration: ConfigurationRecord,
    state: InitialStateFields[ParameterIdentity, OptimizerStateArtifactPayloads, TensorRecord],
    sources: Mapping[str, AuthenticatedSource],
) -> NeuronResetEvent | None:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    plan = plan_parameter_shapes(configuration.model_configuration)
    references = {name: item.reference for name, item in sources.items()}
    if not require_initialization_lineage(
        configuration, state.ledger, state.initialization, references, GraphAdmissionError
    ):
        return None
    event = _authenticate_reset_event(
        configuration,
        references["last_reset_event"],
        sources["last_reset_event"].payload,
        expected_seed=state.initialization.parameter_seed,
    )
    _reader.require_reset_ledger(
        event,
        (state.initialization, optimizer.optimizer_variant, references),
        (state.ledger, lambda prior: encode_neuron_reset_generation_ledger(plan, prior)),
    )
    return event


def _require_initial_join(
    request: ParsedRequest,
    state: InitialStateFields[ParameterIdentity, OptimizerStateArtifactPayloads, TensorRecord],
    *,
    verb: str,
) -> None:
    del verb
    references = {item.name: item for item in request.inputs}
    descriptor = state.descriptor
    initialization = state.initialization
    if descriptor.parameter_generation_id != initialization.parameter_generation_id:
        raise GraphAdmissionError(
            "optimizer_state parameter_generation_id differs from initialization_record"
        )
    if descriptor.parameter_generation_id != state.parameters.parameter_fingerprint:
        raise GraphAdmissionError(
            "optimizer_state parameter_generation_id differs from parameter bytes fingerprint"
        )
    if not same_initial_payload(references["parameters"], initialization.parameter_tensorpack):
        raise GraphAdmissionError("parameters artifact differs from initialization_record")
    if not same_initial_payload(
        references["optimizer_state_tensorpack"],
        initialization.initial_state_tensorpack_or_null,
    ):
        raise GraphAdmissionError("optimizer_state_tensorpack differs from initialization_record")


def authenticate_training_lineage(
    admitted: AdmittedRequest,
    sources: Mapping[str, AuthenticatedSource],
    decoded: DecodedStateInputs,
) -> ParameterIdentity:
    """Bind train/train-step descriptor, fingerprint, lineage, and producer via shared readers."""
    request = admitted.request
    configuration = admitted.configuration
    state = _build_initial_state_fields(configuration, sources, decoded)
    adopted_state, _count = TrainingStateReaders(
        historical_event=lambda: _historical_reset_event(configuration, state, sources),
        require_fresh=lambda: decoded.require_fresh(
            configuration, state.records, verb=request.verb
        ),
        require_initial_join=lambda: _require_initial_join(request, state, verb=request.verb),
        producer_parameters=lambda count, event: adopt_parameter_authority(
            request,
            configuration,
            sources,
            state.parameters,
            state_lineage=StateLineage(count, event),
        ),
    ).authenticate(request, state, GraphAdmissionError)
    return adopted_state.parameters


def _decode_gradient_records(
    configuration: ConfigurationRecord,
    reference: RequestArtifactReference,
    payload: bytes,
) -> tuple[TensorRecord, ...]:
    records = decode_tensorpack_records(
        payload,
        parameter_budget(configuration),
        expected_file_byte_count=int(reference.byte_count),
        expected_sha256=reference.sha256,
    )
    require_gradient_record_inventory(
        records,
        plan_parameter_shapes(configuration.model_configuration),
        (lambda item: item.dtype, TensorDType.FP32),
        (GraphAdmissionError, GraphSourceNonFiniteError),
    )
    return records


def _authenticate_gradient_authority(
    admitted: AdmittedRequest,
    sources: Mapping[str, AuthenticatedSource],
    parameters: ParameterIdentity,
    facts: ProducerFactsFields,
) -> GradientAuthorityFields[ParameterIdentity, TensorRecord]:
    payloads = {name: item.payload for name, item in sources.items()}
    return _gradient_reader.authenticated_authority(
        admitted.request,
        parameters,
        payloads,
        GradientCaptureReaders.for_configuration(
            admitted.configuration,
            facts,
            (phase_snapshot, _decode_gradient_records),
            (
                lambda source, target: source_transaction_identity(
                    source, target, _SOURCE_TX_DOMAIN
                ),
                resolved_private_execution,
                lambda current, generation: replace(current, parameter_generation_id=generation),
            ),
        ),
    )


def authenticate_apply_state_and_gradients(
    admitted: AdmittedRequest,
    sources: Mapping[str, AuthenticatedSource],
    decoded: DecodedStateInputs,
    facts: ProducerFactsFields,
) -> tuple[ParameterIdentity, dict[str, NDArray[Any]]]:
    """Join apply-optimizer state, reset history, and gradient snapshot via apply_records."""
    request = admitted.request
    configuration = admitted.configuration
    readers = ApplyStateReaders[
        ParameterIdentity,
        OptimizerStateArtifactPayloads,
        TensorRecord,
        GradientAuthorityFields[ParameterIdentity, TensorRecord],
    ](
        decode=lambda: _build_initial_state_fields(configuration, sources, decoded),
        reset_event=lambda state: _historical_reset_event(configuration, state, sources),
        gradients=lambda state: _authenticate_gradient_authority(
            admitted, sources, state.parameters, facts
        ),
    )
    adopted_state, gradients, event = authenticated_apply_state(readers, GraphAdmissionError)
    require_apply_parameter_lineage(
        (request, configuration),
        adopted_state,
        event,
        (decoded.require_fresh, _require_initial_join),
        GraphAdmissionError,
    )
    return adopted_state.parameters, {
        record.name: record_to_array(record) for record in gradients.records
    }

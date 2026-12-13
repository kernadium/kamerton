"""Ordinary native-cache consumption and byte-identical republication; no forward replay."""

import hashlib
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.cache_execution import (
    CacheExecutionBindings,
    CacheParameterAdmission,
    RetainedBackwardPublication,
)

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime, torch_backend
from kamerton_triton.configuration import AdmittedConfiguration, parse_configuration
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import backward
from kamerton_triton.engine.cache.cache_persistence import (
    restore_cache_records,
)
from kamerton_triton.tensorpack import TensorRecord

from .._ordinary_admission import (
    ForwardAdmission,
    _destinations,
    _require_execution_match,
    admit_graph_route,
    resolved_execution,
    unique_roles,
)
from .._ordinary_artifacts import read_artifact, source_record
from .._ordinary_errors import invalid, unsupported
from .._ordinary_execution import (
    _bind_record,
    _classify,
    _declared_artifacts,
    _report,
    backward_payloads,
)
from .._ordinary_publication import ForwardPublication
from .._producer_identity import ProducerFacts, producer_facts
from .._transaction_identity import (
    _inventory_sha256,
    phase_snapshot_identity,
    source_transaction_identity,
)
from ._cache_producer import (
    authenticated_cache_records,
    cache_producer,
)


class _CacheStorage:
    """Bind exact FP32/BF16 storage through the existing adapter, never convert retained values."""

    def bind_cache_record(self, anchor: TensorView, record: TensorRecord) -> TensorView:
        return torch_backend.admit_contiguous_tensor(
            torch_backend.bind_payload_bytes(
                anchor,
                record.shape,
                record.element_data_type,
                record.payload,
            )
        )


@dataclass(frozen=True, slots=True)
class _CacheSource:
    original: dict[str, RequestArtifactReference]
    snapshot: dict[str, Any]
    records: tuple[TensorRecord, ...]
    facts: ProducerFacts


def _backward_snapshot(
    request: ParsedRequest, admission: ForwardAdmission, directory: Path, source: _CacheSource
) -> tuple[dict[str, bytes], dict[str, object]]:
    configuration = admission.configuration
    snapshot, original = source.snapshot, source.original
    references, parameter_bytes, parameters = CacheParameterAdmission(
        read=read_artifact,
        authenticate=lambda payload, sha256: engine.authenticate_graph_parameters(
            configuration, payload, sha256
        ),
        rebind_generation=lambda captured, generation: replace(
            captured, parameter_generation_id=generation
        ),
        refusal=invalid,
        configuration_sha256=configuration.configuration_sha256,
        inventory_sha256=lambda: _inventory_sha256(configuration),
    ).capture(request, directory, original, snapshot)
    target = source_record(
        configuration, references["target"], read_artifact(references["target"], directory)
    )
    batch_identity = source_transaction_identity(original["input"], references["target"])
    result = _backward(
        admission, parameter_bytes, parameters, source.records, (target, batch_identity)
    )
    payloads = backward_payloads(
        configuration, result, parameters.parameter_generation_id, batch_identity
    )
    snapshot = RetainedBackwardPublication(
        partial(_declared_artifacts, request, admission),
        lambda phase, payload: phase_snapshot_identity(
            phase, configuration, source.facts, parameters, payload
        ),
    ).project(request, original["input"], payloads)
    return payloads, snapshot


def _admit(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> ForwardAdmission:
    inputs, outputs = unique_roles(request)
    if request.verb == "backward-from-cache":
        configuration = admit_graph_route(request, request.verb, loss_required=True)
        if "diagnostic_capture_selection" in inputs or "diagnostic_capture" in outputs:
            raise unsupported("backward-from-cache.diagnostic_capture")
        expected_inputs = {"parameters", "target", "activation_cache", "activation_cache_report"}
        expected_outputs = {"backward_output", "gradient_snapshot"}
    else:
        if (
            request.verb != "dump-activations"
            or request.contract_id != PROTOCOL_CONTRACT
            or not request.request_id
            or not request.configuration_is_object
        ):
            raise invalid("only native-cache consumer requests are accepted")
        configuration = parse_configuration(
            request.configuration_json,
            expected_byte_count=len(request.configuration_json),
            expected_sha256=hashlib.sha256(request.configuration_json).hexdigest(),
        )
        if configuration.workload_configuration is not None:
            raise invalid("dump-activations requires a null request workload")
        _require_execution_match(request, configuration)
        if request.requested_execution != resolved_execution(request):
            raise unsupported("dump-activations.execution_identity")
        expected_inputs, expected_outputs = (
            {"activation_cache", "activation_cache_report"},
            {"activation_cache"},
        )
    if set(inputs) != expected_inputs or set(outputs) != expected_outputs:
        raise invalid("native-cache consumer requires its exact artifact roles")
    return ForwardAdmission(configuration, _destinations(request, directory, publication))


def execute_cache_consumer(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Authenticate complete producer authority before native upload; commit report last."""

    bindings = CacheExecutionBindings[
        ForwardAdmission,
        AdmittedConfiguration,
        tuple[TensorRecord, ...],
        ProducerFacts,
        ForwardPublication,
    ](
        admit=_admit,
        read=read_artifact,
        producer=cache_producer,
        facts=producer_facts,
        require_producer=cache_producer.require,
        authenticate=authenticated_cache_records,
        require_execution=lambda request, _admission, configuration: _require_execution_match(
            request, configuration
        ),
        backward=lambda request, admission, root, original, snapshot, records, facts: (
            _backward_snapshot(
                request, admission, root, _CacheSource(original, snapshot, records, facts)
            )
        ),
        artifacts=_declared_artifacts,
    )
    return execute_captured_request(
        payload,
        request_directory,
        report_path,
        bindings.capture,
        NativeReportBindings(ForwardPublication, _report, _classify),
    )


def _backward(
    admission: ForwardAdmission,
    parameter_bytes: bytes,
    parameters: engine.EngineStateArtifact,
    records: tuple[TensorRecord, ...],
    source: tuple[TensorRecord, str],
) -> engine.BackwardResult:
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    registry = engine.load_state(
        admission.configuration, parameter_bytes, parameters, device
    ).parameters
    target, batch_identity = source
    restored = restore_cache_records(
        admission.configuration,
        registry,
        records,
        batch_identity=batch_identity,
        storage=_CacheStorage(),
    )
    return backward(admission.configuration, registry, restored, _bind_record(anchor, target))

"""Ordinary retained-cache backward and exact dump; no graph/statistic recomputation."""

import hashlib
from dataclasses import replace
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.cache_execution import (
    CacheExecutionBindings,
    CacheParameterAdmission,
    RetainedBackwardPublication,
)

from kamerton_jax import engine
from kamerton_jax._internal import jax_backend, ordinary_runtime
from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.engine.cache.cache_persistence import (
    restore_cache_records,
    validate_cache_records,
)
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    backward_with_jax_grad,
    require_jax_grad_configuration,
)
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from .._artifact_budgets import parameter_budget
from .._ordinary_admission import (
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from .._ordinary_artifacts import declared_artifacts, read_artifact
from .._ordinary_errors import invalid, unsupported
from .._ordinary_graph import backward_payloads, bind_record, source_record, tensor_records
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .._producer_identity import ProducerFacts, producer_facts
from .._transaction_identity import (
    _inventory_sha256,
    phase_snapshot_identity,
    source_transaction_identity,
)
from ._cache_producer import cache_producer


class _CacheStorage:
    def bind_cache_record(self, anchor: TensorView, record: TensorRecord) -> TensorView:
        if record.dtype is TensorDType.FP32:
            values = np.frombuffer(record.payload, dtype="<f4")
        elif record.dtype is TensorDType.BF16:
            values = (
                np.frombuffer(record.payload, dtype="<u2")
                .astype(np.uint16, copy=False)
                .view(jnp.bfloat16)
            )
        else:
            raise invalid("native cache contains a noncompute record")
        return jax_backend.admit_host_array_on_device(values.reshape(record.shape), anchor)


def _admit(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication
) -> OrdinaryAdmission:
    if request.verb not in ("backward-from-cache", "dump-activations"):
        raise invalid("only current native-cache consumer verbs are accepted")
    configuration = admit_configuration(request, request.verb)
    inputs = tuple(item.name for item in request.inputs)
    outputs = {item.name for item in request.expected_outputs}
    if len(set(inputs)) != len(inputs):
        raise invalid("native-cache input roles must be unique")
    if request.verb == "backward-from-cache":
        require_graph_workload(configuration, loss_required=True)
        require_jax_grad_configuration(configuration)
        if "diagnostic_capture_selection" in inputs or "diagnostic_capture" in outputs:
            raise unsupported("backward-from-cache.diagnostic_capture")
        mandatory = {"parameters", "target", "activation_cache", "activation_cache_report"}
        formats = {"backward_output": TENSORPACK_FORMAT, "gradient_snapshot": TENSORPACK_FORMAT}
    else:
        if configuration.workload_configuration is not None:
            raise invalid("dump-activations requires a null request workload")
        mandatory = {"activation_cache", "activation_cache_report"}
        formats = {"activation_cache": TENSORPACK_FORMAT}
    if set(inputs) != mandatory:
        raise invalid("native-cache consumer requires its exact artifact roles")
    return OrdinaryAdmission(configuration, admit_outputs(request, directory, publication, formats))


def _authenticate_cache(
    payload: bytes, reference: RequestArtifactReference, snapshot: dict[str, Any]
) -> tuple[ConfigurationRecord, tuple[TensorRecord, ...]]:
    records = tensor_records(payload, reference.sha256)
    metadata = tuple(item for item in records if item.name == "activation_cache.configuration")
    if (
        len(metadata) != 1
        or metadata[0].dtype is not TensorDType.UINT8
        or metadata[0].shape != (len(metadata[0].payload),)
    ):
        raise invalid("native cache configuration metadata differs")
    content = metadata[0].payload
    digest = hashlib.sha256(content).hexdigest()
    configuration = validate_configuration(
        parse_configuration(content, expected_byte_count=len(content), expected_sha256=digest)
    )
    tensors = tuple(item for item in records if item.name != "activation_cache.configuration")
    validate_cache_records(configuration, tensors)
    if snapshot["configuration_sha256"] != digest or snapshot[
        "parameter_inventory_sha256"
    ] != _inventory_sha256(configuration):
        raise invalid("native cache metadata differs from its producer configuration")
    return configuration, tensors


def _backward_payloads(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    directory: Path,
    source: tuple[
        dict[str, RequestArtifactReference], dict[str, Any], tuple[TensorRecord, ...], ProducerFacts
    ],
) -> tuple[dict[str, bytes], dict[str, object]]:
    original, snapshot, records, facts = source
    configuration = admission.configuration
    digest = hashlib.sha256(serialize_configuration(configuration)).hexdigest()
    references, parameter_payload, artifact = CacheParameterAdmission(
        read=lambda reference, root: read_artifact(
            reference, root, TENSORPACK_FORMAT, configuration=configuration
        ),
        authenticate=lambda payload, sha256: authenticate_graph_parameters(
            configuration, payload, sha256, parameter_budget(configuration)
        ),
        rebind_generation=lambda captured, generation: replace(
            captured, parameter_generation_id=generation
        ),
        refusal=invalid,
        configuration_sha256=digest,
        inventory_sha256=lambda: _inventory_sha256(configuration),
    ).capture(request, directory, original, snapshot)
    target = source_record(
        configuration,
        references["target"],
        read_artifact(
            references["target"], directory, TENSORPACK_FORMAT, configuration=configuration
        ),
    )
    batch_identity = source_transaction_identity(original["input"], references["target"])
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        BytesIO(parameter_payload),
        artifact,
        anchor,
        resource_budget=parameter_budget(configuration),
    ).parameters
    restored = restore_cache_records(
        configuration, parameters, records, batch_identity=batch_identity, storage=_CacheStorage()
    )
    require_jax_grad_configuration(configuration)
    result = backward_with_jax_grad(
        configuration, parameters, restored, bind_record(anchor, target)
    )
    payloads = backward_payloads(
        configuration, result, artifact.parameter_generation_id, batch_identity
    )
    evidence = RetainedBackwardPublication(
        partial(declared_artifacts, request, admission),
        lambda phase, payload: phase_snapshot_identity(
            phase, configuration, facts, artifact, payload
        ),
    ).project(request, original["input"], payloads)
    return payloads, evidence


def execute_cache_consumer(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Authenticate producer/native inventory before upload and publish the report last."""
    bindings = CacheExecutionBindings[
        OrdinaryAdmission,
        ConfigurationRecord,
        tuple[TensorRecord, ...],
        ProducerFacts,
        OrdinaryPublication,
    ](
        admit=_admit,
        read=lambda reference, root: read_artifact(reference, root, TENSORPACK_FORMAT),
        producer=cache_producer,
        facts=producer_facts,
        require_producer=cache_producer.require,
        authenticate=_authenticate_cache,
        require_execution=_require_cache_execution,
        backward=lambda request, admission, root, original, snapshot, records, facts: (
            _backward_payloads(request, admission, root, (original, snapshot, records, facts))
        ),
        artifacts=declared_artifacts,
    )
    return execute_captured_request(
        payload,
        directory,
        report_path,
        bindings.capture,
        NativeReportBindings(OrdinaryPublication, ordinary_report, classify_failure),
    )


def _require_cache_execution(
    _request: ParsedRequest,
    admission: OrdinaryAdmission,
    producer: ConfigurationRecord,
) -> None:
    if producer.execution_configuration != admission.configuration.execution_configuration:
        raise invalid("native cache producer execution differs from its consumer")

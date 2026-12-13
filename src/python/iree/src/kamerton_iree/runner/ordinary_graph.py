"""Exported-StableHLO graph execution (forward, forward-sequence, backward, backward-from-cache)."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)
from kamerton_canonical.tensorpack import TensorDType
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    ForwardExecutionCallbacks,
    PreparedForwardRanges,
    forward_sequence_sources,
    parse_forward_count,
)
from kamerton_python_shared.runner.record_projection import ProducerFactsFields
from numpy.typing import NDArray

from ..configuration import ConfigurationRecord, plan_parameter_shapes
from ..engine.jax_exported import (
    ExportedResidentSession,
    ExportedScenarioManifest,
    ExportedSessionInputs,
    export_configuration_stablehlo_bundle,
)
from ..kernels.execution_owner import KernelExecutionOwner
from ..kernels.native_ports import NativeDeviceArray
from ..kernels.route_evidence import IreeRouteEvidence
from ..kernels.storage_port import read_device_array_to_host
from .ordinary_admission import (
    AdmittedRequest,
    AuthenticatedSource,
    admit_configuration,
    admit_forward_sequence_request,
    array_to_record,
    artifact_budget,
    decode_tensorpack_map,
    encode_records,
    parameter_budget,
    read_authenticated_artifacts,
    record_to_array,
    require_admitted_host_capacity,
    validate_artifact_declarations,
)
from .ordinary_identity import current_producer_expectations, current_producer_facts
from .ordinary_provenance import (
    ParameterIdentity,
    adopt_parameter_authority,
    authenticate_cache_producer,
    parameter_fingerprint_of,
    phase_snapshot,
)
from .ordinary_report import (
    GraphSourceFormatError,
    captured_output_references,
    graph_report,
    output_destinations,
)
from .ordinary_route import (
    GraphAdmissionError,
    _authenticate_executed_routes,
    private_route_expectation,
)

_SOURCE_ROOT = Path(__file__).resolve().parents[6]


@dataclass(frozen=True, slots=True)
class PreparedForwardInputs:
    """Validated host arrays for one forward_sequence_control run or session."""

    admitted: AdmittedRequest
    parameters_by_name: dict[str, NDArray[Any]]
    batches: tuple[NDArray[Any], ...]
    forward_count: int


def _extract_parameters(
    configuration: ConfigurationRecord, payload: bytes
) -> dict[str, NDArray[Any]]:
    plan = plan_parameter_shapes(configuration.model_configuration)
    records = decode_tensorpack_map(payload, parameter_budget(configuration))
    expected_names = tuple(item.name.canonical_name for item in plan)
    if set(records) != set(expected_names):
        raise GraphSourceFormatError("parameter tensorpack names differ from GRAPH-001 plan")
    return {name: record_to_array(records[name]) for name in expected_names}


def _single_record_array(
    configuration: ConfigurationRecord, role: str, payload: bytes
) -> NDArray[Any]:
    records = decode_tensorpack_map(payload, artifact_budget(configuration, role))
    if len(records) != 1:
        raise GraphSourceFormatError(f"{role} tensorpack must contain exactly one tensor record")
    return record_to_array(next(iter(records.values())))


def prepare_forward_sequence(
    admitted: AdmittedRequest, directory: Path, *, session: bool = False
) -> PreparedForwardInputs:
    """Admit and authenticate parameters, forward_sequence_control, and all input batches."""
    request = admitted.request
    configuration = admitted.configuration
    admit_forward_sequence_request(request, configuration)
    validate_artifact_declarations(request)
    require_admitted_host_capacity(configuration)
    sources = read_authenticated_artifacts(request, directory)
    control_source = sources[FORWARD_CONTROL_ROLE]
    step_refs = forward_sequence_sources(request)
    try:
        forward_count = parse_forward_count(control_source.payload, len(step_refs), session=session)
    except ValueError as error:
        raise GraphSourceFormatError(f"invalid forward_sequence_control: {error}") from error
    parameters_by_name = _extract_parameters(configuration, sources["parameters"].payload)
    fingerprint = parameter_fingerprint_of(configuration, parameters_by_name)
    adopt_parameter_authority(
        request, configuration, sources, ParameterIdentity(fingerprint, fingerprint)
    )
    batches = tuple(
        _single_record_array(configuration, "input", sources[ref.name].payload) for ref in step_refs
    )
    return PreparedForwardInputs(
        admitted=admitted,
        parameters_by_name=parameters_by_name,
        batches=batches,
        forward_count=forward_count,
    )


class PreparedExportedForwardSequence(
    PreparedForwardRanges[NativeDeviceArray, tuple[NativeDeviceArray, IreeRouteEvidence]]
):
    """Compile once and execute prefix ranges over one resident ExportedResidentSession."""

    def __init__(self, inputs: PreparedForwardInputs, *, session: bool = False) -> None:
        self._prepared = inputs
        self._executed_steps = 0
        self._temp_dir = tempfile.TemporaryDirectory(prefix="kamerton-iree-fwd-seq-")
        self._owner = KernelExecutionOwner()
        self._resident: ExportedResidentSession | None = None
        device_batches: tuple[NativeDeviceArray, ...] = ()
        try:
            manifest = export_configuration_stablehlo_bundle(
                _SOURCE_ROOT,
                inputs.admitted.request.configuration_json,
                Path(self._temp_dir.name),
                include_optimizer=False,
                prediction_only=True,
            )
            with self._owner.activate():
                self._resident = ExportedResidentSession(
                    manifest,
                    ExportedSessionInputs(inputs.parameters_by_name, inputs.batches[0]),
                )
                _authenticate_executed_routes(self._resident.graph_routes())
                device_batches = (
                    self._resident.default_input_device(),
                    *(self._resident.upload_input(batch) for batch in inputs.batches[1:]),
                )
        except BaseException:
            device_batches = ()
            self._close_resources()
            raise

        def predict(
            batch: NativeDeviceArray, _ordinal: int
        ) -> tuple[NativeDeviceArray, IreeRouteEvidence]:
            assert self._resident is not None
            output_dev, route = self._resident.step_forward_device(batch)
            self._executed_steps += 1
            return output_dev, route

        super().__init__(
            device_batches,
            inputs.forward_count,
            ForwardExecutionCallbacks(predict, lambda: self._executed_steps, self._close_resources),
            session=session,
        )

    def run(self, count: int) -> None:
        with self._owner.activate():
            super().run(count)

    def _close_resources(self) -> None:
        if self._resident is not None:
            self._resident.close()
            self._resident = None
        self._owner.close()
        self._temp_dir.cleanup()


def capture_forward_sequence_payloads(
    inputs: PreparedForwardInputs,
    result: tuple[NativeDeviceArray, IreeRouteEvidence],
) -> dict[str, bytes]:
    """Read the final device output once and encode it as a canonical TensorPack."""
    output_dev, _route = result
    configuration = inputs.admitted.configuration
    dtype = (
        TensorDType.BF16
        if configuration.execution_configuration.storage_dtype == "bf16"
        else TensorDType.FP32
    )
    host_output = read_device_array_to_host(output_dev)
    record = array_to_record("output", host_output, dtype)
    return {"output": encode_records((record,), artifact_budget(configuration, "output"))}


def _execute_single_forward(
    admitted: AdmittedRequest,
    sources: dict[str, AuthenticatedSource],
    manifest: ExportedScenarioManifest,
    parameters_by_name: dict[str, NDArray[Any]],
    storage_dtype: TensorDType,
) -> dict[str, bytes]:
    request = admitted.request
    configuration = admitted.configuration
    input_array = _single_record_array(configuration, "input", sources["input"].payload)
    target_array = (
        _single_record_array(configuration, "target", sources["target"].payload)
        if "target" in sources
        else None
    )
    with ExportedResidentSession(
        manifest, ExportedSessionInputs(parameters_by_name, input_array, target_array)
    ) as session:
        fwd = session.capture_forward(input_array, target_array)
    _authenticate_executed_routes(fwd.routes)
    output_rec = array_to_record(
        "output", fwd.forward_arrays["activation_cache.output_projection"], storage_dtype
    )
    payloads = {"output": encode_records((output_rec,), artifact_budget(configuration, "output"))}
    if fwd.loss is not None:
        payloads["loss"] = encode_records(
            (array_to_record("loss", fwd.loss, TensorDType.FP32),),
            artifact_budget(configuration, "loss"),
        )
    if any(item.name == "activation_cache" for item in request.expected_outputs):
        leaf_dtypes = dict(
            zip(manifest.forward_leaf_names, manifest.forward_leaf_dtypes, strict=True)
        )
        cache_records = tuple(
            array_to_record(
                name,
                fwd.forward_arrays[name],
                TensorDType.BF16 if leaf_dtypes[name] == "bf16" else TensorDType.FP32,
            )
            for name in manifest.forward_leaf_names
        )
        payloads["activation_cache"] = encode_records(
            cache_records, artifact_budget(configuration, "activation_cache")
        )
    return payloads


def _execute_single_backward(
    admitted: AdmittedRequest,
    sources: dict[str, AuthenticatedSource],
    manifest: ExportedScenarioManifest,
    parameters_by_name: dict[str, NDArray[Any]],
    storage_dtype: TensorDType,
) -> dict[str, bytes]:
    request = admitted.request
    configuration = admitted.configuration
    target_array = _single_record_array(configuration, "target", sources["target"].payload)
    if request.verb == "backward-from-cache":
        cache_map = decode_tensorpack_map(
            sources["activation_cache"].payload,
            artifact_budget(configuration, "activation_cache"),
        )
        if set(cache_map) != set(manifest.forward_leaf_names):
            raise GraphSourceFormatError(
                "activation_cache tensorpack names differ from exported manifest"
            )
        leaf_arrays = {
            name: record_to_array(cache_map[name]) for name in manifest.forward_leaf_names
        }
        input_dummy = leaf_arrays["activation_cache.input"].astype(np.float32)
        with ExportedResidentSession(
            manifest, ExportedSessionInputs(parameters_by_name, input_dummy, target_array)
        ) as session:
            bwd = session.capture_backward_from_cache(leaf_arrays, target_array)
        _authenticate_executed_routes(bwd.routes)
        loss_arr, input_grad, param_grads = bwd.loss, bwd.input_gradient, bwd.parameter_gradients
    else:
        input_array = _single_record_array(configuration, "input", sources["input"].payload)
        with ExportedResidentSession(
            manifest, ExportedSessionInputs(parameters_by_name, input_array, target_array)
        ) as session:
            graph = session.capture_graph_step(input_array, target_array)
        _authenticate_executed_routes(graph.routes)
        loss_arr, input_grad, param_grads = (
            graph.loss,
            graph.input_gradient,
            graph.parameter_gradients,
        )
    return {
        "backward_output": encode_records(
            (
                array_to_record("loss", loss_arr, TensorDType.FP32),
                array_to_record("input_gradient", input_grad, storage_dtype),
            ),
            artifact_budget(configuration, "backward_output"),
        ),
        "gradient_snapshot": encode_records(
            (
                array_to_record(name, param_grads[name], TensorDType.FP32)
                for name in manifest.parameter_names
            ),
            parameter_budget(configuration),
        ),
    }


def _execute_single_graph(
    admitted: AdmittedRequest,
    sources: dict[str, AuthenticatedSource],
    facts: ProducerFactsFields,
) -> tuple[dict[str, bytes], ParameterIdentity, tuple[RequestArtifactReference, ...]]:
    request = admitted.request
    configuration = admitted.configuration
    if configuration.workload_configuration is None:
        raise GraphAdmissionError("graph execution requires an explicit workload")
    parameters_by_name = _extract_parameters(configuration, sources["parameters"].payload)
    fingerprint = parameter_fingerprint_of(configuration, parameters_by_name)
    base_identity = ParameterIdentity(fingerprint, fingerprint)
    if request.verb == "backward-from-cache":
        joined = authenticate_cache_producer(admitted, sources, base_identity, facts)
        param_identity = joined.parameters
        snapshot_refs: tuple[RequestArtifactReference, ...] = (
            *request.inputs,
            joined.original_input,
        )
    else:
        param_identity = adopt_parameter_authority(request, configuration, sources, base_identity)
        snapshot_refs = request.inputs
    storage_dtype = (
        TensorDType.BF16
        if configuration.execution_configuration.storage_dtype == "bf16"
        else TensorDType.FP32
    )
    needs_cache = any(item.name == "activation_cache" for item in request.expected_outputs)
    prediction_only = (
        request.verb == "forward"
        and configuration.workload_configuration.loss_identity is None
        and not needs_cache
    )
    with tempfile.TemporaryDirectory(prefix="kamerton-iree-graph-") as temp_dir:
        manifest = export_configuration_stablehlo_bundle(
            _SOURCE_ROOT,
            request.configuration_json,
            Path(temp_dir),
            include_optimizer=False,
            prediction_only=prediction_only,
        )
        owner = KernelExecutionOwner()
        try:
            with owner.activate():
                if request.verb == "forward":
                    payloads = _execute_single_forward(
                        admitted, sources, manifest, parameters_by_name, storage_dtype
                    )
                else:
                    payloads = _execute_single_backward(
                        admitted, sources, manifest, parameters_by_name, storage_dtype
                    )
        finally:
            owner.close()
    return payloads, param_identity, snapshot_refs


def _validate_graph_roles(request: ParsedRequest, configuration: ConfigurationRecord) -> None:
    workload = configuration.workload_configuration
    if workload is None:
        raise GraphAdmissionError("graph request requires a workload configuration")
    inputs = {item.name for item in request.inputs}
    outputs = {item.name for item in request.expected_outputs}
    has_loss = workload.loss_identity is not None
    if request.verb == "forward":
        if FORWARD_CONTROL_ROLE in inputs or any(name.startswith("step_") for name in inputs):
            admit_forward_sequence_request(request, configuration)
            return
        expected_in = {"parameters", "input"} | ({"target"} if has_loss else set())
        expected_out = {"output"} | ({"loss"} if has_loss else set())
        if "activation_cache" in outputs:
            expected_out.add("activation_cache")
    else:
        if not has_loss:
            raise GraphAdmissionError("backward requires an explicit selected loss")
        expected_in = (
            {"parameters", "target", "activation_cache", "activation_cache_report"}
            if request.verb == "backward-from-cache"
            else {"parameters", "input", "target"}
        )
        expected_out = {"backward_output", "gradient_snapshot"}
    lineage = inputs & {"parameter_state_report", "last_reset_event"}
    if inputs != expected_in | lineage or outputs != expected_out:
        raise GraphAdmissionError("graph artifact roles differ from the selected verb/loss")


def execute_ordinary_graph(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Execute forward, forward_sequence, backward, or backward-from-cache with report-last IO."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryArtifactTransaction(request.output_directory, directory, report_path)
    artifacts: dict[Path, bytes] = {}
    try:
        if request.verb not in ("forward", "backward", "backward-from-cache"):
            raise GraphAdmissionError("ordinary graph execution requires an exact graph verb")
        admitted = admit_configuration(payload, request.verb, private_route_expectation(request))
        validate_artifact_declarations(admitted.request)
        require_admitted_host_capacity(admitted.configuration)
        _validate_graph_roles(admitted.request, admitted.configuration)
        destinations = output_destinations(admitted.request, directory, publication)
        expectations = current_producer_expectations()
        facts = current_producer_facts()
        snapshots: tuple[dict[str, object], ...] = ()
        if any(item.name == FORWARD_CONTROL_ROLE for item in request.inputs):
            prepared = prepare_forward_sequence(admitted, directory)
            with PreparedExportedForwardSequence(prepared) as sequence:
                sequence.run(sequence.work_limit)
                payloads = capture_forward_sequence_payloads(prepared, sequence.finish())
            outputs = captured_output_references(admitted.request, payloads)
        else:
            sources = read_authenticated_artifacts(admitted.request, directory)
            payloads, param_identity, snapshot_refs = _execute_single_graph(
                admitted, sources, facts
            )
            outputs = captured_output_references(admitted.request, payloads)
            for role in ("activation_cache", "gradient_snapshot"):
                if role in payloads:
                    ref = next(item for item in outputs if item.name == role)
                    snapshots = (
                        phase_snapshot(
                            (admitted.request, admitted.request.verb, snapshot_refs),
                            admitted.configuration,
                            facts,
                            param_identity,
                            (ref, payloads[role]),
                        ),
                    )
        if current_producer_expectations() != expectations:
            raise RuntimeError("ordinary graph source/runtime changed before publication")
        report = graph_report(admitted.request, outputs, snapshots=snapshots)
        artifacts = {destinations[name]: data for name, data in payloads.items()}
    except Exception as error:
        report = graph_report(request, (), error=error)
    publication.publish(artifacts, serialize_report(report))
    return report

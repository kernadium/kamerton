"""JAX-owned graph-only/training ordinary initialization and acyclic lineage publication."""

from pathlib import Path

from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    InitializationInputError,
    decode_initialization_input,
)
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_python_shared.initialization.lineage import ordinary_initialization_lineage
from kamerton_python_shared.runner.artifact_formats import (
    INIT_GRAPH_OUTPUT_FORMATS,
    INIT_TRAINING_OUTPUT_FORMATS,
    PROTOCOL_FORMAT,
)
from kamerton_python_shared.runner.record_projection import finish_initial_training_lineage

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax._internal.optimizer_device_adapter import (
    JaxOptimizerDeviceOperations,
    ParameterRegistrySource,
)
from kamerton_jax.optimizer.persistence_dump import capture_state_tensorpack

from ._artifact_budgets import parameter_budget
from ._ordinary_admission import (
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from ._ordinary_artifacts import declared_artifacts, output_reference, read_artifact
from ._ordinary_errors import OrdinaryRequestError, invalid
from ._ordinary_publication import OrdinaryPublication
from ._ordinary_report import classify_failure, ordinary_report
from ._ordinary_state_capture import capture_parameter_state


def _admit(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication
) -> OrdinaryAdmission:
    configuration = admit_configuration(request, "init")
    if configuration.workload_configuration is not None:
        raise invalid("init requires null workload_configuration")
    if len(request.inputs) != 1 or request.inputs[0].name != "initialization_input":
        raise invalid("init requires exactly its authenticated initialization_input")
    formats = (
        INIT_GRAPH_OUTPUT_FORMATS
        if configuration.optimizer_configuration is None
        else INIT_TRAINING_OUTPUT_FORMATS
    )
    return OrdinaryAdmission(configuration, admit_outputs(request, directory, publication, formats))


def _lineage(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    seed: AuthenticatedInitializationInput,
    generation: str,
    payloads: dict[str, bytes],
) -> bytes:
    return ordinary_initialization_lineage(
        (request, admission.configuration, seed), generation, payloads, output_reference
    )


def _execute(
    request: ParsedRequest, admission: OrdinaryAdmission, seed: AuthenticatedInitializationInput
) -> dict[str, bytes]:
    configuration = admission.configuration
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.initialize(configuration, anchor, initialization_input=seed)
    parameter_payload, artifact = capture_parameter_state(
        configuration, parameters, parameter_budget(configuration)
    )
    if artifact.parameter_generation_id != artifact.parameter_fingerprint:
        raise RuntimeError("initial parameter generation differs from its exact fingerprint")
    payloads = {"initial_parameters": parameter_payload}
    generation = artifact.parameter_generation_id
    if configuration.optimizer_configuration is None:
        payloads["initialization_record"] = _lineage(request, admission, seed, generation, payloads)
        return payloads
    source, operations = ParameterRegistrySource(parameters), JaxOptimizerDeviceOperations()
    state = optimizer.create_state(configuration, source, operations)
    state_payload = capture_state_tensorpack(configuration, source, state, operations)
    return finish_initial_training_lineage(
        payloads,
        state_payload,
        lambda: _lineage(request, admission, seed, generation, payloads),
        lambda ledger: optimizer.dump_state(
            configuration,
            source,
            optimizer.OptimizerStateAndLedger(
                optimizer_state=state, neuron_reset_generation_ledger=ledger
            ),
            operations,
        ),
        "initial optimizer state changed while constructing its ordinary lineage",
    )


def execute_ordinary_init(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Authenticate complete init input, privately execute, then publish all outputs/report last."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryPublication(request.output_directory, directory, report_path)
    try:
        admission = _admit(request, directory, publication)
        reference = request.inputs[0]
        seed_payload = read_artifact(reference, directory, PROTOCOL_FORMAT)
        try:
            seed = decode_initialization_input(
                seed_payload,
                expected_byte_count=int(reference.byte_count),
                expected_sha256=reference.sha256,
            )
        except InitializationInputError as error:
            raise OrdinaryRequestError("io_or_format_error", 4, str(error)) from error
        payloads = _execute(request, admission, seed)
        artifacts, outputs = declared_artifacts(request, admission, payloads)
        report = ordinary_report(request, outputs, None)
        publication.publish(artifacts, serialize_report(report))
        return report
    except Exception as error:
        report = ordinary_report(request, (), classify_failure(error))
        publication.publish({}, serialize_report(report))
        return report

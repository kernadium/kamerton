"""Report-last python_iree capabilities publication with live resident forward probe."""

from __future__ import annotations

import hashlib
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

import numpy as np
import rfc8785
from kamerton_canonical.configuration import WorkloadConfiguration, decode_initialization_input
from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    ProtocolError,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestedExecution,
    parse_request,
)
from kamerton_python_shared.initialization.values import materialize_host_parameters
from kamerton_python_shared.route_selection import RouteIdentity, route_identity
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.report_projection import (
    fp16_recipe_refusal_report,
    recipe_declares_fp16,
)
from kamerton_python_shared.training.residency import project_training_state_residency

from ..configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    plan_parameter_shapes,
    serialize_configuration,
)
from ..engine.capability.capabilities import (
    CapabilityTargetNotObservedError,
    observe_runtime_capability_target,
)
from ..engine.capability.capability_public_evidence import CapabilityEvidencePublication
from ..engine.capability.capability_public_identity import (
    CapabilityEvidenceNotStartedError,
    CapabilityRouteIdentity,
)
from ..engine.capability.capability_public_validation import validate_capability_publication
from ..engine.capability.capability_publication import (
    CapabilityPublicationScope,
    CapturedCapabilityPublication,
    prepare_capability_publication,
)
from ..engine.capability.capability_registration import (
    ROUTE_PREDICATE_REGISTRATIONS,
    target_identity_registration,
)
from ..engine.capability.capability_source_registration import installed_capability_route
from ..engine.execution_profiles import PRIVATE_EXECUTION_PROFILES, private_execution_profile
from ..engine.jax_exported import (
    ExportedResidentSession,
    ExportedSessionInputs,
    export_configuration_stablehlo_bundle,
)
from ..kernels.execution_owner import KernelExecutionOwner
from ..kernels.storage_port import read_device_array_to_host
from .ordinary_identity import current_producer_document
from .ordinary_report import captured_output_references, graph_report, output_destinations
from .ordinary_route import (
    PRIVATE_ROUTES,
    GraphAdmissionError,
    _authenticate_executed_routes,
    select_route_target,
)
from .selftest_fixtures import PrivateSelftestFixtures, prepare_private_selftest_fixtures

_PROBE_SEED = b'{"parameter_seed":"0x0000000000000123"}'
_PROBE_WIDTH = 16
_PROBE_BATCH = 2

PREPARED_EXECUTION_ROUTES = tuple(
    ExecutionConfiguration(
        **route,
        master_dtype="fp32",
        compute_dtype=profile.compute_dtype,
        accumulation_dtype="fp32",
        storage_dtype=profile.compute_dtype,
        materialization_permission="none",
    )
    for route, _target in PRIVATE_ROUTES
    for profile in PRIVATE_EXECUTION_PROFILES
)


def _admit_capability_request(request: ParsedRequest) -> None:
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or request.verb != "capabilities"
        or not request.request_id
        or request.configuration_json not in (b"null", b"{}")
        or request.allow_substitution
        or request.inputs
        or len(request.expected_outputs) != 1
    ):
        raise GraphAdmissionError("capability request envelope differs from PROTOCOL-001")
    declaration = request.expected_outputs[0]
    root = PurePosixPath(request.output_directory)
    output_path = PurePosixPath(declaration.path)
    if (
        declaration.name != "capability_evidence"
        or declaration.contract_id != PROTOCOL_CONTRACT
        or declaration.media_type != "application/json"
        or output_path.is_absolute()
        or not output_path.is_relative_to(root)
    ):
        raise GraphAdmissionError("capability request expected_outputs differs from PROTOCOL-001")


def prepare_build_capability_roster(source_root: Path) -> PrivateSelftestFixtures:
    """Authenticate retained fixture identities across every build-owned execution profile."""
    return prepare_private_selftest_fixtures(source_root, PREPARED_EXECUTION_ROUTES)


def _observe_resident_forward_route(source_root: Path, execution: ExecutionConfiguration) -> None:
    """Run a 2-input, 3-call resident forward probe over ExportedResidentSession."""
    configuration = ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        execution_configuration=execution,
        model_configuration=ModelConfiguration(
            input_width=_PROBE_WIDTH,
            model_width=_PROBE_WIDTH,
            intermediate_width=_PROBE_WIDTH,
            block_count=1,
            output_width=_PROBE_WIDTH,
            output_bias=False,
            rms_epsilon=1.0e-5,
        ),
        optimizer_configuration=None,
        workload_configuration=WorkloadConfiguration(batch_size=_PROBE_BATCH, loss_identity=None),
    )
    initialization = decode_initialization_input(
        _PROBE_SEED,
        expected_byte_count=len(_PROBE_SEED),
        expected_sha256=hashlib.sha256(_PROBE_SEED).hexdigest(),
    )
    plan = plan_parameter_shapes(configuration.model_configuration)
    host_params = materialize_host_parameters(
        configuration.model_configuration, plan, initialization.parameter_seed
    )
    params_by_name = {
        item.descriptor.name.canonical_name: np.frombuffer(item.payload_bytes, dtype="<f4")
        .copy()
        .reshape(item.descriptor.shape.dimensions)
        for item in host_params
    }
    first = np.arange(_PROBE_BATCH * _PROBE_WIDTH, dtype=np.float32).reshape(
        _PROBE_BATCH, _PROBE_WIDTH
    ) / np.float32(_PROBE_BATCH * _PROBE_WIDTH) - np.float32(0.5)
    second = np.flip(first, axis=1).copy() + np.float32(0.125)
    with tempfile.TemporaryDirectory(prefix="kamerton-iree-cap-probe-") as temp_dir:
        manifest = export_configuration_stablehlo_bundle(
            source_root,
            serialize_configuration(configuration),
            Path(temp_dir),
            include_optimizer=False,
            prediction_only=True,
        )
        owner = KernelExecutionOwner()
        try:
            with (
                owner.activate(),
                ExportedResidentSession(
                    manifest, ExportedSessionInputs(params_by_name, first)
                ) as session,
            ):
                out_a, route_a = session.step_forward(first)
                out_b, route_b = session.step_forward(second)
                out_c, route_c = session.step_forward(first)
                host_a = read_device_array_to_host(out_a)
                host_c = read_device_array_to_host(out_c)
                if not np.array_equal(host_a, host_c):
                    raise RuntimeError("resident forward sequence probe output drifted")
                _ = read_device_array_to_host(out_b)
                _authenticate_executed_routes((route_a, route_b, route_c))
        finally:
            owner.close()


def resident_forward_sequence_rows(
    source_root: Path, admitted_route: RouteIdentity
) -> list[dict[str, object]]:
    """Run live BF16 resident forward probes on this process's admitted route."""
    rows: list[dict[str, object]] = []
    for execution in PREPARED_EXECUTION_ROUTES:
        executed = route_identity(execution) == admitted_route and execution.compute_dtype == "bf16"
        if executed:
            _observe_resident_forward_route(source_root, execution)
        rows.append(
            {
                "resolved_execution": asdict(execution),
                "status": "implemented" if executed else "not_started",
            }
        )
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            rfc8785.dumps(cast(Any, row["resolved_execution"]))
        ).hexdigest(),
    )


def capture_ordinary_capabilities(request: ParsedRequest) -> CapturedCapabilityPublication:
    """Capture live HAL observation and resident-forward probe evidence for one route."""
    root = Path(__file__).resolve().parents[6]
    path = root / "spec/python-package-layout.json"
    selected = request.requested_execution
    route_id = ".".join((selected.engine_id, selected.backend_id, selected.provider_id))
    registrations = ROUTE_PREDICATE_REGISTRATIONS.get(route_id)
    if registrations is None:
        raise ValueError("capability request differs from the installed python_iree physical route")
    route = installed_capability_route(path.read_bytes(), route_id)
    if (selected.engine_id, selected.backend_id, selected.provider_id, selected.device_id) != (
        route.engine_id,
        route.backend_id,
        route.provider_id,
        route.device_id,
    ):
        raise ValueError("capability request differs from the installed python_iree physical route")
    select_route_target(selected)
    fixtures = prepare_build_capability_roster(root)
    producer_bytes = rfc8785.dumps(cast(Any, current_producer_document()))
    producer = hashlib.sha256(producer_bytes).hexdigest()
    observation = observe_runtime_capability_target(producer)
    declaration = request.expected_outputs[0]
    publication = CapabilityEvidencePublication(declaration.path, tuple(sys.orig_argv), producer)
    missing = {
        "type_present": "independent typed executable and exact dtype execution proof not captured",
        "library_accelerated": "library use and full compiled/runtime link closure not captured",
        "native_matrix_core_on_this_device": "instruction, route and tile proof not captured",
    }
    proofs = tuple(
        (row.predicate_id, f"{row.dtype}: {missing[row.predicate_kind]}")
        for row in registrations
        if row.dtype is not None
    )
    scope = CapabilityPublicationScope(
        registrations,
        fixtures.roster_sha256,
        tuple(
            project_training_state_residency(
                tuple(
                    RequestedExecution(**asdict(item))
                    for item in PREPARED_EXECUTION_ROUTES
                    if private_execution_profile(item.compute_dtype) is not None
                ),
                "implemented",
            )
        ),
        missing_proof=proofs,
        resident_forward_sequence=tuple(
            resident_forward_sequence_rows(root, route_identity(selected))
        ),
    )
    capture = prepare_capability_publication(
        route,
        observation,
        publication,
        {
            target_identity_registration(route_id).predicate_id: True,
            **{identity: "not_claimed" for identity, _proof in proofs},
        },
        scope,
    )
    if observe_runtime_capability_target(producer) != observation:
        raise RuntimeError("IREE selected capability device changed during resident observation")
    if rfc8785.dumps(cast(Any, current_producer_document())) != producer_bytes:
        raise RuntimeError("capability producer changed during same-device target observation")
    return capture


def _target_refusal(request: ParsedRequest, error: Exception) -> EngineReport:
    selected = request.requested_execution
    registration = target_identity_registration(
        ".".join((selected.engine_id, selected.backend_id, selected.provider_id))
    )
    return replace(
        graph_report(request, ()),
        status="capability_refused",
        exit_code=5,
        refusal=CapabilityRefusal(
            reason_code=registration.unsupported_reason_code,
            explanation=str(error),
            capability_predicate_id=registration.predicate_id,
            predicate_value=False,
        ),
    )


def _validate_capture(capture: CapturedCapabilityPublication, request: ParsedRequest) -> None:
    selected = request.requested_execution
    route = CapabilityRouteIdentity(
        selected.engine_id, selected.backend_id, selected.provider_id, selected.device_id
    )
    result = capture.result
    devices = cast(list[dict[str, Any]], result["device_rows"])
    reference = devices[0]["topology"]["compute_unit_count"]["non_exposure_evidence"]
    declaration = request.expected_outputs[0]
    publication = CapabilityEvidencePublication(
        declaration.path, tuple(reference["producer_argv"]), reference["producer_identity_sha256"]
    )
    validate_capability_publication(capture, publication, route)


def execute_ordinary_capabilities(
    payload: bytes, directory: Path, report_path: Path
) -> EngineReport:
    """Pin destinations, capture one complete capability answer, and publish report-last."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryArtifactTransaction(request.output_directory, directory, report_path)
    if recipe_declares_fp16(request):
        report = fp16_recipe_refusal_report(graph_report(request, ()))
        publication.publish({}, serialize_report(report))
        return report
    artifacts: dict[Path, bytes] = {}
    try:
        _admit_capability_request(request)
        destinations = output_destinations(request, directory, publication)
        capture = capture_ordinary_capabilities(request)
        _validate_capture(capture, request)
        payloads = {"capability_evidence": capture.payload}
        outputs = captured_output_references(request, payloads)
        report = replace(
            graph_report(request, outputs),
            resolved_execution=request.requested_execution,
            capabilities=freeze_protocol_json_object(capture.result),
        )
        artifacts = {destinations["capability_evidence"]: capture.payload}
    except CapabilityEvidenceNotStartedError as error:
        report = replace(
            graph_report(request, (), error=error),
            error=ProtocolError(
                reason_code="capability_evidence_not_started",
                message=str(error),
            ),
        )
    except CapabilityTargetNotObservedError as error:
        report = _target_refusal(request, error)
    except Exception as error:
        report = graph_report(request, (), error=error)
    publication.publish(artifacts, serialize_report(report))
    return report

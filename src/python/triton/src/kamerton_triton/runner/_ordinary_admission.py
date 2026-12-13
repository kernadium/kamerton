"""Current graph admission, including optional producer authority and retained forward cache."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
)
from kamerton_python_shared.graph.forward_sequence import (
    FORWARD_CONTROL_ROLE,
    MAXIMUM_FORWARD_INPUTS,
)
from kamerton_python_shared.graph.forward_sequence import (
    forward_sequence_sources as shared_forward_sequence_sources,
)
from kamerton_python_shared.runner.artifact_formats import (
    PROTOCOL_CONTRACT,
    TENSORPACK_CONTRACT,
    TENSORPACK_MEDIA_TYPE,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    parse_configuration,
)
from kamerton_triton.engine._execution_route import (
    UnsupportedExecutionRouteError,
    require_execution_route,
    supports_execution_route,
)
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
)

from ._artifact_budgets import artifact_budget
from ._ordinary_artifacts import (
    require_parameter_budget,
    require_source_extent,
)
from ._ordinary_errors import invalid, unsupported
from ._ordinary_publication import ForwardPublication
from ._registered_routes import require_registered_identifiers

__all__ = [
    "FORWARD_CONTROL_ROLE",
    "MAXIMUM_FORWARD_INPUTS",
    "ForwardAdmission",
    "OutputRefusals",
    "admit_backward",
    "admit_forward",
    "admit_graph_route",
    "admit_state_configuration",
    "forward_sequence_sources",
    "pinned_destinations",
    "require_resolved_route",
    "resolved_execution",
    "unique_roles",
]


@dataclass(frozen=True, slots=True)
class ForwardAdmission:
    """One exact current model/workload/route and its closed output declarations."""

    configuration: AdmittedConfiguration
    destinations: tuple[Path, ...]


def resolved_execution(request: ParsedRequest) -> RequestedExecution:
    """Select only the existing Triton candidate identity; never silently substitute a provider."""

    selected = request.requested_execution
    return RequestedExecution(
        engine_id=CAPABILITY_ENGINE_ID,
        backend_id=CAPABILITY_BACKEND_ID,
        provider_id=CAPABILITY_PROVIDER_ID,
        configuration_id=selected.configuration_id,
        target_id=CAPABILITY_TARGET_ID,
        device_id=CAPABILITY_DEVICE_ID,
        master_dtype=selected.master_dtype,
        compute_dtype=selected.compute_dtype,
        accumulation_dtype=selected.accumulation_dtype,
        storage_dtype=selected.storage_dtype,
        materialization_permission=selected.materialization_permission,
    )


def admit_graph_route(
    request: ParsedRequest, verb: str, *, loss_required: bool
) -> AdmittedConfiguration:
    """Authenticate one graph verb's envelope, configuration, route identity and numeric route."""

    configuration = _parse_admitted_configuration(
        request, verb, f"{verb} requires a request identity and explicit configuration object"
    )
    configuration.require_workload(loss_required=loss_required)
    _require_execution_identity(request, configuration, verb)
    if not supports_execution_route(configuration):
        raise unsupported(f"{verb}.numeric_route")
    require_parameter_budget(configuration)
    _require_declared_source_extents(request, configuration)
    return configuration


@dataclass(frozen=True, slots=True)
class OutputRefusals:
    """One verb's refusal texts for a declared output's format and for a repeated destination."""

    wrong_format: str
    repeated_destination: str


def admit_state_configuration(request: ParsedRequest, verb: str) -> AdmittedConfiguration:
    """Admit an init, train-step or reset-neurons envelope and parse its configuration object."""

    return _parse_admitted_configuration(
        request, verb, f"{verb} requires an identity and complete configuration"
    )


def require_resolved_route(
    request: ParsedRequest, configuration: AdmittedConfiguration, verb: str
) -> None:
    """Require the requested execution identity and an implemented compute-storage route."""

    _require_execution_identity(request, configuration, verb)
    try:
        require_execution_route(configuration)
    except UnsupportedExecutionRouteError as error:
        raise unsupported(f"{verb}.numeric_route") from error


def pinned_destinations(
    request: ParsedRequest,
    formats: Mapping[str, tuple[str, str]],
    directory: Path,
    *,
    publication: ForwardPublication,
    refusals: OutputRefusals,
) -> tuple[Path, ...]:
    """Admit every declared output's contract and media type and pin its distinct destination."""

    destinations: list[Path] = []
    for declaration in request.expected_outputs:
        if (declaration.contract_id, declaration.media_type) != formats[declaration.name]:
            raise invalid(refusals.wrong_format)
        destinations.append(publication.destination(declaration.path, directory))
    if len(set(destinations)) != len(destinations):
        raise invalid(refusals.repeated_destination)
    return tuple(destinations)


def _parse_admitted_configuration(
    request: ParsedRequest, verb: str, missing_identity: str
) -> AdmittedConfiguration:
    """Admit the current ordinary envelope of one verb and parse its configuration object.

    ``missing_identity`` is the verb family's refusal text for a request without an identity or
    an explicit configuration object.
    """

    if request.contract_id != PROTOCOL_CONTRACT or request.verb != verb:
        raise invalid(f"only the current ordinary {verb} request is accepted")
    if not request.request_id or not request.configuration_is_object:
        raise invalid(missing_identity)
    return parse_configuration(
        request.configuration_json,
        expected_byte_count=len(request.configuration_json),
        expected_sha256=hashlib.sha256(request.configuration_json).hexdigest(),
    )


def _require_execution_identity(
    request: ParsedRequest, configuration: AdmittedConfiguration, verb: str
) -> None:
    """Require the requested execution to be the configuration's own and the Triton candidate."""

    _require_execution_match(request, configuration)
    if request.requested_execution != resolved_execution(request):
        raise unsupported(f"{verb}.execution_identity")


def _require_declared_source_extents(
    request: ParsedRequest, configuration: AdmittedConfiguration
) -> None:
    """Refuse impossible single-record sources before any materialization/read.

    These ordinary sources have a fixed dtype/name/shape, so their encoded
    extent is exact. A declaration never supplies or enlarges this budget.
    """
    for source in request.inputs:
        role = source.name.rsplit("_", 1)[-1] if source.name.startswith("step_") else source.name
        if role in {"input", "target"}:
            expected = artifact_budget(configuration, role).maximum_file_bytes
            require_source_extent(source, expected)


def unique_roles(request: ParsedRequest) -> tuple[tuple[str, ...], tuple[str, ...]]:
    inputs = tuple(reference.name for reference in request.inputs)
    outputs = tuple(declaration.name for declaration in request.expected_outputs)
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise invalid(f"{request.verb} artifact roles must be unique")
    return inputs, outputs


def admit_forward(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> ForwardAdmission:
    """Validate schema roles, route/config equality and resource bounds before file reads."""

    configuration = admit_graph_route(request, "forward", loss_required=False)
    inputs, outputs = unique_roles(request)
    _require_activated_roles(inputs, outputs)
    if FORWARD_CONTROL_ROLE in inputs or any(name.startswith("step_") for name in inputs):
        forward_sequence_sources(request)
        if (
            configuration.optimizer_configuration is not None
            or configuration.require_workload().loss_identity is not None
            or set(outputs) != {"output"}
        ):
            raise invalid("forward sequence requires weights only and one final output")
        return ForwardAdmission(configuration, _destinations(request, directory, publication))
    loss_requested = "target" in inputs
    if loss_requested != (configuration.require_workload().loss_identity is not None):
        raise invalid("forward target presence must match the configured loss identity")
    expected_inputs = (
        {"parameters", "input", "target"} if loss_requested else {"parameters", "input"}
    )
    expected_inputs.update(
        name for name in ("parameter_state_report", "last_reset_event") if name in inputs
    )
    expected_outputs = {"output", "loss"} if loss_requested else {"output"}
    if "activation_cache" in outputs:
        expected_outputs.add("activation_cache")
    if set(inputs) != expected_inputs or set(outputs) != expected_outputs:
        raise invalid("forward target, configured loss and declared loss output must agree exactly")
    return ForwardAdmission(configuration, _destinations(request, directory, publication))


def forward_sequence_sources(request: ParsedRequest) -> tuple[RequestArtifactReference, ...]:
    """Order K distinct contiguous inputs once, separately from the forward count."""
    try:
        return shared_forward_sequence_sources(request)
    except ValueError as error:
        raise invalid(str(error)) from error


def admit_backward(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> ForwardAdmission:
    """Admit backward with optional persisted generation authority and two output records."""

    configuration = admit_graph_route(request, "backward", loss_required=True)
    inputs, outputs = unique_roles(request)
    if "last_reset_event" in inputs and "parameter_state_report" not in inputs:
        raise invalid("last_reset_event requires its parameter_state_report")
    if "diagnostic_capture_selection" in inputs or "diagnostic_capture" in outputs:
        raise unsupported("backward.diagnostic_capture")
    graph_roles = {"parameters", "input", "target"}
    graph_roles.update(
        name for name in ("parameter_state_report", "last_reset_event") if name in inputs
    )
    if set(inputs) != graph_roles or set(outputs) != {
        "backward_output",
        "gradient_snapshot",
    }:
        raise invalid(
            "backward requires parameters, input and target, optional state authority, "
            "and two outputs"
        )
    return ForwardAdmission(configuration, _destinations(request, directory, publication))


def _destinations(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> tuple[Path, ...]:
    destinations: list[Path] = []
    for declaration in request.expected_outputs:
        if (
            declaration.contract_id != TENSORPACK_CONTRACT
            or declaration.media_type != TENSORPACK_MEDIA_TYPE
        ):
            raise invalid(f"{request.verb} output contract or media type is invalid")
        destinations.append(publication.destination(declaration.path, directory))
    if len(set(destinations)) != len(destinations):
        raise invalid(f"{request.verb} output destinations must be distinct")
    return tuple(destinations)


def _require_activated_roles(inputs: tuple[str, ...], outputs: tuple[str, ...]) -> None:
    if "last_reset_event" in inputs and "parameter_state_report" not in inputs:
        raise invalid("last_reset_event requires its parameter_state_report")
    if "diagnostic_capture_selection" in inputs or "diagnostic_capture" in outputs:
        raise unsupported("forward.diagnostic_capture")


def _require_execution_match(request: ParsedRequest, configuration: AdmittedConfiguration) -> None:
    execution = configuration.execution_configuration
    actual = RequestedExecution(
        engine_id=execution.engine_id,
        backend_id=execution.backend_id,
        provider_id=execution.provider_id,
        configuration_id=execution.configuration_id,
        target_id=execution.target_id,
        device_id=execution.device_id,
        master_dtype=execution.master_data_type.value,
        compute_dtype=execution.compute_data_type.value,
        accumulation_dtype=execution.accumulation_data_type.value,
        storage_dtype=execution.storage_data_type.value,
        materialization_permission=execution.materialization_permission,
    )
    if actual != request.requested_execution:
        raise invalid("requested execution differs from the authenticated configuration")
    require_registered_identifiers(actual)

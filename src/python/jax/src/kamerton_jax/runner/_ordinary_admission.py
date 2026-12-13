"""JAX-owned current ordinary configuration, role and source-route admission."""

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_python_shared.route_selection import RouteIdentity, route_identity
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT

from kamerton_jax._internal.execution_device import (
    JAX_GPU_ROUTE,
    JAX_ROUTES,
    select_configured_device,
)
from kamerton_jax.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)
from kamerton_jax.engine._materialization_capacity import require_host_capacity
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    require_jax_grad_configuration,
)
from kamerton_jax.optimizer.device_program.programs import flushes_subnormal_floats
from kamerton_jax.tensorpack import TensorPackResourceBudget

from ._artifact_budgets import parameter_budget
from ._ordinary_errors import invalid, unsupported
from ._ordinary_publication import OrdinaryPublication

ORDINARY_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=64 * 1024 * 1024,
    maximum_tensor_count=65_536,
    maximum_total_payload_byte_count=64 * 1024 * 1024,
)
# One route identity: engine_id, backend_id, provider_id, target_id and device_id, in that order.
type JaxRoute = RouteIdentity


@dataclass(frozen=True, slots=True)
class OrdinaryAdmission:
    """One independently authenticated engine request and private output declaration set."""

    configuration: ConfigurationRecord
    destinations: tuple[Path, ...]


def resolved_execution(request: ParsedRequest) -> RequestedExecution:
    """Select the actual JAX source candidate, without substituting a runtime or registration.

    A request naming an admitted route resolves to itself; any other request resolves to the
    GPU route, so the caller's equality check refuses it exactly as before the CPU route.
    """
    selected = request.requested_execution
    route = route_identity(selected)
    engine, backend, provider, target, device = route if route in JAX_ROUTES else JAX_GPU_ROUTE
    return RequestedExecution(
        **{
            **asdict(selected),
            "engine_id": engine,
            "backend_id": backend,
            "provider_id": provider,
            "target_id": target,
            "device_id": device,
        }
    )


def select_route_device(execution: RequestedExecution) -> None:
    """Select the admitted route's device class for this one-request process."""
    select_configured_device(execution)


def route_flushes_subnormals(execution: RequestedExecution) -> bool:
    """Report whether the admitted JAX route flushes subnormal floats to zero."""
    device = JAX_ROUTES.get(route_identity(execution))
    if device is None:
        raise ValueError("subnormal flush declaration requires an admitted JAX route")
    return flushes_subnormal_floats(device.platform)


def admit_configuration(request: ParsedRequest, verb: str) -> ConfigurationRecord:
    """Authenticate bytes, exact requested route and representable parameter inventory."""
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or request.verb != verb
        or not request.request_id
        or not request.configuration_is_object
    ):
        raise invalid(f"{verb} requires the current explicit configuration request")
    payload = request.configuration_json
    configuration = validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    )
    execution = configuration.execution_configuration
    if RequestedExecution(**asdict(execution)) != request.requested_execution:
        raise invalid("requested execution differs from the authenticated configuration")
    if request.requested_execution != resolved_execution(request):
        raise unsupported(f"{verb}.execution_identity")
    select_route_device(request.requested_execution)
    if (
        execution.master_dtype != "fp32"
        or execution.accumulation_dtype != "fp32"
        or execution.compute_dtype not in ("fp32", "bf16")
        or execution.storage_dtype != execution.compute_dtype
        or execution.materialization_permission != "none"
    ):
        raise unsupported(f"{verb}.numeric_route")
    try:
        budget = parameter_budget(configuration)
    except ValueError as error:
        raise invalid(str(error)) from error
    require_host_capacity(budget.maximum_total_payload_byte_count, "ordinary parameter plan")
    try:
        require_jax_grad_configuration(configuration)
    except ValueError as error:
        raise invalid(str(error)) from error
    return configuration


def admit_outputs(
    request: ParsedRequest,
    directory: Path,
    publication: OrdinaryPublication,
    formats: Mapping[str, tuple[str, str]],
) -> tuple[Path, ...]:
    """Admit a closed engine-owned role/format set before opening any input or allocating."""
    names = tuple(item.name for item in request.expected_outputs)
    if len(names) != len(formats) or set(names) != formats.keys():
        raise invalid(f"{request.verb} output roles differ from its configured branch")
    destinations: list[Path] = []
    for item in request.expected_outputs:
        if (item.contract_id, item.media_type) != formats[item.name]:
            raise invalid(f"{request.verb} output format differs from its role")
        destinations.append(publication.destination(item.path, directory))
    if len(set(destinations)) != len(destinations):
        raise invalid("ordinary output destinations must be distinct")
    return tuple(destinations)

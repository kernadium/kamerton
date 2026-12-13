"""Closed prepared ordinary selftest admission; public installation remains separate."""

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT

from .._ordinary_admission import resolved_execution, select_route_device
from .._ordinary_errors import invalid, unsupported
from ..capabilities.prepared_capability_roster import PREPARED_EXECUTION_ROUTES


def admit_selftest_request(request: ParsedRequest) -> None:
    """Reject caller fixture substitution and unsupported stores before any fixture work."""
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or request.verb != "selftest"
        or not request.request_id
        or not request.configuration_is_object
        or request.configuration_json != b"{}"
        or request.inputs
        or request.expected_outputs
        or request.allow_substitution
    ):
        raise invalid(
            "selftest requires empty configuration, inputs and outputs without substitution"
        )
    route = request.requested_execution
    if route != resolved_execution(request) or route.configuration_id != "jax_grad":
        raise unsupported("jax.selftest.execution")
    if route not in PREPARED_EXECUTION_ROUTES:
        raise unsupported("jax.selftest.numeric_route")
    select_route_device(route)

"""JAX ordinary sequence admission; the shared protocol leaf owns roles and count."""

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.graph.forward_sequence import forward_sequence_sources

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine._configuration import require_graph_workload

from .._ordinary_errors import invalid


def admit_forward_sequence(
    request: ParsedRequest, configuration: ConfigurationRecord
) -> tuple[RequestArtifactReference, ...]:
    """Keep cache, target/loss and optimizer outside the weights-only prediction path."""
    workload = require_graph_workload(configuration, loss_required=False)
    if (
        request.verb != "forward"
        or configuration.optimizer_configuration is not None
        or workload.loss_identity is not None
        or {declaration.name for declaration in request.expected_outputs} != {"output"}
    ):
        raise invalid("forward sequence requires weights only and one final output")
    try:
        return forward_sequence_sources(request)
    except ValueError as error:
        raise invalid(str(error)) from error

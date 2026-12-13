"""JAX-owned preallocation authentication of graph-only parameter artifact authority."""

import hashlib
from io import BytesIO

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.tensorpack import TensorPackResourceBudget

from .state import EngineStateArtifact
from .state_load import _generation_id, _host_parameters, _parameter_plan, _read_records


def authenticate_graph_parameters(
    configuration: ConfigurationRecord,
    payload: bytes,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> EngineStateArtifact:
    """Recompute inventory/fingerprint before device allocation; adopt no later transaction."""
    if type(payload) is not bytes or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("graph parameter payload differs from its authenticated reference")
    provisional = EngineStateArtifact(
        byte_count=len(payload),
        sha256=expected_sha256,
        parameter_generation_id=expected_sha256,
        parameter_fingerprint=expected_sha256,
    )
    plan = _parameter_plan(configuration)
    records = _read_records(BytesIO(payload), provisional, resource_budget)
    fingerprint = _generation_id(_host_parameters(plan, records))
    return EngineStateArtifact(
        byte_count=len(payload),
        sha256=expected_sha256,
        parameter_generation_id=fingerprint,
        parameter_fingerprint=fingerprint,
    )

"""Complete state artifact decoding and authenticated lineage joins shared by state verbs.

Decoding does not itself adopt a later generation: each consumer joins its own producer authority.
Historical reset evidence is checked without executing the event again.
"""

from collections.abc import Mapping
from functools import partial

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.optimizer.state.inventory import configuration_inventory_specs
from kamerton_python_shared.training.state_inputs import (
    InitialStateReader,
    StateLineagePolicy,
    StateRecordReader,
)
from kamerton_python_shared.training.state_records import InitialStateFields

from kamerton_jax import engine
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters
from kamerton_jax.optimizer import OptimizerStateError
from kamerton_jax.optimizer.inventory import StateTensorSpec, build_state_inventory
from kamerton_jax.optimizer.persistence_codec import validate_state_records
from kamerton_jax.optimizer.state_identity import (
    OptimizerStateIdentity,
    require_compatible_identity,
    state_identity,
)
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from ._artifact_budgets import artifact_budget, parameter_budget
from ._ordinary_errors import OrdinaryRequestError, invalid
from ._ordinary_graph import tensor_records
from ._parameter_authority import parameter_authority
from ._reset_history import authenticate_reset_event, require_reset_ledger

# Private data-only fields: no nominal dispatch, persisted type or public class guarantee.
AuthenticatedInitialState = InitialStateFields[
    engine.EngineStateArtifact, OptimizerStateArtifactPayloads, TensorRecord
]

_lineage = StateLineagePolicy[
    ConfigurationRecord,
    engine.EngineStateArtifact,
    OptimizerStateArtifactPayloads,
    TensorRecord,
    StateTensorSpec,
](
    authenticate_reset_event,
    require_reset_ledger,
    parameter_authority,
    lambda configuration: configuration_inventory_specs(
        configuration, plan_parameter_shapes, build_state_inventory
    ),
    lambda verb: invalid(
        f"{verb} requires exact initial state when no producer report is supplied"
    ),
    lambda verb: invalid(f"{verb} initial lineage cannot have reset history"),
    invalid,
)

require_state_lineage = _lineage.require_state_lineage
adopt_state = _lineage.adopt_state
require_fresh_state = _lineage.require_fresh_state
require_initial_joins = _lineage.require_initial_joins


_state_record_reader = StateRecordReader(
    tensor_records,
    lambda record: record.dtype is TensorDType.FP32,
    validate_state_records,
    lambda: OrdinaryRequestError("non_finite", 3, "optimizer state is nonfinite"),
    (OptimizerStateError, partial(OrdinaryRequestError, "io_or_format_error", 4)),
    configured_decode=lambda configuration, payload, digest: tensor_records(
        payload,
        digest,
        resource_budget=artifact_budget(configuration, "optimizer_state_tensorpack"),
    ),
)


def _state_records(
    configuration: ConfigurationRecord, payload: bytes, digest: str
) -> tuple[TensorRecord, ...]:
    return _state_record_reader.read(configuration, payload, digest)


def decode_initial_state(
    request: ParsedRequest,
    configuration: ConfigurationRecord,
    payloads: Mapping[str, bytes],
) -> AuthenticatedInitialState:
    """Authenticate native parameters, then join the exact descriptor/state/ledger members."""

    budget = artifact_budget(configuration, "optimizer_state_tensorpack")
    reader = InitialStateReader(
        lambda cfg, payload, digest: authenticate_graph_parameters(
            cfg, payload, digest, parameter_budget(cfg)
        ),
        lambda cfg: cfg,
        lambda cfg, descriptor: require_compatible_identity(
            OptimizerStateIdentity(
                descriptor.configuration_sha256, descriptor.optimizer_state_compatibility
            ),
            state_identity(cfg),
        ),
        _state_records,
        invalid,
        partial(OrdinaryRequestError, "io_or_format_error", 4),
        partial(OptimizerStateArtifactPayloads, state_resource_budget=budget),
    )
    return reader.decode(request, configuration, payloads)


__all__ = [
    "AuthenticatedInitialState",
    "adopt_state",
    "decode_initial_state",
    "require_fresh_state",
    "require_initial_joins",
    "require_state_lineage",
]

"""Complete state artifact decoding and authenticated lineage joins shared by state verbs.

Decoding does not itself adopt a later generation: each consumer joins its own producer authority.
Historical reset evidence is checked without executing the event again.
"""

from collections.abc import Mapping
from functools import partial

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.optimizer.state.inventory import configuration_inventory_specs
from kamerton_python_shared.training.state_inputs import (
    InitialStateReader,
    StateLineagePolicy,
    StateRecordReader,
)
from kamerton_python_shared.training.state_records import InitialStateFields

from kamerton_triton import engine
from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.optimizer import OptimizerStateArtifactPayloads, OptimizerStateError
from kamerton_triton.optimizer.inventory import StateTensorSpec, build_state_inventory
from kamerton_triton.optimizer.state_identity import (
    OptimizerStateIdentity,
    require_compatible_identity,
    state_identity,
)
from kamerton_triton.optimizer.state_record_validation import validate_state_records
from kamerton_triton.tensorpack import ResourceBudget, TensorRecord, read_tensor_pack

from ._artifact_budgets import optimizer_budget
from ._ordinary_errors import ForwardRequestError, invalid, unsupported
from ._parameter_authority import parameter_authority
from ._reset_history import authenticate_reset_event, require_reset_ledger
from ._state_configuration import target_configuration

# Private data-only fields: no nominal dispatch, persisted type or public class guarantee.
AuthenticatedInitialState = InitialStateFields[
    engine.EngineStateArtifact, OptimizerStateArtifactPayloads, TensorRecord
]

_lineage = StateLineagePolicy[
    AdmittedConfiguration,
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
    lambda verb: unsupported(f"{verb}.later_state"),
    lambda verb: unsupported(f"{verb}.later_state"),
    invalid,
)

require_state_lineage = _lineage.require_state_lineage
adopt_state = _lineage.adopt_state
require_fresh_state = _lineage.require_fresh_state
require_initial_joins = _lineage.require_initial_joins


def _validate_inventory_records(
    configuration: AdmittedConfiguration, records: tuple[TensorRecord, ...]
) -> None:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    inventory = build_state_inventory(
        configuration.model_configuration,
        plan_parameter_shapes(configuration.model_configuration),
        optimizer.optimizer_variant,
    )
    validate_state_records(inventory, records)


def _state_records(
    configuration: AdmittedConfiguration, payload: bytes, digest: str, *, budget: ResourceBudget
) -> tuple[TensorRecord, ...]:
    reader = StateRecordReader(
        lambda payload, digest: read_tensor_pack(payload, digest, budget).records,
        lambda record: record.element_data_type is ElementDataType.FP32,
        _validate_inventory_records,
        lambda: ForwardRequestError("non_finite", 3, "optimizer state is nonfinite"),
        (OptimizerStateError, partial(ForwardRequestError, "io_or_format_error", 4)),
    )
    return reader.read(configuration, payload, digest)


def decode_initial_state(
    request: ParsedRequest,
    configuration: AdmittedConfiguration,
    payloads: Mapping[str, bytes],
) -> AuthenticatedInitialState:
    """Authenticate native parameters, then join the exact descriptor/state/ledger members."""

    budget = optimizer_budget(configuration)
    reader = InitialStateReader(
        engine.authenticate_graph_parameters,
        target_configuration,
        lambda configuration, descriptor: require_compatible_identity(
            OptimizerStateIdentity(
                descriptor.configuration_sha256, descriptor.optimizer_state_compatibility
            ),
            state_identity(configuration),
        ),
        partial(_state_records, budget=budget),
        invalid,
        partial(ForwardRequestError, "io_or_format_error", 4),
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
    "target_configuration",
]

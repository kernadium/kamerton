"""Authenticate the complete OPT-AGE-001 reset authority before any device admission."""

from functools import partial
from typing import Never

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialProviderPort
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_material_request,
    reset_slice_sha256,
)
from kamerton_canonical.runner.protocol.initialization_record import (
    InitializationRecord,
    encode_initialization_record,
    initialization_record_sha256,
)
from kamerton_python_shared.neuron_reset.ledger import ResetLedgerReader
from kamerton_python_shared.optimizer.reset.values import (
    ResetPublicationReader,
    ResetRequestReader,
    require_reset_scope,
)

from kamerton_triton.configuration import AdmittedConfiguration, ModelConfiguration, TensorShape

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .persistence import OptimizerStateAndLedger
from .persistence_codec import PersistenceContext, persistence_context
from .ports import OptimizerParameterSource
from .reset_ledger import advance_generation_ledger
from .reset_material import material_reader
from .reset_records import (
    _RECORDS,
    AuthenticatedOptimizerReset,
    AuthenticatedResetSlice,
    AuthenticatedResetTensorMaterial,
    OptimizerResetPorts,
    OptimizerResetRequest,
    ResetTensorAxis,
)
from .state_identity import require_compatible_identity
from .step_validation import _validate_persistable_state

_request_reader = ResetRequestReader(
    OptimizerResetRequest,
    partial(OptimizerStateError, OptimizerStateErrorCode.INVALID_ARTIFACT),
)
_selection_reader = ResetLedgerReader(
    lambda error: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, str(error))
)


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


def _authenticate_external_authority(
    context: PersistenceContext,
    request: OptimizerResetRequest,
    initialization_record: InitializationRecord,
) -> None:
    lineage = initialization_record_sha256(encode_initialization_record(initialization_record))
    require_reset_scope(
        request,
        (
            lambda: context.configuration.configuration_sha256,
            lambda: context.parameters.parameter_generation_id,
            lambda: initialization_record.parameter_seed,
        ),
        lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
    )
    _request_reader.sha256(request.initialization_event_identity_sha256, "initialization lineage")
    if (
        lineage != request.initialization_event_identity_sha256
        or initialization_record.model_sha256 != context.model_sha256
        or initialization_record.initial_state_tensorpack_or_null is None
    ):
        _refuse(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optimizer reset initialization record differs from model or authenticated lineage",
        )
    _request_reader.sha256(request.action_identity_sha256, "action identity")
    if request.policy_identity_sha256 is not None:
        _request_reader.sha256(request.policy_identity_sha256, "policy identity")


def _snapshot_tensor_material(
    parameter_name: str,
    axis: ResetTensorAxis,
    fixed_index: int,
    payload: bytes,
) -> AuthenticatedResetTensorMaterial:
    return AuthenticatedResetTensorMaterial(
        parameter_name,
        axis,
        fixed_index,
        TensorShape((len(payload) // 4,)),
        payload,
        reset_slice_sha256(parameter_name, payload),
    )


_publication = ResetPublicationReader[
    ModelConfiguration,
    PersistenceContext,
    OptimizerStateAndLedger,
    OptimizerResetMaterialProviderPort,
    AuthenticatedResetSlice,
](
    _RECORDS,
    lambda context: (
        context.configuration.model_configuration,
        context.parameter_plan,
        context.canonical_parameter_plan,
    ),
    lambda current: current.neuron_reset_generation_ledger,
    advance_generation_ledger,
    _selection_reader.selections,
    lambda plan_context, request, selections, provider: material_reader.materialize_slices(
        plan_context,
        request.current_parameter_generation_id,
        lambda: reset_material_request(request, selections),
        (OptimizerResetMaterialProviderPort, provider),
        (_snapshot_tensor_material, AuthenticatedResetSlice),
    ),
)


def authenticate_reset(
    configuration: AdmittedConfiguration,
    parameter_source: OptimizerParameterSource,
    current: object,
    request: object,
    ports: OptimizerResetPorts,
) -> AuthenticatedOptimizerReset:
    """Authenticate request, ledger, material, generation, and event before upload."""

    if type(current) is not OptimizerStateAndLedger:
        _refuse(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optim.reset_state requires an exact state-and-ledger candidate",
        )
    try:
        context = persistence_context(configuration, parameter_source)
        require_compatible_identity(current.optimizer_state.identity, context.identity)
        occupied: set[object] = {
            binding.tensor_view.descriptor.storage_identity
            for binding in context.parameters.bindings
        }
        _validate_persistable_state(
            current.optimizer_state,
            context.inventory,
            context.optimizer,
            context.parameters,
            occupied,
        )
        captured_request = _request_reader.snapshot(request)
        _authenticate_external_authority(context, captured_request, ports.initialization_record)
        authenticated = _publication.authenticate(
            context, current, captured_request, ports.reset_material_provider
        )
        return AuthenticatedOptimizerReset(**authenticated.arguments())
    except OptimizerStateError:
        raise
    except (CanonicalReferenceError, MemoryError, RuntimeError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optim.reset_state could not authenticate the complete reset transaction",
        ) from error


__all__ = [
    "AuthenticatedOptimizerReset",
    "AuthenticatedResetSlice",
    "AuthenticatedResetTensorMaterial",
    "authenticate_reset",
]

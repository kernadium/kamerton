"""Authenticate the complete OPT-AGE-001 reset authority before device admission."""

import hashlib
import hmac
import struct
from functools import partial
from typing import Never

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialProviderPort
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_records import (
    reset_material_request,
)
from kamerton_python_shared.initialization.lineage import authenticate_initialization_record
from kamerton_python_shared.neuron_reset.ledger import ResetLedgerReader
from kamerton_python_shared.optimizer.reset.values import (
    ResetMaterialSnapshot,
    ResetPublicationReader,
    ResetRequestReader,
    require_reset_scope,
)
from kamerton_python_shared.optimizer.state.q8_codebook import (
    SIGNED_CODEBOOK_SHA256,
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_SHA256,
    UNSIGNED_CODEBOOK_WORDS,
)

from kamerton_jax.configuration import ConfigurationRecord, ModelConfiguration, TensorShape

from .errors import OptimizerStateError, OptimizerStateErrorCode
from .persistence import OptimizerStateAndLedger
from .persistence_codec import PersistenceContext, persistence_context
from .persistence_dump import _state_tensor_mapping
from .ports import OptimizerParameterSource
from .reset_ledger import advance_generation_ledger
from .reset_material import material_reader
from .reset_records import (
    _RECORDS,
    AuthenticatedCodebook,
    AuthenticatedOptimizerReset,
    AuthenticatedResetSlice,
    AuthenticatedResetTensorMaterial,
    OptimizerResetPorts,
    OptimizerResetRequest,
    ResetTensorAxis,
)

_request_reader = ResetRequestReader(
    OptimizerResetRequest,
    partial(OptimizerStateError, OptimizerStateErrorCode.INVALID_ARTIFACT),
)
_selection_reader = ResetLedgerReader(
    lambda error: OptimizerStateError(OptimizerStateErrorCode(error.code), str(error))
)


def _refuse(code: OptimizerStateErrorCode, message: str) -> Never:
    raise OptimizerStateError(code, message)


def _authenticate_external_authority(
    context: PersistenceContext,
    request: OptimizerResetRequest,
    ports: OptimizerResetPorts,
) -> None:
    record, lineage_digest = authenticate_initialization_record(
        context.configuration, ports.initialization_record
    )
    expected_seed = record.parameter_seed
    require_reset_scope(
        request,
        (
            lambda: context.configuration_sha256,
            lambda: context.parameters.parameter_generation_id,
            lambda: expected_seed,
        ),
        lambda message: OptimizerStateError(OptimizerStateErrorCode.INVALID_ARTIFACT, message),
    )
    if _request_reader.sha256(
        request.initialization_event_identity_sha256, "initialization lineage"
    ) != (lineage_digest):
        _refuse(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optimizer reset initialization lineage differs from the authenticated record",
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
    return ResetMaterialSnapshot(
        TensorShape,
        AuthenticatedResetTensorMaterial,
        partial(OptimizerStateError, OptimizerStateErrorCode.INVALID_ARTIFACT),
    ).capture(parameter_name, axis, fixed_index, payload)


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
        context.parameter_plan,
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


def _codebook(words: tuple[int, ...], expected_sha256: str) -> AuthenticatedCodebook:
    payload = struct.pack("<256I", *words)
    digest = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(digest, expected_sha256):
        _refuse(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "operative optimizer codebook identity is invalid",
        )
    return AuthenticatedCodebook(payload, digest, TensorShape((256,)))


def _authenticate(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    ports: OptimizerResetPorts,
) -> AuthenticatedOptimizerReset:
    context = persistence_context(configuration, parameter_source)
    _state_tensor_mapping(context, current.optimizer_state)
    captured_request = _request_reader.snapshot(request)
    _authenticate_external_authority(context, captured_request, ports)
    authenticated = _publication.authenticate(
        context, current, captured_request, ports.reset_material_provider
    )
    return AuthenticatedOptimizerReset(
        **authenticated.arguments(),
        signed_codebook=_codebook(SIGNED_CODEBOOK_WORDS, SIGNED_CODEBOOK_SHA256),
        unsigned_codebook=_codebook(UNSIGNED_CODEBOOK_WORDS, UNSIGNED_CODEBOOK_SHA256),
    )


def authenticate_reset(
    configuration: ConfigurationRecord,
    parameter_source: OptimizerParameterSource,
    current: object,
    request: object,
    ports: OptimizerResetPorts,
) -> AuthenticatedOptimizerReset:
    """Authenticate request, state, ledger, material, generation, and event."""

    if type(current) is not OptimizerStateAndLedger:
        _refuse(
            OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH,
            "optim.reset_state requires an exact state-and-ledger candidate",
        )
    if type(request) is not OptimizerResetRequest:
        _refuse(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optim.reset_state requires an exact neuron reset request",
        )
    try:
        return _authenticate(
            configuration,
            parameter_source,
            current,
            request,
            ports,
        )
    except OptimizerStateError:
        raise
    except (CanonicalReferenceError, MemoryError, RuntimeError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_ARTIFACT,
            "optim.reset_state could not authenticate the complete reset transaction",
        ) from error


__all__ = ["authenticate_reset"]

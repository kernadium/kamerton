"""Immutable python_triton optimizer-reset material and publication records."""

from dataclasses import dataclass
from typing import Final, final

from kamerton_canonical.optimizer.ports import OptimizerResetMaterialProviderPort
from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_python_shared.optimizer.program.custody import ResetDeviceOperations
from kamerton_python_shared.optimizer.reset.values import (
    AuthenticatedResetFields,
    ResetPortsFields,
    ResetRecordPolicy,
    ResetRequestFields,
    ResetSliceFields,
    ResetTensorAxis,
    ResetTensorMaterialFields,
    post_generation_projection,
)

from kamerton_triton.configuration import TensorShape

from .errors import OptimizerStateError
from .persistence import OptimizerStateAndLedger
from .persistence_codec import PersistenceContext
from .ports import UploadedStateViewReceipt, UploadStateViewRequest
from .reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
)

# Contract (PROTOCOL-001 neuron_reset_event_output): Triton's documented reset-generation domain
# prefix, in the registered kamerton.<engine>.reset-generation/v1 form.
# Changing it changes every Triton post-reset parameter generation and every Triton event digest.
POST_RESET_GENERATION_DOMAIN: Final = b"kamerton.python_triton.reset-generation/v1\x00"
type OptimizerResetDeviceOperations = ResetDeviceOperations[
    UploadStateViewRequest,
    UploadedStateViewReceipt,
    OptimizerResetProgramRequest,
    ExecutedOptimizerResetProgramReceipt,
]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetRequest(ResetRequestFields):
    """Triton's closed native reset action (PROTOCOL-001 reset_neurons_request_mapping fields)."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetPorts(
    ResetPortsFields[
        InitializationRecord, OptimizerResetMaterialProviderPort, OptimizerResetDeviceOperations
    ]
):
    """Bind exact initialization lineage, reset material, and device operations."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedResetTensorMaterial(ResetTensorMaterialFields[TensorShape]):
    """Retain one fully authenticated host fp32 slice before explicit upload."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedResetSlice(ResetSliceFields[AuthenticatedResetTensorMaterial]):
    """Retain one selected cohort and its complete three-slice reset material."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedOptimizerReset(
    AuthenticatedResetFields[PersistenceContext, OptimizerStateAndLedger, AuthenticatedResetSlice]
):
    """Hold every reset authority and publication record before device work."""


_RECORDS = ResetRecordPolicy(POST_RESET_GENERATION_DOMAIN, OptimizerStateError)
derive_post_generation = _RECORDS.derive_post_generation
build_reset_records = _RECORDS.build_reset_records


__all__ = [
    "POST_RESET_GENERATION_DOMAIN",
    "AuthenticatedOptimizerReset",
    "AuthenticatedResetSlice",
    "AuthenticatedResetTensorMaterial",
    "OptimizerResetDeviceOperations",
    "OptimizerResetRequest",
    "ResetTensorAxis",
    "build_reset_records",
    "derive_post_generation",
    "post_generation_projection",
]

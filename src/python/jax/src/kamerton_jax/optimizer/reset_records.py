"""Immutable python_jax optimizer-reset authority and publication records."""

from dataclasses import dataclass
from typing import final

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

from kamerton_jax.configuration import TensorShape

from .errors import OptimizerStateError
from .persistence import OptimizerStateAndLedger
from .persistence_codec import PersistenceContext
from .ports import UploadedStateViewReceipt, UploadStateViewRequest
from .reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
)

POST_RESET_GENERATION_DOMAIN = b"kamerton.python_jax.reset-generation/v1\x00"
type OptimizerResetDeviceOperations = ResetDeviceOperations[
    UploadStateViewRequest,
    UploadedStateViewReceipt,
    OptimizerResetProgramRequest,
    ExecutedOptimizerResetProgramReceipt,
]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetRequest(ResetRequestFields):
    """Carry the exact closed JAX reset authorities without canonical execution imports."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetPorts(
    ResetPortsFields[
        InitializationRecord, OptimizerResetMaterialProviderPort, OptimizerResetDeviceOperations
    ]
):
    """Bind explicit initialization lineage, reset material, and device operations."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedResetTensorMaterial(ResetTensorMaterialFields[TensorShape]):
    """Retain one fully authenticated host fp32 slice before explicit upload."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedResetSlice(ResetSliceFields[AuthenticatedResetTensorMaterial]):
    """Retain one selected cohort and its complete three-slice material."""


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedCodebook:
    """Retain one complete operative q8 table as authenticated fp32 bytes."""

    payload: bytes
    payload_sha256: str
    shape: TensorShape


@final
@dataclass(frozen=True, slots=True)
class AuthenticatedOptimizerReset(
    AuthenticatedResetFields[PersistenceContext, OptimizerStateAndLedger, AuthenticatedResetSlice]
):
    """Hold every reset authority and publication record before device work."""

    signed_codebook: AuthenticatedCodebook
    unsigned_codebook: AuthenticatedCodebook


_RECORDS = ResetRecordPolicy(POST_RESET_GENERATION_DOMAIN, OptimizerStateError)
derive_post_generation = _RECORDS.derive_post_generation
build_reset_records = _RECORDS.build_reset_records


__all__ = [
    "POST_RESET_GENERATION_DOMAIN",
    "AuthenticatedCodebook",
    "AuthenticatedOptimizerReset",
    "AuthenticatedResetSlice",
    "AuthenticatedResetTensorMaterial",
    "OptimizerResetDeviceOperations",
    "ResetTensorAxis",
    "build_reset_records",
    "derive_post_generation",
    "post_generation_projection",
]

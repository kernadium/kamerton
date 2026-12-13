"""Explicit permission-bound LAYOUT-001 TensorView materialization behavior."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol, cast, final, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .errors import DataTypeError
from .numpy_tensor_view import NumPyTensorView, admit_numpy_tensor_view
from .tensor_view import (
    ElementDType,
    StorageIdentity,
    TensorView,
    TensorViewClass,
    canonical_row_major_strides,
    checked_byte_count,
)

_UINT64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_SHA256_LENGTH: Final = 64


class MaterializationReason(StrEnum):
    """The three closed LAYOUT-001 reasons for an explicit pre-operator copy."""

    DIRECT_KERNEL_REQUIRES_CONTIGUOUS_ROW_MAJOR = "direct_kernel_requires_contiguous_row_major"
    DIRECT_KERNEL_REQUIRES_AXIS_PERMUTATION = "direct_kernel_requires_axis_permutation"
    DIRECT_KERNEL_REJECTS_POSITIVE_STEP_STRIDING = "direct_kernel_rejects_positive_step_striding"


def _require_token(value: object, role: str) -> str:
    if (
        type(value) is not str
        or not value
        or any(character.isspace() or not character.isprintable() for character in value)
    ):
        raise DataTypeError(f"{role} must be a nonempty printable token")
    return value


def _require_u64(value: object, role: str) -> int:
    if type(value) is not int or not 0 <= value <= _UINT64_MAXIMUM:
        raise DataTypeError(f"{role} must be an unsigned 64-bit integer")
    return value


def _require_sha256(value: object, role: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DataTypeError(f"{role} must be an exact lowercase SHA-256 digest")
    return value


def _validate_optional_sha256(value: object, role: str) -> None:
    if value is not None:
        _require_sha256(value, role)


def _element_byte_width(element_dtype: ElementDType) -> int:
    match element_dtype:
        case ElementDType.BINARY16 | ElementDType.BFLOAT16:
            return 2
        case ElementDType.BINARY32 | ElementDType.UNSIGNED32:
            return 4
        case ElementDType.BINARY64:
            return 8


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TensorMaterializationRequest:
    """Carry one explicit copy request plus its opaque PROTOCOL-owned permission value."""

    materialization_id: str
    sequence: int
    request_identity: str
    operator_id: str
    input_role: str
    reason_id: MaterializationReason
    permission_value: bytes
    requested_layout_class: TensorViewClass
    phase_identity: str

    def __post_init__(self) -> None:
        _require_token(self.materialization_id, "materialization_id")
        _require_u64(self.sequence, "materialization sequence")
        _require_token(self.request_identity, "request_identity")
        _require_token(self.operator_id, "operator_id")
        _require_token(self.input_role, "input_role")
        if type(self.reason_id) is not MaterializationReason:
            raise DataTypeError("reason_id must be an exact LAYOUT-001 materialization reason")
        if type(self.requested_layout_class) is not TensorViewClass:
            raise DataTypeError("requested_layout_class must be an exact TensorViewClass")
        if type(self.permission_value) is not bytes or not self.permission_value:
            raise DataTypeError("materialization permission must be nonempty immutable bytes")
        _require_token(self.phase_identity, "phase_identity")


@runtime_checkable
class MaterializationPermissionAuthority(Protocol):
    """Authenticate the complete frozen request without selecting its permission enumeration."""

    def authenticate_materialization_permission(
        self, request: TensorMaterializationRequest
    ) -> str | None:
        """Return the authenticated request-field binding, or ``None`` to deny."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorMaterializationRecordFields:
    """Carry immutable record fields for the canonical-digest owner, excluding its digest."""

    materialization_id: str
    sequence: int
    operator_id: str
    input_role: str
    reason_id: MaterializationReason
    permission_binding: str
    source_descriptor: TensorView
    source_storage_identity: StorageIdentity
    destination_descriptor: TensorView
    destination_storage_identity: StorageIdentity
    requested_layout_class: TensorViewClass
    resolved_layout_class: TensorViewClass
    bytes_copied: int
    source_digest: str | None
    destination_digest: str | None
    phase_identity: str

    def __post_init__(self) -> None:
        _require_token(self.materialization_id, "materialization_id")
        _require_u64(self.sequence, "materialization sequence")
        _require_token(self.operator_id, "operator_id")
        _require_token(self.input_role, "input_role")
        if type(self.reason_id) is not MaterializationReason:
            raise DataTypeError("reason_id must be an exact LAYOUT-001 materialization reason")
        _require_token(self.permission_binding, "permission_binding")
        self._validate_descriptors()
        self._validate_layout_contract()
        self._validate_copy_evidence()
        _require_token(self.phase_identity, "phase_identity")

    def _validate_descriptors(self) -> None:
        if (
            type(self.source_descriptor) is not TensorView
            or type(self.destination_descriptor) is not TensorView
        ):
            raise DataTypeError("materialization descriptors must be exact TensorView values")
        if (
            type(self.source_storage_identity) is not StorageIdentity
            or type(self.destination_storage_identity) is not StorageIdentity
        ):
            raise DataTypeError("materialization storage identities must be exact values")
        if self.source_storage_identity != self.source_descriptor.storage_identity:
            raise DataTypeError("source storage identity must match the source descriptor")
        if self.destination_storage_identity != self.destination_descriptor.storage_identity:
            raise DataTypeError(
                "destination storage identity must match the destination descriptor"
            )
        if self.source_descriptor.shape != self.destination_descriptor.shape:
            raise DataTypeError("materialized destination must preserve the source logical shape")
        if self.source_descriptor.element_dtype is not self.destination_descriptor.element_dtype:
            raise DataTypeError("materialized destination must preserve the source element dtype")
        if self.source_storage_identity == self.destination_storage_identity:
            raise DataTypeError("materialized destination must use distinct fresh storage")

    def _validate_layout_contract(self) -> None:
        if (
            type(self.requested_layout_class) is not TensorViewClass
            or type(self.resolved_layout_class) is not TensorViewClass
        ):
            raise DataTypeError("materialization classes must be exact TensorViewClass values")
        canonical_class = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        if self.requested_layout_class is not canonical_class:
            raise DataTypeError("requested layout class must be canonical row-major")
        destination = self.destination_descriptor
        identity_axes = tuple(range(destination.shape.rank))
        if (
            destination.storage_offset_elements != 0
            or destination.axis_order != identity_axes
            or not destination.transform.is_identity
            or destination.strides_elements != canonical_row_major_strides(destination.shape)
        ):
            raise DataTypeError(
                "materialized destination must be zero-offset identity-transform canonical "
                "row-major"
            )
        if self.resolved_layout_class is not self.requested_layout_class:
            raise DataTypeError("resolved layout class must equal the requested layout class")
        if self.resolved_layout_class is not self.destination_descriptor.view_class:
            raise DataTypeError("resolved layout class must match the destination descriptor")

    def _validate_copy_evidence(self) -> None:
        _require_u64(self.bytes_copied, "bytes_copied")
        expected_byte_count = checked_byte_count(
            self.destination_descriptor.shape.checked_element_count,
            _element_byte_width(self.destination_descriptor.element_dtype),
        )
        if self.bytes_copied != expected_byte_count:
            raise DataTypeError("bytes_copied must equal element count times element dtype width")
        _validate_optional_sha256(self.source_digest, "source_digest")
        _validate_optional_sha256(self.destination_digest, "destination_digest")


@runtime_checkable
class MaterializationRecordDigestAuthority(Protocol):
    """Bind record fields using canonical bytes selected by their owning codec."""

    def digest_materialization_record(
        self, record_fields: TensorMaterializationRecordFields
    ) -> str:
        """Return the lowercase SHA-256 of the authority-owned canonical rendering."""


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class TensorMaterializationRecord(TensorMaterializationRecordFields):
    """Report every exact LAYOUT-001 materialization field in normative order."""

    record_digest: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_sha256(self.record_digest, "record_digest")


@final
@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class MaterializedTensorView:
    """Return the fresh admitted destination and its complete copy record."""

    destination: NumPyTensorView
    record: TensorMaterializationRecord

    def __post_init__(self) -> None:
        if type(self.destination) is not NumPyTensorView:
            raise DataTypeError("materialized destination must be an exact NumPyTensorView")
        if type(self.record) is not TensorMaterializationRecord:
            raise DataTypeError("materialization record must be an exact complete record")
        if self.record.destination_descriptor != self.destination.descriptor:
            raise DataTypeError("materialization record destination descriptor does not match")
        if self.record.destination_storage_identity != self.destination.descriptor.storage_identity:
            raise DataTypeError(
                "materialization record destination storage identity does not match"
            )
        if self.record.resolved_layout_class is not self.destination.layout_class:
            raise DataTypeError("materialization record resolved layout class does not match")
        if self.record.bytes_copied != self.destination.borrowed_values.nbytes:
            raise DataTypeError("materialization record byte count does not match the destination")


def _authenticate_permission(
    request: TensorMaterializationRequest, permission_authority: object
) -> str:
    if not isinstance(permission_authority, MaterializationPermissionAuthority):
        raise DataTypeError("materialization permission authority is missing or unsupported")
    permission_binding = permission_authority.authenticate_materialization_permission(request)
    if permission_binding is None:
        raise DataTypeError("materialization permission is unknown, unauthenticated, or denied")
    return _require_token(permission_binding, "permission_binding")


def _copy_to_canonical_destination(
    source: NumPyTensorView,
) -> tuple[NumPyTensorView, int]:
    try:
        destination_values = np.array(
            source.borrowed_values,
            dtype=source.borrowed_values.dtype,
            copy=True,
            order="C",
        )
    except (MemoryError, ValueError) as error:
        raise DataTypeError("materialization destination allocation or copy failed") from error
    destination = admit_numpy_tensor_view(
        cast(NDArray[np.generic], destination_values), source.descriptor.element_dtype
    )
    if destination.layout_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        raise DataTypeError("materialized destination did not resolve to canonical row-major")
    if np.shares_memory(source.borrowed_values, destination.borrowed_values):
        raise DataTypeError("materialized destination aliases source storage")
    if destination.descriptor.storage_identity == source.descriptor.storage_identity:
        raise DataTypeError("materialized destination reused source storage identity")
    bytes_copied = checked_byte_count(
        destination.descriptor.shape.checked_element_count, destination_values.itemsize
    )
    return destination, bytes_copied


def _materialization_record_fields(
    *,
    source: NumPyTensorView,
    destination: NumPyTensorView,
    request: TensorMaterializationRequest,
    permission_binding: str,
    bytes_copied: int,
) -> TensorMaterializationRecordFields:
    return TensorMaterializationRecordFields(
        materialization_id=request.materialization_id,
        sequence=request.sequence,
        operator_id=request.operator_id,
        input_role=request.input_role,
        reason_id=request.reason_id,
        permission_binding=permission_binding,
        source_descriptor=source.descriptor,
        source_storage_identity=source.descriptor.storage_identity,
        destination_descriptor=destination.descriptor,
        destination_storage_identity=destination.descriptor.storage_identity,
        requested_layout_class=request.requested_layout_class,
        resolved_layout_class=destination.layout_class,
        bytes_copied=bytes_copied,
        source_digest=None,
        destination_digest=None,
        phase_identity=request.phase_identity,
    )


def _complete_materialization_record(
    record_fields: TensorMaterializationRecordFields,
    digest_authority: MaterializationRecordDigestAuthority,
) -> TensorMaterializationRecord:
    record_digest = _require_sha256(
        digest_authority.digest_materialization_record(record_fields),
        "materialization record digest authority result",
    )
    return TensorMaterializationRecord(
        materialization_id=record_fields.materialization_id,
        sequence=record_fields.sequence,
        operator_id=record_fields.operator_id,
        input_role=record_fields.input_role,
        reason_id=record_fields.reason_id,
        permission_binding=record_fields.permission_binding,
        source_descriptor=record_fields.source_descriptor,
        source_storage_identity=record_fields.source_storage_identity,
        destination_descriptor=record_fields.destination_descriptor,
        destination_storage_identity=record_fields.destination_storage_identity,
        requested_layout_class=record_fields.requested_layout_class,
        resolved_layout_class=record_fields.resolved_layout_class,
        bytes_copied=record_fields.bytes_copied,
        source_digest=record_fields.source_digest,
        destination_digest=record_fields.destination_digest,
        phase_identity=record_fields.phase_identity,
        record_digest=record_digest,
    )


def materialize_tensor_view(
    source: NumPyTensorView,
    request: TensorMaterializationRequest,
    permission_authority: object,
    record_digest_authority: object,
) -> MaterializedTensorView:
    """Perform one permission-controlled copy without performing dtype conversion."""

    if type(source) is not NumPyTensorView:
        raise DataTypeError("source must be an exact admitted NumPyTensorView")
    if type(request) is not TensorMaterializationRequest:
        raise DataTypeError("request must be an exact TensorMaterializationRequest")
    if request.requested_layout_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        raise DataTypeError("materialize_tensor_view supports only canonical row-major output")
    if not isinstance(record_digest_authority, MaterializationRecordDigestAuthority):
        raise DataTypeError("materialization record digest authority is missing or unsupported")
    checked_permission_binding = _authenticate_permission(request, permission_authority)
    destination, bytes_copied = _copy_to_canonical_destination(source)
    record_fields = _materialization_record_fields(
        source=source,
        destination=destination,
        request=request,
        permission_binding=checked_permission_binding,
        bytes_copied=bytes_copied,
    )
    record = _complete_materialization_record(
        record_fields,
        record_digest_authority,
    )
    return MaterializedTensorView(destination=destination, record=record)

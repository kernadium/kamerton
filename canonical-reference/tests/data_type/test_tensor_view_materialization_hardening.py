"""Adversarial evidence for complete TensorView materialization records."""

import inspect
from collections.abc import Callable
from dataclasses import replace
from typing import NoReturn, cast

import numpy as np
import pytest

from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    MaterializationReason,
    MaterializedTensorView,
    NumPyTensorView,
    TensorMaterializationRecord,
    TensorMaterializationRecordFields,
    TensorMaterializationRequest,
    TensorViewClass,
    admit_numpy_tensor_view,
    materialize_tensor_view,
)

_PERMISSION_VALUE = b'"permit-layout-copy"'
_RECORD_DIGEST = "a" * 64


class _ForeignBytes(bytes):
    pass


class _ForeignInteger(int):
    pass


class _ForeignString(str):
    pass


class _PermissionAuthority:
    def authenticate_materialization_permission(
        self, request: TensorMaterializationRequest
    ) -> str | None:
        if request.permission_value == _PERMISSION_VALUE:
            return f"{request.request_identity}:materialization-permitted"
        return None


class _RecordDigestAuthority:
    def digest_materialization_record(
        self, record_fields: TensorMaterializationRecordFields
    ) -> str:
        del record_fields
        return _RECORD_DIGEST


class _InvalidRecordDigestAuthority:
    def __init__(self, digest: object) -> None:
        self._digest = digest

    def digest_materialization_record(
        self, record_fields: TensorMaterializationRecordFields
    ) -> str:
        del record_fields
        return cast(str, self._digest)


class _ForeignPermissionBindingAuthority:
    def authenticate_materialization_permission(
        self, request: TensorMaterializationRequest
    ) -> str | None:
        del request
        return _ForeignString("request:layout-test:materialization-permitted")


def _request() -> TensorMaterializationRequest:
    return TensorMaterializationRequest(
        materialization_id="materialization:0001",
        sequence=7,
        request_identity="request:layout-test",
        operator_id="matrix_multiplication",
        input_role="left",
        reason_id=MaterializationReason.DIRECT_KERNEL_REQUIRES_CONTIGUOUS_ROW_MAJOR,
        permission_value=_PERMISSION_VALUE,
        requested_layout_class=TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        phase_identity="phase:forward",
    )


def _materialized_source_and_result() -> tuple[NumPyTensorView, MaterializedTensorView]:
    allocation = np.arange(24, dtype=np.float32).reshape(4, 6)
    source = admit_numpy_tensor_view(allocation[::2, ::2], ElementDType.BINARY32)
    result = materialize_tensor_view(
        source,
        _request(),
        _PermissionAuthority(),
        _RecordDigestAuthority(),
    )
    return source, result


class WhenMaterializationBoundaryRecordsAreConstructed:
    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda request: replace(request, sequence=_ForeignInteger(request.sequence)),
                "unsigned 64-bit",
                id="integer-subclass",
            ),
            pytest.param(
                lambda request: replace(
                    request,
                    materialization_id=_ForeignString(request.materialization_id),
                ),
                "printable token",
                id="string-subclass",
            ),
            pytest.param(
                lambda request: replace(
                    request,
                    permission_value=_ForeignBytes(request.permission_value),
                ),
                "immutable bytes",
                id="bytes-subclass",
            ),
        ),
    )
    def should_refuse_primitive_subclasses_at_the_authenticated_request_boundary(
        self,
        mutate: Callable[[TensorMaterializationRequest], TensorMaterializationRequest],
        message: str,
    ) -> None:
        # Given: one valid request with one primitive replaced by a subclass

        # When: the authenticated request is reconstructed
        # Then: overridden primitive behavior is refused
        with pytest.raises(DataTypeError, match=message):
            mutate(_request())

    def should_require_keywords_for_every_multi_field_boundary_record(self) -> None:
        # Given: every multi-field record in the materialization behavior
        boundary_types = (
            TensorMaterializationRequest,
            TensorMaterializationRecordFields,
            TensorMaterializationRecord,
            MaterializedTensorView,
        )

        # When: a caller attempts to bind each record by position
        # Then: every constructor requires explicit field names
        for boundary_type in boundary_types:
            signature = inspect.signature(boundary_type)
            assert all(
                parameter.kind is inspect.Parameter.KEYWORD_ONLY
                for parameter in signature.parameters.values()
            )
            with pytest.raises(TypeError):
                signature.bind(*(object() for _ in signature.parameters))


class WhenMaterializationEvidenceIsValidated:
    def should_refuse_forged_result_types(self) -> None:
        # Given: one complete result and a non-boundary object for each field
        _, result = _materialized_source_and_result()

        # When: either exact result type is forged
        # Then: the wrapper refuses it
        with pytest.raises(DataTypeError, match="exact NumPyTensorView"):
            MaterializedTensorView(
                destination=cast(NumPyTensorView, object()), record=result.record
            )
        with pytest.raises(DataTypeError, match="exact complete record"):
            MaterializedTensorView(
                destination=result.destination,
                record=cast(TensorMaterializationRecord, object()),
            )

    def should_refuse_a_result_whose_record_names_another_destination(self) -> None:
        # Given: another valid destination and a separately valid record naming it
        _, result = _materialized_source_and_result()
        other_destination = admit_numpy_tensor_view(
            np.arange(6, dtype=np.float32).reshape(2, 3), ElementDType.BINARY32
        )
        other_record = replace(
            result.record,
            destination_descriptor=other_destination.descriptor,
            destination_storage_identity=other_destination.descriptor.storage_identity,
        )

        # When: the foreign record is paired with the first destination
        # Then: the descriptor join fails
        with pytest.raises(DataTypeError, match="destination descriptor does not match"):
            MaterializedTensorView(destination=result.destination, record=other_record)

    def should_refuse_a_result_whose_record_forges_destination_storage_identity(self) -> None:
        # Given: an otherwise complete record whose duplicated destination identity is forged
        source, result = _materialized_source_and_result()
        forged_record = replace(result.record)
        object.__setattr__(
            forged_record,
            "destination_storage_identity",
            source.descriptor.storage_identity,
        )

        # When: result publication receives the forged record
        # Then: it rechecks and refuses the descriptor identity join
        with pytest.raises(DataTypeError, match="storage identity does not match"):
            MaterializedTensorView(destination=result.destination, record=forged_record)

    def should_refuse_a_forged_byte_count(self) -> None:
        # Given: one complete materialization record
        _, result = _materialized_source_and_result()

        # When: the record byte count drifts by one
        # Then: it is refused against element-count times dtype width
        with pytest.raises(DataTypeError, match="element count times element dtype width"):
            replace(result.record, bytes_copied=result.record.bytes_copied + 1)

    def should_refuse_reused_destination_storage(self) -> None:
        # Given: a destination descriptor claiming the source storage identity
        source, result = _materialized_source_and_result()
        reused_descriptor = replace(
            result.record.destination_descriptor,
            storage_identity=source.descriptor.storage_identity,
        )

        # When: duplicate record fields consistently name reused storage
        # Then: their internal agreement cannot bypass freshness
        with pytest.raises(DataTypeError, match="distinct fresh storage"):
            replace(
                result.record,
                destination_descriptor=reused_descriptor,
                destination_storage_identity=source.descriptor.storage_identity,
            )

    @pytest.mark.parametrize(
        ("element_dtype", "shape", "message"),
        (
            pytest.param(ElementDType.BINARY32, (3, 2), "logical shape", id="shape-drift"),
            pytest.param(ElementDType.UNSIGNED32, (2, 3), "element dtype", id="dtype-drift"),
        ),
    )
    def should_refuse_shape_or_dtype_drift(
        self,
        element_dtype: ElementDType,
        shape: tuple[int, int],
        message: str,
    ) -> None:
        # Given: fresh canonical storage with one semantic field drifted
        _, result = _materialized_source_and_result()
        native_dtype = np.float32 if element_dtype is ElementDType.BINARY32 else np.uint32
        drifted = admit_numpy_tensor_view(
            np.arange(6, dtype=native_dtype).reshape(shape), element_dtype
        )

        # When: the drifted destination is joined into the record
        # Then: materialization cannot change logical shape or dtype
        with pytest.raises(DataTypeError, match=message):
            replace(
                result.record,
                destination_descriptor=drifted.descriptor,
                destination_storage_identity=drifted.descriptor.storage_identity,
            )

    def should_refuse_a_noncanonical_destination(self) -> None:
        # Given: the right shape and dtype carried by a transposed fresh allocation
        _, result = _materialized_source_and_result()
        transposed = admit_numpy_tensor_view(
            np.arange(6, dtype=np.float32).reshape(3, 2).transpose(),
            ElementDType.BINARY32,
        )

        # When: the transposed destination is joined into the record
        # Then: canonical zero-offset row-major identity layout remains mandatory
        with pytest.raises(DataTypeError, match="canonical row-major"):
            replace(
                result.record,
                destination_descriptor=transposed.descriptor,
                destination_storage_identity=transposed.descriptor.storage_identity,
            )

    @pytest.mark.parametrize(
        ("requested", "resolved", "message"),
        (
            pytest.param(
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                "requested layout class",
                id="noncanonical-request",
            ),
            pytest.param(
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                TensorViewClass.OFFSET_CONTIGUOUS,
                "equal the requested",
                id="resolved-mismatch",
            ),
        ),
    )
    def should_refuse_requested_and_resolved_layout_inconsistency(
        self,
        requested: TensorViewClass,
        resolved: TensorViewClass,
        message: str,
    ) -> None:
        # Given: a record with inconsistent requested or resolved layout identity
        _, result = _materialized_source_and_result()

        # When: the inconsistent layout identities are joined into the record
        # Then: no request/result substitution is admitted
        with pytest.raises(DataTypeError, match=message):
            replace(
                result.record,
                requested_layout_class=requested,
                resolved_layout_class=resolved,
            )

    def should_allow_exact_optional_persisted_digests(self) -> None:
        # Given: a live record and exact persisted-object digest identities
        _, result = _materialized_source_and_result()

        # When: both optional digest slots are populated
        persisted = replace(result.record, source_digest="b" * 64, destination_digest="c" * 64)

        # Then: exact lowercase SHA-256 values are retained
        assert persisted.source_digest == "b" * 64
        assert persisted.destination_digest == "c" * 64

    @pytest.mark.parametrize(
        "digest",
        (
            pytest.param("A" * 64, id="uppercase"),
            pytest.param("a" * 63, id="short"),
            pytest.param(_ForeignString("a" * 64), id="string-subclass"),
            pytest.param(cast(str, b"a" * 64), id="bytes"),
        ),
    )
    def should_refuse_a_malformed_optional_persisted_digest(self, digest: str) -> None:
        # Given: one inexact digest and a valid live materialization record
        _, result = _materialized_source_and_result()

        # When: the digest enters an optional persisted-digest slot
        # Then: the complete record refuses before publication
        with pytest.raises(DataTypeError, match="exact lowercase SHA-256"):
            replace(result.record, source_digest=digest)

    @pytest.mark.parametrize(
        "digest",
        (
            pytest.param("A" * 64, id="uppercase"),
            pytest.param(_ForeignString("a" * 64), id="string-subclass"),
            pytest.param(cast(str, 7), id="non-string"),
        ),
    )
    def should_refuse_an_inexact_digest_authority_return(self, digest: str) -> None:
        # Given: a digest authority returning a malformed value after a lawful copy
        source = admit_numpy_tensor_view(np.arange(6, dtype=np.float32), ElementDType.BINARY32)

        # When: materialization receives the malformed authority return
        # Then: it becomes a typed refusal, never malformed evidence
        with pytest.raises(DataTypeError, match="authority result"):
            materialize_tensor_view(
                source,
                _request(),
                _PermissionAuthority(),
                _InvalidRecordDigestAuthority(digest),
            )

    def should_refuse_a_primitive_subclass_permission_binding(self) -> None:
        # Given: permission authentication that returns a string subclass
        source = admit_numpy_tensor_view(np.arange(6, dtype=np.float32), ElementDType.BINARY32)

        # When: materialization authenticates the permission binding
        # Then: exact built-in string validation refuses it
        with pytest.raises(DataTypeError, match="permission_binding"):
            materialize_tensor_view(
                source,
                _request(),
                _ForeignPermissionBindingAuthority(),
                _RecordDigestAuthority(),
            )


class WhenMaterializationAllocationOrCopyFails:
    @pytest.mark.parametrize(
        "copy_error",
        (
            pytest.param(MemoryError("allocation unavailable"), id="memory-error"),
            pytest.param(ValueError("copy rejected"), id="numpy-value-error"),
        ),
    )
    def should_wrap_only_expected_failures_after_permission_and_preserve_the_cause(
        self, copy_error: Exception, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a permitted request whose NumPy allocation or copy fails predictably
        source = admit_numpy_tensor_view(np.arange(6, dtype=np.float32), ElementDType.BINARY32)

        def failed_copy(*_args: object, **_kwargs: object) -> NoReturn:
            raise copy_error

        monkeypatch.setattr(np, "array", failed_copy)

        # When: materialization reaches its post-permission copy
        # Then: the typed refusal retains the exact native cause
        with pytest.raises(DataTypeError, match="allocation or copy failed") as captured:
            materialize_tensor_view(
                source,
                _request(),
                _PermissionAuthority(),
                _RecordDigestAuthority(),
            )
        assert captured.value.__cause__ is copy_error

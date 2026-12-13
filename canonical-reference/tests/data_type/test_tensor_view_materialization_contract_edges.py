"""Remaining exact-type and post-copy controls for TensorView materialization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    MaterializationReason,
    MaterializedTensorView,
    NumPyTensorView,
    StorageIdentity,
    TensorMaterializationRecord,
    TensorMaterializationRecordFields,
    TensorMaterializationRequest,
    TensorView,
    TensorViewClass,
    admit_numpy_tensor_view,
    materialize_tensor_view,
)
from kamerton_canonical.data_type import tensor_view_materialization as materialization_core

_PERMISSION_VALUE = b'"permit-layout-copy"'
_RECORD_DIGEST = "a" * 64


class _PermissionAuthority:
    def authenticate_materialization_permission(self, request: TensorMaterializationRequest) -> str:
        return f"{request.request_identity}:materialization-permitted"


class _RecordDigestAuthority:
    def digest_materialization_record(
        self, _record_fields: TensorMaterializationRecordFields
    ) -> str:
        return _RECORD_DIGEST


def _request() -> TensorMaterializationRequest:
    return TensorMaterializationRequest(
        materialization_id="materialization:edge",
        sequence=1,
        request_identity="request:edge",
        operator_id="matrix_multiplication",
        input_role="left",
        reason_id=MaterializationReason.DIRECT_KERNEL_REQUIRES_CONTIGUOUS_ROW_MAJOR,
        permission_value=_PERMISSION_VALUE,
        requested_layout_class=TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        phase_identity="phase:forward",
    )


def _source_and_result() -> tuple[NumPyTensorView, MaterializedTensorView]:
    source = admit_numpy_tensor_view(
        np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2],
        ElementDType.BINARY32,
    )
    return source, materialize_tensor_view(
        source,
        _request(),
        _PermissionAuthority(),
        _RecordDigestAuthority(),
    )


class WhenMaterializationRecordsReceiveForeignNominalValues:
    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda request: replace(request, reason_id=cast(MaterializationReason, "foreign")),
                "exact LAYOUT-001",
                id="request-reason",
            ),
            pytest.param(
                lambda request: replace(
                    request, requested_layout_class=cast(TensorViewClass, "foreign")
                ),
                "exact TensorViewClass",
                id="request-layout-class",
            ),
        ),
    )
    def should_refuse_a_foreign_request_enumeration(
        self,
        mutate: Callable[[TensorMaterializationRequest], TensorMaterializationRequest],
        message: str,
    ) -> None:
        # Given: a valid request with one closed enumeration replaced by a plain string
        # When: the immutable request is reconstructed
        # Then: exact nominal identity is required
        with pytest.raises(DataTypeError, match=message):
            mutate(_request())

    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda record: replace(record, reason_id=cast(MaterializationReason, "foreign")),
                "exact LAYOUT-001",
                id="record-reason",
            ),
            pytest.param(
                lambda record: replace(record, source_descriptor=cast(TensorView, object())),
                "descriptors must be exact",
                id="source-descriptor",
            ),
            pytest.param(
                lambda record: replace(record, destination_descriptor=cast(TensorView, object())),
                "descriptors must be exact",
                id="destination-descriptor",
            ),
            pytest.param(
                lambda record: replace(
                    record, source_storage_identity=cast(StorageIdentity, object())
                ),
                "storage identities must be exact",
                id="source-storage-identity-type",
            ),
            pytest.param(
                lambda record: replace(
                    record, destination_storage_identity=cast(StorageIdentity, object())
                ),
                "storage identities must be exact",
                id="destination-storage-identity-type",
            ),
            pytest.param(
                lambda record: replace(
                    record,
                    source_storage_identity=StorageIdentity("allocation:foreign-source"),
                ),
                "source storage identity must match",
                id="source-storage-identity-value",
            ),
            pytest.param(
                lambda record: replace(
                    record, requested_layout_class=cast(TensorViewClass, "foreign")
                ),
                "classes must be exact",
                id="requested-layout-class-type",
            ),
            pytest.param(
                lambda record: replace(
                    record, resolved_layout_class=cast(TensorViewClass, "foreign")
                ),
                "classes must be exact",
                id="resolved-layout-class-type",
            ),
            pytest.param(
                lambda record: replace(
                    record,
                    resolved_layout_class=TensorViewClass.STRIDED_NONCONTIGUOUS,
                ),
                "equal the requested",
                id="resolved-request-disagreement",
            ),
        ),
    )
    def should_refuse_a_foreign_record_field(
        self,
        mutate: Callable[[TensorMaterializationRecord], TensorMaterializationRecord],
        message: str,
    ) -> None:
        # Given: one valid record and a single nominal or duplicated-identity mutation
        _, result = _source_and_result()

        # When: complete record validation rejoins its redundant fields
        # Then: the mutation refuses before publication
        with pytest.raises(DataTypeError, match=message):
            mutate(result.record)

    @pytest.mark.parametrize(
        ("element_dtype", "expected_width"),
        (
            pytest.param(ElementDType.BINARY16, 2, id="binary16"),
            pytest.param(ElementDType.BFLOAT16, 2, id="bfloat16"),
            pytest.param(ElementDType.BINARY32, 4, id="binary32"),
            pytest.param(ElementDType.UNSIGNED32, 4, id="unsigned32"),
            pytest.param(ElementDType.BINARY64, 8, id="binary64"),
        ),
    )
    def should_resolve_each_closed_element_width(
        self, element_dtype: ElementDType, expected_width: int
    ) -> None:
        # Given: one closed tensor element dtype
        # When: materialization copy accounting resolves its storage width
        width = materialization_core._element_byte_width(element_dtype)
        # Then: the width matches the wire/numerics contract
        assert width == expected_width


class WhenACompletedMaterializationResultIsReauthenticated:
    @pytest.mark.parametrize(
        ("field", "message"),
        (
            pytest.param(
                "resolved_layout_class",
                "resolved layout class does not match",
                id="resolved-layout",
            ),
            pytest.param("bytes_copied", "byte count does not match", id="byte-count"),
        ),
    )
    def should_refuse_a_postconstruction_record_forgery(self, field: str, message: str) -> None:
        # Given: a valid record forged only after its own constructor completed
        _, result = _source_and_result()
        forged = replace(result.record)
        if field == "resolved_layout_class":
            object.__setattr__(
                forged,
                field,
                TensorViewClass.STRIDED_NONCONTIGUOUS,
            )
        else:
            object.__setattr__(forged, field, forged.bytes_copied + 1)

        # When: the outer completed result authenticates duplicated record fields
        # Then: the forged value cannot escape
        with pytest.raises(DataTypeError, match=message):
            MaterializedTensorView(destination=result.destination, record=forged)


class WhenMaterializationCopyPostconditionsAreBroken:
    def should_refuse_a_noncanonical_destination_returned_by_admission(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a permitted copy whose mutated admission returns a transposed view
        source, _ = _source_and_result()
        transposed = admit_numpy_tensor_view(
            np.arange(6, dtype=np.float32).reshape(2, 3).transpose(),
            ElementDType.BINARY32,
        )
        monkeypatch.setattr(
            materialization_core,
            "admit_numpy_tensor_view",
            lambda _values, _dtype: transposed,
        )

        # When: post-copy layout validation runs
        # Then: a noncanonical result is refused
        with pytest.raises(DataTypeError, match="did not resolve to canonical"):
            materialization_core._copy_to_canonical_destination(source)

    def should_refuse_a_destination_that_aliases_source_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a canonical source and a mutated copy primitive returning the source projection
        source = admit_numpy_tensor_view(
            np.arange(6, dtype=np.float32).reshape(2, 3), ElementDType.BINARY32
        )
        monkeypatch.setattr(np, "array", lambda *_args, **_kwargs: source.borrowed_values)

        # When: post-copy alias validation runs
        # Then: shared storage refuses
        with pytest.raises(DataTypeError, match="aliases source storage"):
            materialization_core._copy_to_canonical_destination(source)

    def should_refuse_a_fresh_array_with_reused_storage_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: fresh bytes whose forged admitted descriptor reuses the source identity
        source = admit_numpy_tensor_view(
            np.arange(6, dtype=np.float32).reshape(2, 3), ElementDType.BINARY32
        )
        fresh_values = np.array(source.borrowed_values, copy=True, order="C")
        fresh = admit_numpy_tensor_view(fresh_values, ElementDType.BINARY32)
        forged = object.__new__(NumPyTensorView)
        object.__setattr__(
            forged,
            "descriptor",
            replace(
                fresh.descriptor,
                storage_identity=source.descriptor.storage_identity,
            ),
        )
        object.__setattr__(forged, "layout_class", fresh.layout_class)
        object.__setattr__(forged, "_borrowed_values", fresh.borrowed_values)
        object.__setattr__(forged, "_storage_owner", fresh_values)
        monkeypatch.setattr(
            materialization_core,
            "admit_numpy_tensor_view",
            lambda _values, _dtype: forged,
        )
        monkeypatch.setattr(np, "shares_memory", lambda _left, _right: False)

        # When: post-copy storage-identity validation runs
        # Then: identity reuse refuses independently of native alias detection
        with pytest.raises(DataTypeError, match="reused source storage identity"):
            materialization_core._copy_to_canonical_destination(source)


class WhenMaterializationEntryTypesAreForged:
    @pytest.mark.parametrize(
        ("foreign_boundary", "message"),
        (
            pytest.param("source", "source must be an exact", id="foreign-source"),
            pytest.param("request", "request must be an exact", id="foreign-request"),
        ),
    )
    def should_refuse_a_foreign_entry_type_before_authority_calls(
        self, foreign_boundary: str, message: str
    ) -> None:
        # Given: an exact-looking foreign object at one public typed boundary
        source, _ = _source_and_result()
        source_value = cast(NumPyTensorView, object()) if foreign_boundary == "source" else source
        request_value = (
            cast(TensorMaterializationRequest, object())
            if foreign_boundary == "request"
            else _request()
        )

        # When: materialization admission checks the source and request
        # Then: the nominal substitution refuses
        with pytest.raises(DataTypeError, match=message):
            materialize_tensor_view(
                source_value,
                request_value,
                _PermissionAuthority(),
                _RecordDigestAuthority(),
            )

    def should_refuse_a_forged_noncanonical_request_before_copy(self) -> None:
        # Given: a request forged after construction to name a noncanonical output class
        source, _ = _source_and_result()
        request = _request()
        object.__setattr__(
            request,
            "requested_layout_class",
            TensorViewClass.STRIDED_NONCONTIGUOUS,
        )

        # When: public materialization rechecks the supported output class
        # Then: it refuses before allocation
        with pytest.raises(DataTypeError, match="supports only canonical"):
            materialize_tensor_view(
                source,
                request,
                _PermissionAuthority(),
                _RecordDigestAuthority(),
            )

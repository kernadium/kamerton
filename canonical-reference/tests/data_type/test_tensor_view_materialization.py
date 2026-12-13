"""Explicit LAYOUT-001 TensorView materialization and evidence-port tests."""

import inspect
from dataclasses import replace
from typing import NoReturn, cast

import numpy as np
import pytest

from kamerton_canonical.data_type import (
    DataTypeError,
    ElementDType,
    MaterializationReason,
    TensorMaterializationRecordFields,
    TensorMaterializationRequest,
    TensorViewClass,
    admit_numpy_tensor_view,
    materialize_tensor_view,
)

_PERMISSION_VALUE = b'"permit-layout-copy"'
_RECORD_DIGEST = "a" * 64


class _PermissionAuthority:
    def __init__(self, *, grant: bool) -> None:
        self._grant = grant

    def authenticate_materialization_permission(
        self, request: TensorMaterializationRequest
    ) -> str | None:
        if self._grant and request.permission_value == _PERMISSION_VALUE:
            return f"{request.request_identity}:materialization-permitted"
        return None


class _RecordDigestAuthority:
    def __init__(self, digest: str = _RECORD_DIGEST) -> None:
        self._digest = digest
        self.observed_fields: TensorMaterializationRecordFields | None = None

    def digest_materialization_record(
        self, record_fields: TensorMaterializationRecordFields
    ) -> str:
        self.observed_fields = record_fields
        return self._digest


def _request(permission_value: bytes = _PERMISSION_VALUE) -> TensorMaterializationRequest:
    return TensorMaterializationRequest(
        materialization_id="materialization:0001",
        sequence=7,
        request_identity="request:layout-test",
        operator_id="matrix_multiplication",
        input_role="left",
        reason_id=MaterializationReason.DIRECT_KERNEL_REQUIRES_CONTIGUOUS_ROW_MAJOR,
        permission_value=permission_value,
        requested_layout_class=TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
        phase_identity="phase:forward",
    )


class WhenMaterializationIsExplicitlyRequested:
    def should_copy_only_after_permission_and_bind_complete_record_fields(self) -> None:
        # Given: a valid positive-step view and independent permission and digest authorities
        allocation = np.arange(24, dtype=np.float32).reshape(4, 6)
        source = admit_numpy_tensor_view(allocation[::2, ::2], ElementDType.BINARY32)
        request = _request()
        digest_authority = _RecordDigestAuthority()

        # When: the separately named support behavior performs the copy
        result = materialize_tensor_view(
            source,
            request,
            _PermissionAuthority(grant=True),
            digest_authority,
        )
        destination = result.destination
        record = result.record

        # Then: output is fresh canonical storage, dtype is unchanged, and evidence is complete
        assert destination.layout_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert destination.descriptor.storage_offset_elements == 0
        assert destination.descriptor.transform.is_identity
        assert destination.descriptor.element_dtype is source.descriptor.element_dtype
        assert not np.shares_memory(source.borrowed_values, destination.borrowed_values)
        np.testing.assert_array_equal(destination.borrowed_values, source.borrowed_values)
        assert record.materialization_id == request.materialization_id
        assert record.sequence == request.sequence
        assert record.permission_binding == "request:layout-test:materialization-permitted"
        assert record.source_descriptor is source.descriptor
        assert record.source_storage_identity == source.descriptor.storage_identity
        assert record.destination_descriptor is destination.descriptor
        assert record.destination_storage_identity == destination.descriptor.storage_identity
        assert record.requested_layout_class is request.requested_layout_class
        assert record.resolved_layout_class is destination.layout_class
        assert record.bytes_copied == destination.borrowed_values.nbytes
        assert record.source_digest is None
        assert record.destination_digest is None
        assert record.record_digest == _RECORD_DIGEST
        assert digest_authority.observed_fields is not None
        assert digest_authority.observed_fields.destination_descriptor is destination.descriptor
        with pytest.raises(DataTypeError, match="destination storage identity"):
            replace(record, destination_storage_identity=source.descriptor.storage_identity)

    @pytest.mark.parametrize(
        ("permission_authority", "digest_authority", "message"),
        (
            pytest.param(
                _PermissionAuthority(grant=False),
                _RecordDigestAuthority(),
                "permission",
                id="denied-or-unknown-permission",
            ),
            pytest.param(
                object(),
                _RecordDigestAuthority(),
                "permission authority",
                id="missing-permission-authority",
            ),
            pytest.param(
                _PermissionAuthority(grant=True),
                object(),
                "record digest authority",
                id="missing-digest-authority",
            ),
        ),
    )
    def should_refuse_without_copy_when_an_authority_is_missing_or_denies(
        self,
        permission_authority: object,
        digest_authority: object,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid source but one absent authority or no authenticated permission grant
        source = admit_numpy_tensor_view(np.arange(6, dtype=np.float32)[::2], ElementDType.BINARY32)

        def unexpected_copy(*_args: object, **_kwargs: object) -> NoReturn:
            raise AssertionError("copy must not occur before authority validation")

        monkeypatch.setattr(np, "array", unexpected_copy)

        # When: explicit materialization is invoked
        # Then: it refuses before allocation or copy
        with pytest.raises(DataTypeError, match=message):
            materialize_tensor_view(source, _request(), permission_authority, digest_authority)

    @pytest.mark.parametrize(
        "permission_value",
        (
            pytest.param(cast(bytes, None), id="absent"),
            pytest.param(cast(bytes, bytearray(_PERMISSION_VALUE)), id="mutable-bytearray"),
            pytest.param(b"", id="empty"),
        ),
    )
    def should_require_an_immutable_opaque_permission_snapshot(
        self, permission_value: bytes
    ) -> None:
        # Given: an absent, mutable, or empty permission representation

        # When: the frozen request record validates
        # Then: no shallow mutable object can change after authentication
        with pytest.raises(DataTypeError, match="nonempty immutable bytes"):
            _request(permission_value)

    def should_keep_digest_bytes_and_dtype_conversion_outside_this_behavior(self) -> None:
        # Given: the locatable support behavior and its source module
        parameters = inspect.signature(materialize_tensor_view).parameters
        module = inspect.getmodule(materialize_tensor_view)
        assert module is not None
        source = inspect.getsource(module)

        # When: its boundary and imports are inspected
        # Then: dtype conversion is absent and canonical record bytes come only from the codec port
        assert tuple(parameters) == (
            "source",
            "request",
            "permission_authority",
            "record_digest_authority",
        )
        assert "json.dumps" not in source

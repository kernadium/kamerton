"""Exact dtype, shape, and inventory controls for runner artifact-record leaves."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence.state_records import tensor_record
from kamerton_canonical.runner.artifacts import artifact_records as record_core
from kamerton_canonical.runner.protocol.artifact_identity import (
    ArtifactProvenance,
    ArtifactReference,
)
from kamerton_canonical.runner.protocol.initialization_record import OrdinaryArtifactReference
from kamerton_canonical.runner.protocol.record_identity import (
    byte_payload_matches,
    content_identity,
    output_reference,
    pack_identity,
    payload_digest_matches,
    payload_sha256,
    same_initial_payload,
)
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from tests.protocol.protocol_request_support import _request_document


class WhenDomainArraysBecomeTensorPackRecords:
    @pytest.mark.parametrize(
        ("value", "shape"),
        (
            pytest.param(cast(np.ndarray, object()), (2,), id="foreign-array"),
            pytest.param(np.zeros((2,), dtype=np.float32), (3,), id="wrong-shape"),
        ),
    )
    def should_refuse_a_foreign_array_or_shape(
        self, value: np.ndarray, shape: tuple[int, ...]
    ) -> None:
        # Given: an fp32 record request whose value or logical shape is inconsistent
        # When: the leaf constructs the TensorPack record
        # Then: it refuses before encoding payload bytes
        with pytest.raises(CanonicalReferenceError, match="NumPy tensor with shape"):
            tensor_record("tensor", value, TensorDType.FP32, shape)

    @pytest.mark.parametrize(
        ("value", "message"),
        (
            pytest.param(np.zeros((2,), dtype=np.float64), "finite fp32", id="wrong-dtype"),
            pytest.param(
                np.asarray((0.0, np.nan), dtype=np.float32),
                "finite fp32",
                id="nonfinite",
            ),
        ),
    )
    def should_refuse_an_invalid_fp32_payload(self, value: np.ndarray, message: str) -> None:
        # Given: a shape-correct fp32 role with an invalid dtype or nonfinite value
        # When: payload creation authenticates the numerical array
        # Then: invalid numeric bytes are never emitted
        with pytest.raises(CanonicalReferenceError, match=message):
            tensor_record("tensor", value, TensorDType.FP32, (2,))

    @pytest.mark.parametrize(
        ("dtype", "native_dtype"),
        (
            pytest.param(TensorDType.UINT8, np.dtype(np.uint8), id="uint8"),
            pytest.param(TensorDType.UINT64, np.dtype(np.uint64), id="uint64"),
        ),
    )
    def should_encode_each_unsigned_leaf_exactly(
        self, dtype: TensorDType, native_dtype: np.dtype[Any]
    ) -> None:
        # Given: one shape-correct unsigned array
        value = np.asarray((0, 1, 2), dtype=native_dtype)

        # When: the record leaf emits its payload
        record = tensor_record("tensor", value, dtype, (3,))

        # Then: dtype, shape, and little-endian bytes are retained
        assert record.dtype is dtype
        assert record.shape == (3,)
        assert record.payload == value.astype(value.dtype.newbyteorder("<"), copy=False).tobytes()

    @pytest.mark.parametrize(
        ("dtype", "value", "message"),
        (
            pytest.param(
                TensorDType.UINT8,
                np.zeros((2,), dtype=np.uint64),
                "uint8 values",
                id="uint8-wrong-dtype",
            ),
            pytest.param(
                TensorDType.UINT64,
                np.zeros((2,), dtype=np.uint8),
                "uint64 values",
                id="uint64-wrong-dtype",
            ),
        ),
    )
    def should_refuse_a_mistyped_unsigned_payload(
        self, dtype: TensorDType, value: np.ndarray, message: str
    ) -> None:
        # Given: one unsigned TensorPack role backed by the other unsigned dtype
        # When: record construction authenticates its native dtype
        # Then: it refuses rather than numerically converting
        with pytest.raises(CanonicalReferenceError, match=message):
            tensor_record("tensor", value, dtype, (2,))

    def should_refuse_a_tensorpack_dtype_outside_the_domain_leaf_roster(self) -> None:
        # Given: a valid array paired with a TensorPack dtype this domain leaf does not own
        value = np.zeros((2,), dtype=np.float64)

        # When: record construction selects the closed dtype branch
        # Then: unsupported cross-domain encoding refuses
        with pytest.raises(CanonicalReferenceError, match="unsupported optimizer-state"):
            tensor_record("tensor", value, TensorDType.FP64, (2,))


class WhenTensorPackRecordsBecomeDomainArrays:
    @pytest.mark.parametrize(
        ("dtype", "native_dtype", "values"),
        (
            pytest.param(TensorDType.FP32, np.dtype(np.float32), (1.25, -2.5), id="fp32"),
            pytest.param(TensorDType.UINT8, np.dtype(np.uint8), (0, 255), id="uint8"),
            pytest.param(TensorDType.UINT64, np.dtype(np.uint64), (0, 1 << 40), id="uint64"),
        ),
    )
    def should_decode_each_domain_leaf_to_fresh_readonly_native_storage(
        self, dtype: TensorDType, native_dtype: np.dtype[Any], values: tuple[object, ...]
    ) -> None:
        # Given: one exact TensorPack record in a domain-owned dtype
        source = np.asarray(values, dtype=native_dtype)
        record = TensorRecord(
            name="tensor",
            dtype=dtype,
            shape=(2,),
            payload=source.astype(source.dtype.newbyteorder("<"), copy=False).tobytes(),
        )

        # When: the domain leaf decodes it
        decoded = record_core._array(record, dtype, (2,))

        # Then: values and native dtype match while caller mutation is unavailable
        np.testing.assert_array_equal(decoded, source)
        assert decoded.dtype == source.dtype
        assert not decoded.flags.writeable

    @pytest.mark.parametrize(
        ("expected_dtype", "expected_shape"),
        (
            pytest.param(TensorDType.UINT8, (2,), id="wrong-dtype"),
            pytest.param(TensorDType.FP32, (1, 2), id="wrong-shape"),
        ),
    )
    def should_refuse_a_record_with_the_wrong_dtype_or_shape(
        self, expected_dtype: TensorDType, expected_shape: tuple[int, ...]
    ) -> None:
        # Given: one exact fp32 vector record and a mismatched expected contract
        record = TensorRecord(
            name="tensor",
            dtype=TensorDType.FP32,
            shape=(2,),
            payload=np.zeros((2,), dtype="<f4").tobytes(),
        )

        # When: domain decoding validates dtype and shape together
        # Then: either mismatch refuses
        with pytest.raises(CanonicalReferenceError, match="wrong TensorPack dtype or shape"):
            record_core._array(record, expected_dtype, expected_shape)

    def should_refuse_an_unsupported_decoded_dtype(self) -> None:
        # Given: an fp64 record outside the domain-object decoder's dtype roster
        record = TensorRecord(
            name="tensor",
            dtype=TensorDType.FP64,
            shape=(1,),
            payload=np.zeros((1,), dtype="<f8").tobytes(),
        )

        # When: the record crosses domain decoding
        # Then: the unsupported dtype refuses
        with pytest.raises(CanonicalReferenceError, match="unsupported domain-object"):
            record_core._array(record, TensorDType.FP64, (1,))

    def should_refuse_a_nonfinite_decoded_value(self) -> None:
        # Given: an fp32 record containing NaN
        record = TensorRecord(
            name="tensor",
            dtype=TensorDType.FP32,
            shape=(1,),
            payload=np.asarray((np.nan,), dtype="<f4").tobytes(),
        )

        # When: the record crosses domain decoding
        # Then: the nonfinite payload refuses
        with pytest.raises(CanonicalReferenceError, match="non-finite"):
            record_core._array(record, TensorDType.FP32, (1,))


class WhenARecordInventoryIsJoinedByName:
    @pytest.mark.parametrize(
        "record_indices",
        (
            pytest.param((0,), id="missing-record"),
            pytest.param((0, 1, 0), id="extra-record"),
            pytest.param((1, 0), id="reversed-records"),
        ),
    )
    def should_refuse_an_incomplete_inventory(self, record_indices: tuple[int, ...]) -> None:
        # Given: two valid records and their required canonical name order
        first = tensor_record("a", np.zeros((1,), dtype=np.uint8), TensorDType.UINT8, (1,))
        second = tensor_record("b", np.ones((1,), dtype=np.uint8), TensorDType.UINT8, (1,))
        records = tuple((first, second)[index] for index in record_indices)

        # When: inventory binding sees one incomplete record sequence
        # Then: the complete-inventory mismatch refuses
        with pytest.raises(CanonicalReferenceError, match="inventory is incomplete"):
            record_core._by_name(records, ("a", "b"), "test")


@pytest.mark.parametrize(
    "case",
    (
        pytest.param("valid", id="exact-immutable-bytes"),
        pytest.param("mutable", id="mutable-bytearray"),
        pytest.param("digest", id="different-content"),
        pytest.param("digest-type", id="foreign-digest-type"),
        pytest.param("digest-case", id="noncanonical-digest"),
        pytest.param("count", id="different-byte-count"),
    ),
)
def test_should_preserve_byte_authentication_order_when_content_fields_are_supplied(
    case: str,
) -> None:
    # Given: real immutable payload bytes and one independently altered representation field
    payload: object = b"wire bytes"
    digest: object = hashlib.sha256(cast(bytes, payload)).hexdigest()
    count = len(cast(bytes, payload))
    if case == "mutable":
        payload = bytearray(cast(bytes, payload))
    elif case == "digest":
        digest = "0" * 64
    elif case == "digest-type":
        digest = None
    elif case == "digest-case":
        digest = cast(str, digest).upper()
    elif case == "count":
        count += 1
    # When: pure content authentication receives the original objects, without normalization
    observed = byte_payload_matches(payload, count, digest)
    digest_observed = payload_digest_matches(payload, digest)
    # Then: every defect fails its actual boundary; a wrong count does not change byte digest
    assert observed is (case == "valid")
    assert digest_observed is (case in ("valid", "count"))
    assert payload_sha256(b"wire bytes") == hashlib.sha256(b"wire bytes").hexdigest()


def test_should_bind_declared_output_and_expected_pack_when_wire_content_is_supplied() -> None:
    # Given: a declaration, an authenticated retained pack, and no engine/runtime admission
    payload = b"retained expected bytes"
    request = parse_request(rfc8785.dumps(cast(Any, _request_document())))
    retained = ArtifactReference(
        role="result",
        path="retained/result.json",
        contract_id="kamerton:test_result:1.0",
        media_type="application/json",
        byte_count=str(len(payload)),
        sha256=payload_sha256(payload),
        provenance=ArtifactProvenance(
            producer_id="structural_fixture",
            input_sha256=(),
            input_files=("spec/assets/consumed-versions.json",),
        ),
    )
    # When: the exact supplied bytes bind both declared output and retained-answer identity
    output = output_reference(request, "result", payload)
    identity = pack_identity(retained, payload, expected=True)
    ordinary = OrdinaryArtifactReference(**asdict(output))
    # Then: identity equality ignores relocation/role alias but not any content field
    assert content_identity(output) == identity
    assert output.path == "outputs/result.json"
    assert same_initial_payload(output, replace(ordinary, name="input", path="relocated.bin"))
    assert not same_initial_payload(output, None)
    assert not same_initial_payload(output, replace(ordinary, sha256="1" * 64))
    assert pack_identity(retained, b"different observed bytes", expected=False)[
        "sha256"
    ] == payload_sha256(b"different observed bytes")
    with pytest.raises(ValueError, match="differs from retained answer identity"):
        pack_identity(retained, b"different expected bytes", expected=True)

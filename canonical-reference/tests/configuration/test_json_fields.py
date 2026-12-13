"""Direct closed-field and scalar validator tests for configuration.json_fields."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import cast

import pytest

from kamerton_canonical.configuration.json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
    require_array,
    require_closed_fields,
    require_nonempty_string,
    require_nonnegative_finite,
)
from kamerton_canonical.errors import CanonicalReferenceError


@dataclass(frozen=True, slots=True)
class _SampleRecord:
    label: str
    bound: float


class _StringSubclass(str):
    pass


class _ListSubclass(list[object]):
    pass


_EXPECTED_BOUND = 1.25


def test_should_return_exact_values_when_closed_fields_and_scalars_are_valid() -> None:
    # Given: a closed dict matching _SampleRecord plus valid exact scalar inputs.
    payload: dict[str, object] = {"label": "ok", "bound": 2}
    # When: each shared codec field validator inspects its valid operand.
    document = require_closed_fields(payload, _SampleRecord, "sample record")
    items = require_array([1, "two"], "sample items")
    text = require_nonempty_string("alpha", "sample label")
    number_zero = require_nonnegative_finite(0, "sample bound")
    number_float = require_nonnegative_finite(_EXPECTED_BOUND, "sample bound")
    # Then: each helper returns the validated object or finite float unchanged.
    assert document == payload
    assert items == [1, "two"]
    assert text == "alpha"
    assert number_zero == 0.0
    assert number_float == _EXPECTED_BOUND


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(["label", "bound"], id="non-dict"),
        pytest.param({"label": "ok"}, id="missing-field"),
        pytest.param({"label": "ok", "bound": 1.0, "extra": 2}, id="extra-field"),
    ],
)
def test_should_refuse_non_closed_object_when_dataclass_fields_do_not_match(
    value: object,
) -> None:
    # Given: a non-dict or a dict with missing or extra fields relative to _SampleRecord.
    # When: require_closed_fields validates the object.
    # Then: the role-scoped incomplete/unknown fields refusal is raised.
    with pytest.raises(
        CanonicalReferenceError, match=r"sample record fields are incomplete or unknown"
    ):
        require_closed_fields(value, _SampleRecord, "sample record")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param(123, id="integer"),
        pytest.param(_StringSubclass("alpha"), id="str-subclass"),
    ],
)
def test_should_refuse_invalid_string_when_nonempty_exact_str_is_required(value: object) -> None:
    # Given: an empty string, non-string, or str subclass.
    # When: require_nonempty_string validates the field.
    # Then: the role-scoped nonempty-string refusal is raised.
    with pytest.raises(CanonicalReferenceError, match=r"sample label must be a nonempty string"):
        require_nonempty_string(value, "sample label")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param("1.0", id="string"),
        pytest.param(-0.001, id="negative"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
        pytest.param(10**400, id="int-overflow"),
    ],
)
def test_should_refuse_invalid_number_when_nonnegative_finite_number_is_required(
    value: object,
) -> None:
    # Given: a bool, non-number, negative float, non-finite float, or overflowing integer.
    # When: require_nonnegative_finite validates the field.
    # Then: the role-scoped finite-nonnegative refusal is raised.
    with pytest.raises(
        CanonicalReferenceError, match=r"sample bound must be finite and nonnegative"
    ):
        require_nonnegative_finite(value, "sample bound")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param((1, 2), id="tuple"),
        pytest.param({"items": []}, id="dict"),
        pytest.param("abc", id="string"),
        pytest.param(None, id="none"),
        pytest.param(_ListSubclass([1]), id="list-subclass"),
    ],
)
def test_should_refuse_non_list_when_exact_json_array_is_required(value: object) -> None:
    # Given: a tuple, dict, string, None, or list subclass rather than an exact list.
    # When: require_array validates the field.
    # Then: the role-scoped array refusal is raised.
    with pytest.raises(CanonicalReferenceError, match=r"sample items must be an array"):
        require_array(value, "sample items")


def test_should_authenticate_payload_and_reject_duplicate_keys_when_inputs_are_checked() -> None:
    # Given: exact UTF-8 JSON bytes, matching length/digest, and unique key-value pairs.
    payload = b'{"a":1}'
    spec = CanonicalPayloadAuthSpec(role="sample artifact")
    digest = hashlib.sha256(payload).hexdigest()
    # When: authenticate_canonical_payload and reject_duplicate_json_keys validate the inputs.
    authenticate_canonical_payload(payload, len(payload), digest, spec)
    parsed = reject_duplicate_json_keys(
        [("a", 1), ("b", 2)], message_prefix="duplicate sample field"
    )
    # Then: authentication succeeds and the dictionary preserves the unique entries.
    assert parsed == {"a": 1, "b": 2}


@pytest.mark.parametrize(
    ("payload", "byte_count", "sha256", "pattern"),
    [
        pytest.param(
            "text", 4, "0" * 64, r"sample artifact payload must be exact bytes", id="non-bytes"
        ),
        pytest.param(
            b"{}",
            -1,
            "0" * 64,
            r"expected_byte_count must be a nonnegative integer",
            id="neg-count",
        ),
        pytest.param(
            b"{}", 2, "Z" * 64, r"expected_sha256 must be a lowercase SHA-256", id="bad-sha"
        ),
        pytest.param(
            b"{}",
            3,
            hashlib.sha256(b"{}").hexdigest(),
            r"sample artifact byte count mismatch",
            id="count-mismatch",
        ),
        pytest.param(b"{}", 2, "0" * 64, r"sample artifact SHA-256 mismatch", id="sha-mismatch"),
        pytest.param(
            b"\xef\xbb\xbf{}",
            5,
            hashlib.sha256(b"\xef\xbb\xbf{}").hexdigest(),
            r"sample artifact must not have a UTF-8 BOM",
            id="utf8-bom",
        ),
    ],
)
def test_should_refuse_invalid_payload_when_canonical_authentication_checks_fail(
    payload: object, byte_count: int, sha256: str, pattern: str
) -> None:
    # Given: a payload or metadata field violating one canonical-payload authentication invariant.
    spec = CanonicalPayloadAuthSpec(role="sample artifact")
    # When: authenticate_canonical_payload validates the payload.
    # Then: the role-scoped authentication error is raised.
    with pytest.raises(CanonicalReferenceError, match=pattern):
        authenticate_canonical_payload(cast(bytes, payload), byte_count, sha256, spec)


def test_should_refuse_duplicate_keys_when_object_pairs_repeat_a_name() -> None:
    # Given: decoded JSON object pairs containing a repeated key name.
    pairs: list[tuple[str, object]] = [("dup", 1), ("dup", 2)]
    # When: reject_duplicate_json_keys builds the dictionary.
    # Then: the prefixed duplicate-field refusal is raised.
    with pytest.raises(CanonicalReferenceError, match=r"duplicate sample field: dup"):
        reject_duplicate_json_keys(pairs, message_prefix="duplicate sample field")

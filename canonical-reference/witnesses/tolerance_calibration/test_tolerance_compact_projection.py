"""Authored representation-copy controls, not a calibration or numerical campaign."""

import hashlib
from typing import Any

import pytest

from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
)
from witnesses.tolerance_calibration.tolerance_compact_projection import (
    _center_bundle,
    _compact_row,
    _record,
)

_IDENTITY = ("case", "1b", "bf16", "forward", "graph", "prediction")


def _original() -> dict[str, Any]:
    """A small authored scalar record, never independently executed model evidence."""
    return {
        "identity": list(_IDENTITY),
        "control_screen_met": True,
        "control_gaps": [],
        "exact_kind": None,
        "count": None,
        "policy_A_label": "authored fixture",
        "allowance": {
            "limit": 0.25,
            "maximum_rms_error": 0.125,
            "maximum_store_error": 0.0625,
            "floor": 0.03125,
        },
    }


def test_should_copy_scalar_bits_when_existing_allowances_are_projected() -> None:
    # Given: authored existing limits and an exact one-word BF16 canonical store.
    original = _original()
    canonical = TensorRecord(
        name="prediction", dtype=TensorDType.BF16, shape=(1,), payload=bytes.fromhex("803f")
    )
    # When: the representation projector selects the existing scalar fields.
    row = _compact_row(original, canonical, "1" * 64)
    # Then: every answer is the declared original value, with truthful runtime byte identity.
    assert tuple(
        row[name].hex()
        for name in (
            "limit",
            "maximum_profile_rms_error",
            "maximum_profile_store_error",
            "storage_floor",
        )
    ) == (
        "0x1.0000000000000p-2",
        "0x1.0000000000000p-3",
        "0x1.0000000000000p-4",
        "0x1.0000000000000p-5",
    )
    assert row["canonical"] == {
        "name": "prediction",
        "dtype": "bf16",
        "shape": [1],
        "payload_sha256": hashlib.sha256(bytes.fromhex("803f")).hexdigest(),
    }
    assert row["owning_asset_sha256"] == "1" * 64


def test_should_preserve_false_control_gaps_when_unqualified_role_is_compacted() -> None:
    # Given: an original explicitly unqualified role.
    original = {**_original(), "control_screen_met": False, "control_gaps": ["heldout:missed-bug"]}
    canonical = TensorRecord(
        name="prediction", dtype=TensorDType.BF16, shape=(1,), payload=bytes.fromhex("803f")
    )
    # When: compacting that role.
    row = _compact_row(original, canonical, "1" * 64)
    # Then: it remains false with its exact cause, not a numerical acceptance/fallback.
    assert row["control_screen_met"] is False
    assert row["control_gaps"] == ["heldout:missed-bug"]
    assert set(row) == {
        "identity",
        "comparison_id",
        "owning_asset_sha256",
        "control_screen_met",
        "control_gaps",
    }
    original["control_gaps"] = []
    with pytest.raises(ValueError, match="explicit control gaps"):
        _compact_row(original, canonical, "1" * 64)


def test_should_authenticate_original_record_words_when_payload_checksum_is_false() -> None:
    # Given: authored payload words but a false declared runtime checksum.
    record = {
        "name": "prediction",
        "dtype": "bf16",
        "shape": [1],
        "payload_hex": "803f",
        "payload_sha256": "0" * 64,
    }
    # When: decoding the original numerical record.
    # Then: bad bytes cannot be projected or relabelled as independent evidence.
    with pytest.raises(ValueError, match="payload checksum"):
        _record(record)


def test_should_retain_original_center_words_when_existing_tensorpack_cas_is_used() -> None:
    # Given: one authored H1 word, different from the canonical fixture above.
    row: dict[str, Any] = {"center_tensorpack": None}
    center = TensorRecord(
        name="prediction", dtype=TensorDType.BF16, shape=(1,), payload=bytes.fromhex("003f")
    )
    # When: the existing codec stores that word under its scoped role group.
    groups, bundle = _center_bundle({_IDENTITY[:5]: [(row, center)]})
    reference = groups[0]["tensorpack"]
    raw = bundle.snapshot()[reference["path"]]
    records = decode_tensorpack(
        raw,
        expected_sha256=reference["sha256"],
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(raw),
            maximum_total_payload_byte_count=len(raw),
            maximum_tensor_count=1,
        ),
    )
    # Then: the stored answer is the explicitly authored H1 word, not a recomputed center.
    assert len(records) == 1 and records[0].payload.hex() == "003f"
    assert groups[0]["identity"] == list(_IDENTITY[:5])
    assert groups[0]["record_count"] == 1 and row["center_tensorpack"] == 0


def test_should_refuse_duplicate_center_names_when_one_runtime_group_is_encoded() -> None:
    # Given: ambiguous duplicate stored names in one group.
    center = TensorRecord(
        name="prediction", dtype=TensorDType.BF16, shape=(1,), payload=bytes.fromhex("003f")
    )
    # When: constructing the current representation.
    # Then: CAS identity cannot make an ambiguous role set acceptable.
    with pytest.raises(ValueError, match="repeats a stored name"):
        _center_bundle({_IDENTITY[:5]: [({}, center), ({}, center)]})

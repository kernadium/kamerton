"""Current record contracts, scalar formulas and physical-word refusal boundaries."""

import copy
import hashlib
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics import tolerance_calibration_records as records
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_canonical_records,
    current_graph_asset,
    current_role,
    current_rows,
)


def _stored_row() -> dict[str, object]:
    payload = np.array([1.0], dtype="<f4").tobytes()
    return {
        "name": "probe",
        "dtype": "fp32",
        "shape": [1],
        "payload_hex": payload.hex(),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }


@pytest.mark.parametrize(
    "field,value,message",
    [
        pytest.param("extra", None, "fields differ", id="unknown-field"),
        pytest.param("name", 1, "contract differs", id="non-string-name"),
        pytest.param("dtype", "fp64", "contract differs", id="unprescribed-storage"),
        pytest.param("shape", [True], "contract differs", id="boolean-extent"),
        pytest.param("payload_hex", 1, "payload is malformed", id="non-string-payload"),
        pytest.param("payload_sha256", "0" * 64, "digest differs", id="wrong-payload-digest"),
        pytest.param("shape", [2], "extent differs", id="payload-shape-mismatch"),
    ],
)
def test_should_refuse_invalid_stored_record_when_its_contract_is_mutated(
    field: str, value: object, message: str
) -> None:
    # Given: one valid FP32 stored word and exactly one malformed contract member.
    row = _stored_row()
    positive = records._record(row)
    row[field] = value
    # When: the unchanged validator checks the mutated contract before interpreting stores.
    # Then: field, storage, digest and extent failures retain their specific refusal.
    assert positive.payload == np.array([1.0], dtype="<f4").tobytes()
    with pytest.raises(CanonicalReferenceError, match=message):
        records._record(row)


def test_should_refuse_missing_store_extent_when_hash_or_object_identity_is_insufficient() -> None:
    # Given: no object, or a correctly hashed empty payload claiming one stored value.
    row = _stored_row()
    row.update(payload_hex="", payload_sha256=hashlib.sha256(b"").hexdigest())
    # When: the parser receives a nonobject or a correctly hashed empty payload.
    # Then: neither object identity nor a valid hash substitutes for nonempty extent.
    with pytest.raises(CanonicalReferenceError, match="must be an object"):
        records._record(())
    with pytest.raises(CanonicalReferenceError, match="extent differs"):
        records._record(row)


@pytest.mark.parametrize(
    "value,message",
    [
        pytest.param(True, "must be a number", id="boolean"),
        pytest.param(float("inf"), "finite and nonnegative", id="infinite"),
        pytest.param(-1.0, "finite and nonnegative", id="negative"),
    ],
)
def test_should_refuse_allowance_values_when_the_closed_numeric_domain_is_violated(
    value: object, message: str
) -> None:
    # Given: a boolean, infinite or negative allowance value.
    # When: the finite allowance validator receives it.
    # Then: the specific closed-domain refusal is retained.
    with pytest.raises(CanonicalReferenceError, match=message):
        records._finite(value)


def test_should_reject_unprescribed_storage_when_record_values_are_interpreted() -> None:
    # Given: a foreign value and a real TensorRecord with non-numerical storage.
    unsupported = TensorRecord(name="probe", dtype=TensorDType.UINT8, shape=(1,), payload=b"x")
    # When: calibrated comparisons interpret the supplied record.
    # Then: neither foreign records nor UINT8 values are admitted.
    # Negative control: bypass the static signature to exercise the exact runtime record check.
    with pytest.raises(CanonicalReferenceError, match="exact stored record"):
        records.calibrated_record_values(cast(TensorRecord, object()))
    with pytest.raises(CanonicalReferenceError, match="storage is unsupported"):
        records.calibrated_record_values(unsupported)


@pytest.mark.parametrize(
    "codes",
    [
        pytest.param(None, id="absent-words"),
        pytest.param(np.array([0x3F80], dtype=np.uint32), id="wrong-word-width"),
        pytest.param(np.array([[0x3F80]], dtype=np.uint16), id="wrong-word-shape"),
    ],
)
def test_should_require_exact_bf16_words_when_physical_storage_is_checked(codes: object) -> None:
    # Given: the numeric value 1.0, but an absent or malformed physical BF16 word array.
    center = TensorRecord(name="probe", dtype=TensorDType.BF16, shape=(1,), payload=b"\x80\x3f")
    candidate = immutable_float64_tensor(np.array([1.0], dtype=np.float64))
    # When: the candidate-store validator joins values with physical words.
    # Then: a decoded value alone does not establish the required storage contract.
    # Negative control: the runtime check, not a type cast, must reject malformed word arrays.
    assert not records._candidate_store_matches(
        center, candidate, cast(np.ndarray[tuple[int, ...], np.dtype[np.uint16]] | None, codes)
    )


def test_should_reject_bf16_words_when_attached_to_an_fp32_candidate() -> None:
    # Given: an exact FP32 candidate with unrelated BF16 words attached.
    center = records._record(_stored_row())
    candidate, _ = records.calibrated_record_values(center)
    # When: the FP32 store check is invoked with and without discrete words.
    # Then: valid FP32 values cannot borrow a BF16 representation.
    assert records._candidate_store_matches(center, candidate, None)
    assert not records._candidate_store_matches(
        center, candidate, np.array([0x3F80], dtype=np.uint16)
    )


def _runtime_row(dtype: str) -> dict[str, object]:
    return copy.deepcopy(
        next(
            row
            for row in current_rows()
            if row["control_screen_met"]
            and row["check_type"] == "rms"
            and cast(dict[str, object], row["canonical"])["dtype"] == dtype
        )
    )


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("name", "", id="empty-name"),
        pytest.param("dtype", "fp64", id="unprescribed-dtype"),
        pytest.param("shape", [True], id="boolean-extent"),
        pytest.param("payload_sha256", "x", id="malformed-digest"),
        pytest.param("extra", None, id="unknown-field"),
    ],
)
def test_should_reject_current_c_reference_when_its_descriptor_is_malformed(
    field: str, value: object
) -> None:
    # Given: an actual current record reference, without a duplicate tensor payload.
    row = cast(dict[str, object], _runtime_row("fp32")["canonical"])
    assert records._canonical_reference(row).payload_sha256 == row["payload_sha256"]
    # When: its current descriptor contract is corrupted.
    row[field] = value
    # Then: no invalid type, extent or digest can reach numerical comparison.
    with pytest.raises(CanonicalReferenceError, match="canonical reference"):
        records._canonical_reference(row)


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("limit", id="limit"),
        pytest.param("maximum_profile_rms_error", id="maximum-profile-rms-error"),
        pytest.param("storage_floor", id="storage-floor"),
    ],
)
def test_should_refuse_allowance_when_scalar_formula_or_center_floor_changes(field: str) -> None:
    # Given: a valid current allowance and its authenticated H1 center.
    row = _runtime_row("fp32")
    role = current_role(row)
    records._allowance(row)
    # When: the limit/RMS formula or physical H1 storage floor is changed.
    # Then: no different scalar replaces the same role's fixed formula.
    if field == "storage_floor":
        center = (
            role.center if role.center is not None else current_canonical_records()[role.identity]
        )
        with pytest.raises(CanonicalReferenceError, match="stored center"):
            records.require_center_allowance(replace(role, floor=0), center)
    else:
        row[field] = 0 if field == "limit" else role.maximum_rms_error + 1
        with pytest.raises(CanonicalReferenceError, match="formula"):
            records._allowance(row)


def test_should_keep_cohort_checks_exact_when_empirical_scalars_are_absent() -> None:
    # Given: the existing exact cohort check type, with no empirical allowance.
    row: dict[str, object] = {
        "check_type": "cohort",
        "limit": None,
        "maximum_profile_rms_error": None,
        "maximum_profile_store_error": None,
        "storage_floor": None,
    }
    assert records._allowance(row) == (0.0, 0.0, 0.0, 0.0)
    # When: an empirical scalar is attached to the exact predicate.
    row["limit"] = 1.0
    # Then: exactness cannot be replaced by a finite-looking bound.
    with pytest.raises(CanonicalReferenceError, match="cannot have empirical"):
        records._allowance(row)


@pytest.mark.parametrize(
    "field,value",
    (
        pytest.param("permitted_count", True, id="boolean-count"),
        pytest.param("variant_mismatch_counts", [0, 0, 0], id="missing-profile"),
        pytest.param("variant_mismatch_counts", [-1, 0, 0, 0], id="negative-count"),
        pytest.param("empirical_permitted_count", 999, id="different-empirical-count"),
        pytest.param("shape", [999], id="different-extent"),
        pytest.param("comparison_id", "foreign", id="foreign-comparison"),
    ),
)
def test_should_refuse_count_when_its_contract_or_formula_differs(
    field: str, value: object
) -> None:
    # Given: actual current BF16 counts and the corresponding stored contract.
    row = _runtime_row("bf16")
    reference = records._canonical_reference(row["canonical"])
    permitted, analytic = records._count(row, reference)
    assert permitted is not None and analytic is not None
    # When: one closed-domain or formula member is altered.
    cast(dict[str, object], row["bf16_count"])[field] = value
    # Then: invalid integer extents, fields and formula values do not reach the judge.
    with pytest.raises(CanonicalReferenceError, match="count"):
        records._count(row, reference)


def test_should_reject_counts_when_storage_or_owning_bf16_analytic_gate_differs() -> None:
    # Given: a non-discrete record, and a genuine current BF16 owning asset.
    row = _runtime_row("fp32")
    reference = records._canonical_reference(row["canonical"])
    row["bf16_count"] = {}
    with pytest.raises(CanonicalReferenceError, match="FP32 stored roles"):
        records._count(row, reference)
    discrete = _runtime_row("bf16")
    role = current_role(discrete)
    assert role.analytic_permitted_count is not None
    asset = current_graph_asset(role.owning_asset_sha256)
    records.authenticated_calibrated_comparison(role, asset)
    # When: the record claims another analytic count under the same actual asset.
    changed = replace(role, analytic_permitted_count=role.analytic_permitted_count + 1)
    # Then: the owning discrete gate, not a copied policy list or another role, refuses.
    with pytest.raises(CanonicalReferenceError, match="discrete gate differs"):
        records.authenticated_calibrated_comparison(changed, asset)

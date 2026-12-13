"""Calibration-store refusals: registry contract, compact rows and binary center custody."""

from __future__ import annotations

from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleIdentity
from kamerton_canonical.diagnostics.tolerance_calibration_store import (
    calibrated_center_record,
    registered_calibration_rows,
)
from kamerton_canonical.errors import CanonicalReferenceError
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_rows,
    current_scope,
    row_identity,
)

_IDENTITY = ["case", "1a", "bf16", "phase01", "optimizer", "first_moment"]


def _gap_row(**changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "identity": list(_IDENTITY),
        "comparison_id": "first_moment",
        "owning_asset_sha256": "0" * 64,
        "control_screen_met": False,
        "control_gaps": ["control_gap"],
    }
    row.update(changes)
    return row


def _registry(**changes: object) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": "kamerton:tolerance_calibration:1.0",
        "decision_id": "TOL-001",
        "full_numerical_inputs": {"sha256": "1" * 64, "byte_count": 1},
        "center_tensorpacks": [],
        "rows": [_gap_row()],
    }
    document.update(changes)
    return document


@pytest.mark.parametrize(
    ("document", "suffix", "message"),
    [
        pytest.param(_registry(), b" ", "not canonical JSON", id="trailing-whitespace"),
        pytest.param(
            _registry(full_numerical_inputs={"sha256": "1" * 64}),
            b"",
            "full-input reference differs",
            id="full-input-without-byte-count",
        ),
        pytest.param(_registry(rows=[]), b"", "inventory is incomplete", id="empty-rows"),
        pytest.param(
            _registry(rows=[_gap_row(identity=_IDENTITY[:5])]),
            b"",
            "row identity is malformed",
            id="five-part-identity",
        ),
        pytest.param(
            _registry(rows=[_gap_row(identity=[*_IDENTITY[:2], "fp32", *_IDENTITY[3:]])]),
            b"",
            "duplicated or unselected",
            id="fp32-identity",
        ),
        pytest.param(
            _registry(rows=[_gap_row(owning_asset_sha256="A" * 64)]),
            b"",
            "owning asset reference differs",
            id="uppercase-owning-asset",
        ),
    ],
)
def test_should_refuse_the_registry_when_its_contract_or_a_compact_row_is_malformed(
    document: dict[str, Any], suffix: bytes, message: str
) -> None:
    # Given: registry bytes whose JSON form, input reference, inventory or one row is malformed.
    payload = rfc8785.dumps(document) + suffix
    # When: the compact calibration registry is parsed from those bytes.
    # Then: the malformed registry is refused before any calibrated row is selected.
    with pytest.raises(CanonicalReferenceError, match=message):
        registered_calibration_rows(payload)


def test_should_admit_the_registry_when_a_gap_row_is_well_formed() -> None:
    # Given: a registry with one well-formed row whose control screen is explicitly not met.
    payload = rfc8785.dumps(_registry())
    # When: the compact calibration registry is parsed.
    rows = registered_calibration_rows(payload)
    # Then: the row is keyed by its exact identity and keeps its explicit control gap.
    row = rows[cast(CalibratedRoleIdentity, tuple(_IDENTITY))]
    assert row["control_screen_met"] is False
    assert tuple(cast(tuple[str, ...], row["control_gaps"])) == ("control_gap",)


def test_should_refuse_a_center_record_when_its_pack_lacks_the_requested_stored_role() -> None:
    # Given: a genuine row whose authenticated center pack is resolved for a foreign stored name.
    source = next(
        row
        for row in current_rows()
        if row["control_screen_met"] and row.get("center_tensorpack") is not None
    )
    identity = row_identity(source)
    payload = (
        current_scope(identity).source_root / "spec/assets/tolerance/calibration.json"
    ).read_bytes()
    row = registered_calibration_rows(payload)[identity]
    # When: the center record is selected by a stored name that its pack does not contain.
    # Then: a missing center role is refused instead of falling back to the shared center.
    with pytest.raises(CanonicalReferenceError, match="missing or duplicated"):
        calibrated_center_record(current_scope(identity), row, "not_a_stored_role")

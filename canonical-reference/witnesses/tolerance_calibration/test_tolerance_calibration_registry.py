"""Exact current table/binary materialization and refusal controls, without derivation."""

import copy
import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.tolerance_calibration_records import CalibratedRoleTolerance
from kamerton_canonical.diagnostics.tolerance_calibration_store import (
    CALIBRATION_DATA_ROOT,
    calibrated_center_record,
    registered_calibration_rows,
)
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from tests.tolerance_calibration.test_tolerance_calibration import (
    current_document,
    current_rows,
    current_scope,
    row_identity,
)

_ROOT = Path(__file__).resolve().parents[3]


def _calibration_store() -> Path:
    """The stored calibration objects, wherever the answers are kept (KAMERTON_ANSWERS_ROOT)."""
    return answer_directory(_ROOT, CALIBRATION_DATA_ROOT)


_CENTER_GROUPS = 33
_PHYSICAL_PACKS = 31
_PHYSICAL_BYTES = 11103492


def _encoded(document: dict[str, object]) -> bytes:
    # Any: current JSON test documents have heterogeneous nested fields, not numeric operands.
    return rfc8785.dumps(cast(Any, document))


def _center_row() -> dict[str, object]:
    return next(
        row
        for row in current_rows()
        if row["control_screen_met"] and row["center_tensorpack"] is not None
    )


def test_should_keep_nested_cache_snapshots_immutable_when_caller_attempts_mutation() -> None:
    # Given: actual authenticated current metadata parsed into the byte-keyed cache.
    payload = (_ROOT / calibration.CALIBRATION_PATH).read_bytes()
    parsed = registered_calibration_rows(payload)
    identity = row_identity(_center_row())
    # When: a caller deliberately bypasses static Mapping types to try mutating cached data.
    # Then: neither row nor nested canonical/group documents expose a mutable snapshot.
    with pytest.raises(TypeError):
        cast(dict[str, object], parsed[identity])["comparison_id"] = "changed"
    with pytest.raises(TypeError):
        cast(dict[str, object], parsed[identity]["canonical"])["name"] = "changed"
    with pytest.raises(TypeError):
        cast(dict[str, object], parsed[identity]["_center_reference"])["record_count"] = 0
    assert registered_calibration_rows(payload) is parsed


def test_should_bind_exact_table_and_binary_objects_when_current_custody_is_authenticated() -> None:
    # Given: the exact shape-approved table and current-role H1 records.
    raw = (_ROOT / calibration.CALIBRATION_PATH).read_bytes()
    assert b'"payload_hex"' not in raw and b'"owning_comparison_semantics"' not in raw
    groups = cast(list[dict[str, object]], current_document()["center_tensorpacks"])
    assert len(groups) == _CENTER_GROUPS
    objects = {
        cast(str, cast(dict[str, object], group["tensorpack"])["path"]): cast(
            dict[str, object], group["tensorpack"]
        )
        for group in groups
    }
    # When: every distinct physical object is authenticated without deduplicating scoped groups.
    size = 0
    for path, reference in objects.items():
        payload = (_calibration_store() / path).read_bytes()
        assert len(payload) == reference["byte_count"]
        assert hashlib.sha256(payload).hexdigest() == reference["sha256"]
        size += len(payload)
    # Then: shared CAS bytes do not merge role/group identity or copy C into the table.
    assert len(objects) == _PHYSICAL_PACKS
    assert size == _PHYSICAL_BYTES
    store = _calibration_store()
    assert {
        path.relative_to(store).as_posix() for path in store.rglob("*") if path.is_file()
    } == set(objects)


@pytest.mark.parametrize(
    "mutation",
    ("missing", "bytes", "symlink"),
    ids=("missing-center", "changed-center-bytes", "symlink-center"),
)
def test_should_refuse_changed_center_custody_when_cached_lookup_previously_succeeded(
    mutation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: exact current table/rule bytes and one actual H1 object in a fresh test-owned root,
    # which holds its own answers, so the answers-root setting must not point elsewhere
    row = _center_row()
    identity = row_identity(row)
    for relative in (
        calibration.CALIBRATION_PATH,
        "spec/decisions/TOL-001.json",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_ROOT / relative).read_bytes())
    groups = cast(list[dict[str, object]], current_document()["center_tensorpacks"])
    reference = cast(dict[str, object], groups[cast(int, row["center_tensorpack"])]["tensorpack"])
    object_relative = Path(CALIBRATION_DATA_ROOT) / cast(str, reference["path"])
    original = _calibration_store() / cast(str, reference["path"])
    target = tmp_path / object_relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(original.read_bytes())
    monkeypatch.delenv("KAMERTON_ANSWERS_ROOT", raising=False)
    scope = current_scope(identity, tmp_path)
    positive = calibration.resolve_calibrated_role(
        scope, identity[4], identity[5], cast(str, row["owning_asset_sha256"])
    )
    assert isinstance(positive, CalibratedRoleTolerance)
    # When: custody or contents change after the first authenticated decode.
    if mutation == "missing":
        target.unlink()
    elif mutation == "bytes":
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(data)
    else:
        target.unlink()
        target.symlink_to(original)
    result = calibration.resolve_calibrated_role(
        scope, identity[4], identity[5], cast(str, row["owning_asset_sha256"])
    )
    # Then: byte-keyed parse caching never accepts unobserved changed files or a new path alias.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_asset_evidence_unavailable"


@pytest.mark.parametrize(
    "mutation",
    (
        "bool-index",
        "negative-index",
        "duplicate",
        "wrong-routing",
        "false-without-gap",
        "extra-field",
        "wrong-schema",
    ),
    ids=(
        "boolean-index",
        "negative-index",
        "duplicate-row",
        "wrong-routing",
        "missing-control-gap",
        "extra-field",
        "wrong-schema",
    ),
)
def test_should_reject_current_metadata_when_closed_schema_members_are_malformed(
    mutation: str,
) -> None:
    # Given: the current format as an isolated parsed-ingress negative control, not a new stamp.
    document = copy.deepcopy(current_document())
    rows = cast(list[dict[str, object]], document["rows"])
    row = next(row for row in rows if row["control_screen_met"])
    # When: one closed-schema identity or control/reference member is corrupted.
    if mutation == "bool-index":
        row["center_tensorpack"] = True
    elif mutation == "negative-index":
        row["center_tensorpack"] = -1
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "wrong-routing":
        row["comparison_id"] = "not-owned"
    elif mutation == "false-without-gap":
        blocked = next(row for row in rows if not row["control_screen_met"])
        blocked["control_gaps"] = []
    elif mutation == "extra-field":
        row["extra"] = "unrecognized"
    else:
        document["schema"] = "unrecognized"
    # Then: the sole current parser refuses, rather than selecting a fallback format.
    with pytest.raises(CanonicalReferenceError):
        registered_calibration_rows(_encoded(document))


@pytest.mark.parametrize(
    "mutation",
    ("group", "path", "size", "record-count"),
    ids=("wrong-group", "unsafe-path", "boolean-extent", "wrong-record-count"),
)
def test_should_refuse_group_or_object_reference_when_center_custody_is_invalid(
    mutation: str,
) -> None:
    # Given: the actual current center group and a separately authored invalid descriptor.
    document = copy.deepcopy(current_document())
    rows = cast(list[dict[str, object]], document["rows"])
    row = next(
        row for row in rows if row["control_screen_met"] and row["center_tensorpack"] is not None
    )
    groups = cast(list[dict[str, object]], document["center_tensorpacks"])
    group = groups[cast(int, row["center_tensorpack"])]
    reference = cast(dict[str, object], group["tensorpack"])
    if mutation == "group":
        group["identity"] = ["wrong"]
    elif mutation == "path":
        reference["path"] = "../outside"
    elif mutation == "size":
        reference["byte_count"] = True
    else:
        group["record_count"] = 0
    parsed = registered_calibration_rows(_encoded(document))
    identity = row_identity(row)
    # When: the binary boundary attempts to materialize that selected role.
    # Then: no unrelated group, path, Boolean extent or inventory can provide H1.
    with pytest.raises(CanonicalReferenceError):
        calibrated_center_record(current_scope(identity), parsed[identity], identity[5])

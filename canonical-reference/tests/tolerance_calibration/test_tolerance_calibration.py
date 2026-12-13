"""Current compact-calibration reader preflight against the exact generated data."""

import hashlib
import json
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest

from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.gradient_row_evidence import GradientRowComparisonDiagnostic
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_asset_records import GraphPhaseToleranceAsset
from kamerton_canonical.diagnostics.tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedRoleIdentity,
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
    calibrated_record_values,
)
from kamerton_canonical.diagnostics.tolerance_contract import _parse_tolerance_json_integer
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.suite.suite_records import encode_case_manifest
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite
from witnesses.tolerance_calibration.tolerance_case_inputs import _canonical_families

_ROOT = Path(__file__).resolve().parents[3]
_SUITE = load_current_witness_suite(_ROOT)
_ROLE_COUNT = 838
_MET_COUNT = 784
_FALSE_COUNT = 54
_BF16_MET_COUNT = 63
_SHARED_CENTER_COUNT = 337
_IDENTITY_PARTS = 6
_ROSTERS = ("1a", "1b", "1-adv", "2a", "2b", "3")


@lru_cache(maxsize=1)
def current_document() -> dict[str, object]:
    """Read the exact shape-approved fixture, not a synthesized admitted registry."""
    raw = (_ROOT / calibration.CALIBRATION_PATH).read_bytes()
    return cast(dict[str, object], json.loads(raw, parse_int=_parse_tolerance_json_integer))


def current_rows() -> list[dict[str, object]]:
    return cast(list[dict[str, object]], current_document()["rows"])


def row_identity(row: dict[str, object]) -> CalibratedRoleIdentity:
    return cast(CalibratedRoleIdentity, tuple(cast(list[str], row["identity"])))


def current_graph_rows(
    scope: CalibratedToleranceScope, stored_names: Collection[str]
) -> dict[str, dict[str, object]]:
    """Join current authored rows to a phase's declared graph operands, never observed verdicts."""
    return {
        row_identity(row)[5]: row
        for row in current_rows()
        if row_identity(row)[:4] == (*scope.case_identity, scope.phase_id)
        and row_identity(row)[5] in stored_names
    }


def assert_current_screen_mix(
    expected: Mapping[str, dict[str, object]], phase: Literal["forward", "backward"]
) -> None:
    """Keep the explicit positive/gap phase expectations shared across actual frontend routes."""
    assert {row["control_screen_met"] for row in expected.values()} == (
        {True, False} if phase == "backward" else {True}
    )


@lru_cache(maxsize=32)
def current_scope(identity: CalibratedRoleIdentity, root: Path = _ROOT) -> CalibratedToleranceScope:
    case = next(
        item
        for item in _SUITE.cases
        if (item.manifest.case_id, item.manifest.roster_id, item.manifest.numeric_mode)
        == identity[:3]
    )
    return CalibratedToleranceScope(
        source_root=root,
        calibration_data_directory=answer_directory(
            root, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=identity[0],
        roster_id=identity[1],
        numeric_mode=identity[2],
        phase_id=identity[3],
        case_manifest_sha256=case.manifest_sha256,
        manifest_payload=encode_case_manifest(case.manifest),
    )


@lru_cache(maxsize=1)
def current_canonical_records() -> dict[CalibratedRoleIdentity, TensorRecord]:
    """Resolve current stored-answer views, including the existing logical Q8 decoder."""
    selected = {row_identity(row) for row in current_rows()}
    result = {}
    for case in _SUITE.cases:
        if case.manifest.numeric_mode not in ("bf16", "fp32"):
            continue
        for index, phase in enumerate(case.phases):
            for family, records in _canonical_families(_SUITE, case, index).items():
                for record in records:
                    identity: CalibratedRoleIdentity = (
                        case.manifest.case_id,
                        case.manifest.roster_id,
                        case.manifest.numeric_mode,
                        phase.phase_id,
                        family,
                        record.name,
                    )
                    if identity in selected:
                        result[identity] = record
    assert set(result) == selected
    return result


@lru_cache(maxsize=32)
def current_graph_asset(digest: str) -> GraphPhaseToleranceAsset:
    reference = next(
        reference
        for case in _SUITE.cases
        for reference in case.manifest.artifacts
        if reference.sha256 == digest
    )
    return decode_tolerance_asset(
        _SUITE.payload(reference),
        expected_byte_count=int(reference.byte_count),
        expected_sha256=digest,
    )


def current_role(row: dict[str, object]) -> CalibratedRoleTolerance:
    identity = row_identity(row)
    result = calibration.resolve_calibrated_role(
        current_scope(identity), identity[4], identity[5], cast(str, row["owning_asset_sha256"])
    )
    assert isinstance(result, CalibratedRoleTolerance), (identity, result)
    return result


def test_should_resolve_all_current_dispositions_when_finite_inventory_is_authenticated() -> None:
    # Given: the full current finite inventory and exact independent per-role screen outcomes.
    rows = current_rows()
    assert len(rows) == len({row_identity(row) for row in rows}) == _ROLE_COUNT
    assert Counter(row_identity(row)[1] for row in rows) == {
        "1a": 17,
        "1b": 16,
        "1-adv": 57,
        "2a": 280,
        "2b": 228,
        "3": 240,
    }
    met = blocked = shared = bf16 = 0
    # When: every direct lookup authenticates the real compact bytes and required H1 packs.
    for row in rows:
        identity = row_identity(row)
        result = calibration.resolve_calibrated_role(
            current_scope(identity), identity[4], identity[5], cast(str, row["owning_asset_sha256"])
        )
        if row["control_screen_met"]:
            assert isinstance(result, CalibratedRoleTolerance), (identity, result)
            canonical = current_canonical_records()[identity]
            assert (result.canonical.name, result.canonical.dtype, result.canonical.shape) == (
                canonical.name,
                canonical.dtype,
                canonical.shape,
            )
            met += 1
            shared += result.center is None
            bf16 += result.canonical.dtype is TensorDType.BF16
        else:
            assert isinstance(result, NoEvidence)
            assert result.reason_id == "calibrated_required_control_evidence"
            assert result.unresolved_requirement_ids[:_IDENTITY_PARTS] == identity
            assert result.unresolved_requirement_ids[_IDENTITY_PARTS:] == tuple(
                cast(list[str], row["control_gaps"])
            )
            blocked += 1
    # Then: every false screen remains explicit, including the original recipe gap.
    assert (met, blocked, shared, bf16) == (
        _MET_COUNT,
        _FALSE_COUNT,
        _SHARED_CENTER_COUNT,
        _BF16_MET_COUNT,
    )


@pytest.mark.parametrize(
    "roster", _ROSTERS, ids=("case-1a", "case-1b", "case-1-adv", "case-2a", "case-2b", "case-3")
)
def test_should_reproduce_every_qualified_positive_when_actual_stored_c_and_owner_are_supplied(
    roster: str,
) -> None:
    # Given: current stored C, with no witness/generator imported by the runtime reader.
    for row in current_rows():
        identity = row_identity(row)
        if identity[1] != roster or not row["control_screen_met"]:
            continue
        role = current_role(row)
        record = current_canonical_records()[identity]
        values, codes = calibrated_record_values(record)
        asset = (
            current_graph_asset(role.owning_asset_sha256)
            if record.dtype is TensorDType.BF16
            else None
        )
        # When: the existing numeric judge receives exactly the original positive C.
        result = calibration.calibrated_tensor_diagnostic(
            role, (values, codes), values, candidate_bf16_codes=codes, owning_asset=asset
        )
        # Then: actual H1 floors, counts and exact/discrete predicates retain the recorded pass.
        assert not isinstance(result, NoEvidence), (identity, result)
        assert result.passed, (identity, result.failure_reason_ids)
        whole = (
            result.whole_tensor if isinstance(result, GradientRowComparisonDiagnostic) else result
        )
        assert isinstance(whole, CalibratedComparisonDiagnostic)
        assert whole.canonical_payload_sha256 == hashlib.sha256(record.payload).hexdigest()
        assert whole.maximum_profile_rms_error == role.maximum_rms_error
        assert whole.maximum_profile_store_error == role.maximum_store_error
        assert whole.storage_floor == role.floor


def test_should_route_stored_head_when_its_actual_owned_comparison_id_is_requested() -> None:
    # Given: stored logits is distinct from the owned output_projection comparison ID.
    row = next(
        row
        for row in current_rows()
        if row_identity(row)[1:] == ("1b", "bf16", "phase01", "graph", "logits")
    )
    role = current_role(row)
    # When: graph routing asks for the authenticated asset's actual ID.
    resolved = calibration.resolve_calibrated_comparisons(
        role.scope, (("graph", "output_projection"),), role.owning_asset_sha256
    )
    # Then: no inverse-name heuristic or diagnostic display name supplies a different role.
    assert not isinstance(resolved, NoEvidence)
    assert resolved["output_projection"] == role


@pytest.mark.parametrize(
    "mutation", ("double", "nonfinite"), ids=("doubled-store", "nonfinite-store")
)
def test_should_reject_wrong_stored_prediction_when_candidate_words_are_corrupted(
    mutation: str,
) -> None:
    # Given: an actual qualified BF16 head and its exact owning discrete asset.
    row = next(
        row
        for row in current_rows()
        if row_identity(row)[1:] == ("1b", "bf16", "phase01", "graph", "logits")
    )
    role = current_role(row)
    record = current_canonical_records()[role.identity]
    canonical, codes = calibrated_record_values(record)
    assert codes is not None
    changed = codes + np.uint16(128) if mutation == "double" else np.full_like(codes, 0x7FC0)
    candidate, candidate_codes = calibrated_record_values(
        replace(record, payload=changed.astype("<u2").tobytes())
    )
    # When: only the candidate words are deliberately corrupted.
    result = calibration.calibrated_tensor_diagnostic(
        role,
        (canonical, codes),
        candidate,
        candidate_bf16_codes=candidate_codes,
        owning_asset=current_graph_asset(role.owning_asset_sha256),
    )
    # Then: a gross or nonfinite wrong answer never becomes a pass.
    assert not isinstance(result, NoEvidence)
    assert not result.passed and result.failure_reason_ids


@pytest.mark.parametrize(
    "mutation", ("word", "dtype", "shape"), ids=("changed-word", "changed-dtype", "changed-shape")
)
def test_should_refuse_wrong_current_c_when_an_h1_alias_would_otherwise_be_used(
    mutation: str,
) -> None:
    # Given: a qualified FP32 stored role and a valid comparison candidate.
    row = next(
        row
        for row in current_rows()
        if row["control_screen_met"]
        and cast(dict[str, object], row["canonical"])["dtype"] == "fp32"
        and len(cast(list[int], cast(dict[str, object], row["canonical"])["shape"])) > 1
    )
    role = current_role(row)
    record = current_canonical_records()[role.identity]
    original, _ = calibrated_record_values(record)
    wrong = original.copy()
    if mutation == "word":
        words = np.frombuffer(record.payload, dtype="<u4").copy()
        words[0] ^= np.uint32(1)
        wrong = np.frombuffer(words.tobytes(), dtype="<f4").reshape(record.shape).astype(np.float64)
    elif mutation == "dtype":
        wrong = wrong.astype(np.float32)
    else:
        wrong = wrong.reshape(-1)
    # When: the canonical argument no longer has the exact stored contract or payload.
    result = calibration.calibrated_tensor_diagnostic(role, (wrong, None), original)
    # Then: canonical authentication refuses before any changed value can recenter the judge.
    assert isinstance(result, NoEvidence)
    assert result.reason_id == "calibrated_canonical_store_identity"


@pytest.mark.parametrize(
    "field",
    ("limit", "floor", "maximum_rms_error", "owning_asset_sha256"),
    ids=("changed-limit", "changed-storage-floor", "changed-rms-bound", "changed-owning-asset"),
)
def test_should_refuse_a_forged_role_even_when_its_values_look_finite(field: str) -> None:
    # Given: the genuine role record is authenticated again at comparison entry.
    row = next(
        row for row in current_rows() if row["control_screen_met"] and row_identity(row)[1] == "1b"
    )
    role = current_role(row)
    forged = {
        "limit": replace(role, limit=role.limit + 1),
        "floor": replace(role, floor=role.floor + 1),
        "maximum_rms_error": replace(role, maximum_rms_error=role.maximum_rms_error + 1),
        "owning_asset_sha256": replace(role, owning_asset_sha256="0" * 64),
    }[field]
    canonical, codes = calibrated_record_values(current_canonical_records()[role.identity])
    # When: an internal-looking immutable record is replaced with different evidence.
    result = calibration.calibrated_tensor_diagnostic(
        forged, (canonical, codes), canonical, candidate_bf16_codes=codes
    )
    # Then: a caller cannot bypass the approved metadata by supplying a forged bound.
    assert isinstance(result, NoEvidence) and result.reason_id == "calibrated_role_record_identity"


def test_should_require_actual_bf16_codes_and_owning_asset_when_identical_c_is_compared() -> None:
    # Given: a qualified BF16 role and its actual positive words.
    row = next(
        row
        for row in current_rows()
        if row["control_screen_met"]
        and cast(dict[str, object], row["canonical"])["dtype"] == "bf16"
    )
    role = current_role(row)
    values, codes = calibrated_record_values(current_canonical_records()[role.identity])
    # When: the caller omits the canonical bits or the actual authenticated owner.
    no_codes = calibration.calibrated_tensor_diagnostic(
        role,
        (values, None),
        values,
        candidate_bf16_codes=codes,
        owning_asset=current_graph_asset(role.owning_asset_sha256),
    )
    no_owner = calibration.calibrated_tensor_diagnostic(
        role, (values, codes), values, candidate_bf16_codes=codes
    )
    # Then: neither missing input can silently choose an analytic or unowned comparator.
    assert (
        isinstance(no_codes, NoEvidence)
        and no_codes.reason_id == "calibrated_canonical_store_identity"
    )
    assert (
        isinstance(no_owner, NoEvidence)
        and no_owner.reason_id == "calibrated_owning_discrete_asset"
    )

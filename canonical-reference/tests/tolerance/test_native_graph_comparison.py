"""Existing-judge native role joins with adjacent controls and no device work."""

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from kamerton_canonical.diagnostics.elementary_envelope import (
    CANONICAL_STRICT_MATH_ROUTE_ID,
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.native_graph_comparison import (
    NativeGraphComparisonArguments,
    compare_native_graph_roles,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.tolerance_comparison_identity import phase_comparison_id
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
)
from tests.tolerance_calibration.test_tolerance_calibration import current_graph_rows
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_ROOT = Path(__file__).resolve().parents[3]
_SUITE = load_current_witness_suite(_ROOT)


def _object(digest: str) -> bytes:
    payload = (
        answer_directory(_ROOT, "docs/evidence/goldens/v1") / "objects/sha256" / digest[:2] / digest
    ).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest
    return payload


def _arguments(
    mode: Literal["fp32", "bf16"],
    phase: Literal["forward", "backward"],
    roster: Literal["1a", "1b"] = "1a",
) -> NativeGraphComparisonArguments:
    case = next(
        item
        for item in _SUITE.cases
        if (item.manifest.case_id, item.manifest.roster_id, item.manifest.numeric_mode)
        == ("case1_benign_graph_v1", roster, mode)
    )
    digest = case.manifest_sha256
    payload = _object(digest)
    manifest = decode_case_manifest(
        payload, expected_byte_count=len(payload), expected_sha256=digest
    )
    artifacts = {item.role: item for item in manifest.artifacts}
    own = artifacts[f"phase01_{phase}_tolerance"]
    asset = decode_tolerance_asset(
        _object(own.sha256), expected_byte_count=int(own.byte_count), expected_sha256=own.sha256
    )
    expected = artifacts[f"phase01_expected_{phase}"]
    payload = _object(expected.sha256)
    records = decode_tensorpack(
        payload,
        expected_sha256=expected.sha256,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(payload),
            maximum_tensor_count=len(payload),
            maximum_total_payload_byte_count=len(payload),
        ),
    )
    return {
        "asset": asset,
        "canonical_records": records,
        "observed_records": records,
        "comparison_ids": {
            item.name: phase_comparison_id(item.name, phase=phase) for item in records
        },
        "scope": CalibratedToleranceScope(
            source_root=_ROOT,
            calibration_data_directory=answer_directory(
                _ROOT, "docs/evidence/goldens/tolerance-calibration"
            ),
            case_id=manifest.case_id,
            roster_id=manifest.roster_id,
            case_manifest_sha256=digest,
            phase_id="phase01",
            numeric_mode=mode,
            manifest_payload=_object(digest),
        ),
        "route_bindings": (),
        "envelope_catalog": canonical_elementary_envelope_catalog(),
    }


@pytest.mark.parametrize(
    "phase", [pytest.param("forward", id="forward"), pytest.param("backward", id="backward")]
)
def test_should_reproduce_current_role_dispositions_when_native_stores_are_joined(
    phase: Literal["forward", "backward"],
) -> None:
    # Given: actual current native stores, owning asset and shape-approved screen outcomes.
    arguments = _arguments("bf16", phase)
    names = {record.name for record in arguments["canonical_records"]}
    expected = {
        name: row["control_screen_met"]
        for name, row in current_graph_rows(arguments["scope"], names).items()
    }
    # When: the one existing judge receives persisted current C and candidate records.
    results = compare_native_graph_roles(**arguments)
    # Then: every met screen reproduces its positive and every explicit gap still refuses.
    assert set(expected) == {item.stored_name for item in results}
    for item in results:
        if expected[item.stored_name]:
            assert not isinstance(item.result, NoEvidence), (item.stored_name, item.result)
            assert item.result.passed, (item.stored_name, item.result.failure_reason_ids)
        else:
            assert isinstance(item.result, NoEvidence)
            assert item.result.reason_id == "calibrated_required_control_evidence"


@pytest.mark.parametrize(
    "phase",
    [
        pytest.param("forward", id="forward-effective-bound"),
        pytest.param("backward", id="backward-effective-bound"),
    ],
)
def test_should_refuse_unbound_elementary_routes_when_fp32_reference_is_identical(
    phase: Literal["forward", "backward"],
) -> None:
    # Given: a correct FP32 stored answer, but no admitted CubeCL/HIP route bindings.
    arguments = _arguments("fp32", phase)
    # When: the unselected-role path reaches effective-bound resolution.
    results = compare_native_graph_roles(**arguments)
    # Then: matching bytes cannot borrow the canonical seed envelope or become numerical PASS.
    assert results
    assert all(type(item.result) is NoEvidence for item in results)
    for item in results:
        assert type(item.result) is NoEvidence
        assert item.result.unresolved_requirement_ids


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing", id="missing-role"),
        pytest.param("extra", id="extra-role"),
        pytest.param("duplicate", id="duplicate-role"),
        pytest.param("shape", id="wrong-shape"),
        pytest.param("dtype", id="wrong-storage-dtype"),
    ],
)
def test_should_refuse_physical_role_substitution_when_observation_contract_differs(
    mutation: str,
) -> None:
    # Given: a valid BF16 forward reference and one independently altered observation contract.
    arguments = _arguments("bf16", "forward")
    records = arguments["observed_records"]
    record = records[0]
    if mutation == "missing":
        observed = records[1:]
    elif mutation == "extra":
        observed = (*records, replace(record, name="foreign_role"))
    elif mutation == "duplicate":
        observed = (*records, record)
    elif mutation == "shape":
        # Deliberate violation: preserve the 4*64 elements while contradicting physical shape.
        observed = (replace(record, shape=(1, 256)), *records[1:])
    else:
        # Contract: BF16 bit patterns widen into the high 16 bits of binary32 without rounding.
        codes = np.frombuffer(record.payload, dtype="<u2")
        payload = (codes.astype(np.uint32) << 16).view(np.float32).tobytes()
        observed = (replace(record, dtype=TensorDType.FP32, payload=payload), *records[1:])
    arguments["observed_records"] = observed
    # When: the existing canonical adapter joins name, shape and physical dtype before judging.
    # Then: no numerical allowance admits a missing, repeated or substituted stored role.
    with pytest.raises(CanonicalReferenceError, match=r"role|dtype or shape"):
        compare_native_graph_roles(**arguments)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("double", id="gross-wrong-answer"),
        pytest.param("nonfinite", id="nonfinite-answer"),
    ],
)
def test_should_reject_wrong_prediction_when_existing_admitted_role_is_corrupted(
    mutation: str,
) -> None:
    # Given: a current qualified head and one gross or nonfinite wrong answer.
    arguments = _arguments("bf16", "forward", "1b")
    changed = []
    for record in arguments["observed_records"]:
        candidate = record
        if record.name == "logits":
            codes = np.frombuffer(record.payload, dtype="<u2").copy()
            # Deliberate violations: one BF16 exponent step doubles finite values;
            # 0x7FC0 is the BF16 quiet-NaN encoding. Neither is a fitted allowance.
            codes = codes + 128 if mutation == "double" else np.full_like(codes, 0x7FC0)
            candidate = replace(record, payload=codes.astype("<u2").tobytes())
        changed.append(candidate)
    arguments["observed_records"] = tuple(changed)
    # When: the unchanged existing calibrated predicate sees the altered candidate only.
    results = compare_native_graph_roles(**arguments)
    # Then: the named prediction fails without adjusting bounds or hiding it in an aggregate.
    result = next(item.result for item in results if item.stored_name == "logits")
    assert type(result) is not NoEvidence
    assert not result.passed
    assert result.failure_reason_ids


def test_should_keep_selected_refusals_when_calibration_evidence_is_absent(tmp_path: Path) -> None:
    # Given: selected BF16 roles with a source root lacking the authenticated governing assets.
    arguments = _arguments("bf16", "forward")
    arguments["scope"] = replace(arguments["scope"], source_root=tmp_path)
    # When: calibrated resolution refuses missing evidence rather than using effective bounds.
    results = compare_native_graph_roles(**arguments)
    # Then: every required role remains explicitly unqualified, even for byte-identical answers.
    assert all(type(item.result) is NoEvidence for item in results)
    for item in results:
        assert type(item.result) is NoEvidence
        assert item.result.reason_id == "calibrated_asset_evidence_unavailable"


@pytest.mark.parametrize(
    "mutation,message",
    [
        pytest.param("empty", "inventory is empty", id="empty-observation"),
        pytest.param("empty-payload", "role is invalid", id="empty-store"),
        pytest.param("uint8", "storage dtype differs", id="nonfloating-store"),
        pytest.param("mode", "asset numeric mode differs", id="scope-mode-mismatch"),
    ],
)
def test_should_refuse_numerical_judgment_when_native_inventory_or_scope_is_unusable(
    mutation: str, message: str
) -> None:
    # Given: a real retained BF16 reference and one unusable native observation or scope.
    arguments = _arguments("bf16", "forward")
    record = arguments["observed_records"][0]
    if mutation == "empty":
        arguments["observed_records"] = ()
    elif mutation == "empty-payload":
        # Negative control: corrupt an already validated frozen record after construction.
        corrupted = replace(record)
        object.__setattr__(corrupted, "payload", b"")
        arguments["observed_records"] = (corrupted,)
    elif mutation == "uint8":
        arguments["observed_records"] = (
            TensorRecord(name=record.name, dtype=TensorDType.UINT8, shape=(1,), payload=b"x"),
        )
    else:
        arguments["scope"] = _arguments("fp32", "forward")["scope"]
    # When: the persisted roles are submitted to the native graph judge.
    # Then: numerical tolerances cannot rescue malformed inventory or mismatched mode.
    with pytest.raises(CanonicalReferenceError, match=message):
        compare_native_graph_roles(**arguments)


def test_should_preserve_unresolved_functions_when_a_catalog_only_covers_some_routes() -> None:
    # Given: actual FP32 canonical observations and every generated elementary requirement.
    arguments = _arguments("fp32", "forward")
    arguments["route_bindings"] = tuple(
        ElementaryRouteBinding(
            requirement_id=requirement.requirement_id,
            catalog_route_id=CANONICAL_STRICT_MATH_ROUTE_ID,
        )
        for requirement in arguments["asset"].route_envelope_requirements
    )
    # When: the canonical route's own admitted catalog is supplied for canonical stores only.
    results = compare_native_graph_roles(**arguments)
    # Then: the catalog's division/sqrt coverage cannot establish missing exp/reciprocal bounds.
    assert len(results) == len(arguments["canonical_records"])
    for item in results:
        assert type(item.result) is NoEvidence
        assert item.result.reason_id == "unresolved_elementary_function_envelope"
        assert item.result.unresolved_requirement_ids
        assert all("sqrt" not in name for name in item.result.unresolved_requirement_ids)

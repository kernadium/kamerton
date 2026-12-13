"""Canonical-suite custody controls for the single stored optimizer judge owner."""

import dataclasses
import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal, Unpack, cast

import numpy as np
import pytest
import rfc8785

from kamerton_canonical.diagnostics.tolerance_calibration import (
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
)
from kamerton_canonical.diagnostics.tolerance_comparison import ToleranceComparisonResult
from kamerton_canonical.diagnostics.tolerance_numeric import NumericComparisonDiagnostic
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.optimizer.tolerance import tolerance_comparison
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import (
    OptimizerApplyComparisonArguments,
    OptimizerApplyRoleComparison,
    _RoleResolution,
)
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.optimizer_composition import optimizer_stored_comparison
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    _RunnerComparisonArguments,
    compare_optimizer_apply,
    compare_optimizer_apply_roles,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    compare_stored_optimizer_apply,
    compare_stored_optimizer_case,
    compare_stored_optimizer_case_roles,
    optimizer_configuration,
    stored_optimizer_members,
    stored_optimizer_result,
)
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.optimizer_tolerance.test_optimizer_tolerance_comparison import _context
from tests.tolerance.test_native_graph_comparison import _arguments as _graph_arguments
from tests.tolerance.test_native_graph_comparison import _object
from witnesses.pytorch_witnesses.pytorch_suite import load_current_witness_suite

_ROOT = Path(__file__).resolve().parents[3]


def _selection(
    roster: Literal["2a", "3"] = "2a",
    mode: Literal["bf16", "fp32"] = "bf16",
    *,
    phase_id: str = "apply01",
) -> tuple[CalibratedToleranceScope, Callable[[str], bytes]]:
    suite = load_current_witness_suite(_ROOT)
    case_id = "adamw32_four_apply_v1" if roster == "2a" else "hybrid_q8_four_apply_v1"
    case = next(
        case
        for case in suite.cases
        if (case.manifest.case_id, case.manifest.roster_id, case.manifest.numeric_mode)
        == (case_id, roster, mode)
    )
    digest = case.manifest_sha256
    payload = _object(digest)
    manifest = decode_case_manifest(
        payload, expected_byte_count=len(payload), expected_sha256=digest
    )
    artifacts = {item.role: item for item in manifest.artifacts}

    def read_artifact(role: str) -> bytes:
        reference = artifacts[role]
        result = _object(reference.sha256)
        assert len(result) == int(reference.byte_count)
        return result

    return CalibratedToleranceScope(
        source_root=_ROOT,
        calibration_data_directory=answer_directory(
            _ROOT, "docs/evidence/goldens/tolerance-calibration"
        ),
        case_id=manifest.case_id,
        roster_id=manifest.roster_id,
        case_manifest_sha256=digest,
        phase_id=phase_id,
        numeric_mode=manifest.numeric_mode,
        manifest_payload=payload,
    ), read_artifact


@pytest.mark.parametrize(
    "roster,mode",
    [
        pytest.param("2a", "bf16", id="bf16-adamw32"),
        pytest.param("3", "bf16", id="bf16-hybrid"),
        pytest.param("2a", "fp32", id="fp32-adamw32"),
        pytest.param("3", "fp32", id="fp32-hybrid"),
    ],
)
def test_should_preserve_original_state_and_verdict_when_selected_case_joins(
    roster: Literal["2a", "3"],
    mode: Literal["bf16", "fp32"],
) -> None:
    # Given: authenticated existing case artifacts, not an engine numerical observation.
    scope, read_artifact = _selection(roster, mode)
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    configuration = read_artifact("configuration")
    asset = read_artifact(scope.phase_id + "_optimizer_tolerance")
    # When: both canonical entry points load the actual four-member checkpoint.
    loaded, descriptor = stored_optimizer_result(configuration, members)
    selected = compare_stored_optimizer_case(
        read_artifact=read_artifact, observed=members, scope=scope
    )
    direct = compare_stored_optimizer_apply(
        configuration_payload=configuration,
        expected=members,
        observed=members,
        asset_payload=asset,
        asset_sha256=hashlib.sha256(asset).hexdigest(),
        scope=scope,
    )
    # Then: custody and the calibrated or unbound-FP32 verdict agree without borrowing routes.
    assert loaded.optimizer_state.parameter_generation_id == descriptor.parameter_generation_id
    assert all(
        tensor.dtype == np.dtype(np.float32) for tensor in loaded.parameter_registry.values()
    )
    assert selected == direct
    assert selected["manifest_sha256"] == scope.case_manifest_sha256
    verdict = cast(dict[str, object], selected["result"])
    assert verdict["status"] == ("pass" if mode == "bf16" else "no_evidence")
    if mode == "fp32":
        assert verdict["reason_id"]


def test_should_preserve_whole_refusal_when_stored_roles_report_independent_passes() -> None:
    # Given: an authenticated BF16 phase (2a/apply04) mixing checked and no_evidence roles.
    scope, read_artifact = _selection("2a", "bf16", phase_id="apply04")
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    whole = compare_stored_optimizer_case(
        read_artifact=read_artifact, observed=members, scope=scope
    )
    # When: The public stored per-role entry shares the same assembly and canonical judge.
    partial = compare_stored_optimizer_case_roles(
        read_artifact=read_artifact, observed=members, scope=scope, route_bindings=()
    )
    # Then: Partial passing diagnostics cannot replace the original global refusal.
    assert dataclasses.asdict(partial.whole_asset_result) == whole["result"]
    assert partial.whole_asset_result.status == "no_evidence"
    assert any(
        isinstance(row, NumericComparisonDiagnostic) and row.passed
        for _, row in partial.comparisons
    )


def test_should_forward_actual_bindings_when_stored_role_entry_is_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A selected case and explicit canonical test-route bindings, not Mojo qualification.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    bindings = _context(q8=False)[4]
    original = compare_optimizer_apply_roles
    received: list[tuple[ElementaryRouteBinding, ...]] = []

    def observe_bindings(
        **arguments: Unpack[_RunnerComparisonArguments],
    ) -> OptimizerApplyRoleComparison:
        received.append(arguments["route_bindings"])
        return original(**arguments)

    monkeypatch.setattr(
        optimizer_stored_comparison, "compare_optimizer_apply_roles", observe_bindings
    )
    # When: The public stored role entry passes the caller's actual bindings to the runner.
    compare_stored_optimizer_case_roles(
        read_artifact=read_artifact, observed=members, scope=scope, route_bindings=bindings
    )
    # Then: No empty default, canonical substitute or differently selected route is supplied.
    assert received == [bindings]


def test_should_ignore_analytic_bounds_when_stored_roles_are_calibrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: The existing BF16 calibration and its independently unresolved analytic roles.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    original = tolerance_comparison._resolve_roles
    baseline = compare_stored_optimizer_case_roles(
        read_artifact=read_artifact, observed=members, scope=scope, route_bindings=()
    )
    removed: list[str] = []

    def omit_unused_bounds(
        arguments: OptimizerApplyComparisonArguments,
    ) -> _RoleResolution | NoEvidence:
        result = original(arguments)
        assert isinstance(result, _RoleResolution)
        unused = {
            name
            for name, role in result.calibrated.items()
            if isinstance(role, CalibratedRoleTolerance)
        }
        removed.extend(sorted(unused))
        return replace(
            result,
            bounds={name: value for name, value in result.bounds.items() if name not in unused},
        )

    monkeypatch.setattr(tolerance_comparison, "_resolve_roles", omit_unused_bounds)
    # When: Calibrated roles have no unused analytic-bound entries to consult.
    observed = compare_stored_optimizer_case_roles(
        read_artifact=read_artifact, observed=members, scope=scope, route_bindings=()
    )
    # Then: Every role and the global refusal stay identical under the existing predicates.
    assert removed
    assert observed == baseline


@pytest.mark.parametrize(
    "member",
    [pytest.param("state", id="changed-state"), pytest.param("ledger", id="changed-ledger")],
)
def test_should_refuse_changed_component_when_original_descriptor_is_retained(member: str) -> None:
    # Given: individually readable component bytes changed under the original descriptor.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    members[member] += b" "
    # When: canonical state loading authenticates all descriptor-bound members.
    with pytest.raises((CanonicalReferenceError, OptimizerError), match="mismatch") as refusal:
        stored_optimizer_result(read_artifact("configuration"), members)
    # Then: inner component identity, not an outer filename, refuses the changed store.
    assert refusal.match("mismatch")


def test_should_transport_planted_output_when_valid_tensorpack_changes_master_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid newly encoded output pack with one finite master weight changed.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    records = stored_tensor_records(members["parameters"])
    selected = next(record for record in records if record.name == "output_projection.weight")
    changed = np.frombuffer(selected.payload, dtype="<f4").copy()
    changed[0] += np.float32(1.0)
    planted = replace(selected, payload=changed.tobytes())
    members["parameters"] = encode_tensorpack(
        tuple(planted if record.name == selected.name else record for record in records)
    )
    assert stored_tensor_records(members["parameters"]) != records
    original_judge = compare_optimizer_apply
    observed_candidates: list[np.ndarray] = []

    def record_actual_candidate(
        **arguments: Unpack[_RunnerComparisonArguments],
    ) -> ToleranceComparisonResult:
        candidate = arguments["candidate"].parameter_registry[selected.name]
        golden = arguments["golden"].parameter_registry[selected.name]
        assert not np.array_equal(candidate, golden)
        observed_candidates.append(candidate.copy())
        return original_judge(**arguments)

    monkeypatch.setattr(
        optimizer_stored_comparison, "compare_optimizer_apply", record_actual_candidate
    )
    # When: the selected-case transport calls the unchanged judge with that planted output.
    result = compare_stored_optimizer_case(
        read_artifact=read_artifact, observed=members, scope=scope
    )
    # Then: actual changed masters reach the judge and fail the calibrated optimizer check.
    assert len(observed_candidates) == 1
    np.testing.assert_array_equal(observed_candidates[0].reshape(-1), changed)
    assert cast(dict[str, object], result["result"])["status"] == "fail"


def test_should_refuse_planted_output_when_valid_pack_has_wrong_parameter_shape() -> None:
    # Given: a readable output pack whose master weight has a planted wrong rank.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    records = stored_tensor_records(members["parameters"])
    selected = next(record for record in records if record.name == "output_projection.weight")
    planted = replace(selected, shape=(len(selected.payload) // 4,))
    assert planted.shape != selected.shape
    members["parameters"] = encode_tensorpack(
        tuple(planted if record.name == selected.name else record for record in records)
    )
    assert stored_tensor_records(members["parameters"]) != records
    # When: the case transport loads actual parameters under the selected graph authority.
    with pytest.raises(CanonicalReferenceError, match="wrong TensorPack dtype or shape") as refusal:
        compare_stored_optimizer_case(read_artifact=read_artifact, observed=members, scope=scope)
    # Then: the planted output is refused, without manufacturing a numerical tolerance verdict.
    assert refusal.match("wrong TensorPack dtype or shape")


@pytest.mark.parametrize(
    "kind", [pytest.param("missing", id="missing-ledger"), pytest.param("extra", id="extra-member")]
)
def test_should_refuse_member_closure_when_direct_loader_receives_wrong_inventory(
    kind: str,
) -> None:
    # Given: a selected state with one member omitted or an unrelated extra member.
    scope, read_artifact = _selection()
    members = stored_optimizer_members(scope.phase_id, read_artifact)
    if kind == "missing":
        members.pop("ledger")
    else:
        members["unrelated"] = b"not an optimizer member"
    # When: the standalone shared loader checks its own closed inventory.
    with pytest.raises(ValueError, match="member closure differs") as refusal:
        stored_optimizer_result(read_artifact("configuration"), members)
    # Then: the canonical API does not rely solely on a caller's custody guard.
    assert refusal.match("member closure differs")


def test_should_refuse_graph_only_configuration_when_training_authority_is_absent() -> None:
    # Given: authenticated configuration bytes with no optimizer selection.
    _, read_artifact = _selection()
    document = json.loads(read_artifact("configuration"))
    document["optimizer_configuration"] = None
    payload = rfc8785.dumps(document)
    # When: the shared existing training-configuration owner authenticates the selection.
    with pytest.raises(ValueError, match="requires a training ConfigurationRecord") as refusal:
        optimizer_configuration(payload)
    # Then: an observed state cannot supply missing optimizer authority.
    assert refusal.match("requires a training ConfigurationRecord")


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("members", id="standalone-members"),
        pytest.param("case", id="case-join"),
        pytest.param("bytes", id="byte-comparison"),
    ],
)
def test_should_refuse_phase_before_any_read_when_direct_selection_is_not_an_apply(
    entry: str,
) -> None:
    # Given: a nonapply scope and a reader which must not select any retained artifact.
    invalid = _graph_arguments("bf16", "forward")["scope"]

    def forbidden_reader(role: str) -> bytes:
        pytest.fail("unexpected artifact selection: " + role)

    # When: either standalone selection API admits the supplied phase.
    with pytest.raises(ValueError, match="selected optimizer phase differs") as refusal:
        if entry == "members":
            stored_optimizer_members(invalid.phase_id, forbidden_reader)
        elif entry == "case":
            compare_stored_optimizer_case(
                read_artifact=forbidden_reader, observed={}, scope=invalid
            )
        else:
            compare_stored_optimizer_apply(
                configuration_payload=b"",
                expected={},
                observed={},
                asset_payload=b"",
                asset_sha256="0" * 64,
                scope=invalid,
            )
    # Then: no wrong tolerance or four-member role is read before refusal.
    assert refusal.match("selected optimizer phase differs")


@pytest.mark.parametrize(
    "field",
    [pytest.param("scope", id="missing-scope"), pytest.param("unknown", id="extra-authority")],
)
def test_should_refuse_argument_closure_when_byte_comparison_is_called_dynamically(
    field: str,
) -> None:
    # Given: an incomplete or extra keyword authority before any stored payload is loaded.
    arguments: dict[str, object] = {
        "configuration_payload": b"",
        "expected": {},
        "observed": {},
        "asset_payload": b"",
        "asset_sha256": "0" * 64,
        "scope": None,
    }
    if field == "unknown":
        arguments[field] = None
    else:
        arguments.pop(field)
    invoke: Callable[..., object] = compare_stored_optimizer_apply
    # When: a transport supplies that invalid keyword closure to the canonical entry.
    with pytest.raises(ValueError, match="arguments are incomplete or unknown") as refusal:
        invoke(**arguments)
    # Then: custody fails before payload decoding or numerical comparison.
    assert refusal.match("arguments are incomplete or unknown")

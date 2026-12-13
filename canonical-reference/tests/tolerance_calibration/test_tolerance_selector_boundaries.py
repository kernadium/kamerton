"""Full-selector and native-judge boundaries against calibrated screen outcomes."""

import copy
import hashlib
import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import pytest

from kamerton_canonical.diagnostics import gradient_row_evidence as rows
from kamerton_canonical.diagnostics import tolerance_calibration as calibration
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import encode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_resolution import NoEvidence
from kamerton_canonical.tensorpack import TensorPackResourceBudget, encode_tensorpack
from tests.tolerance.test_native_graph_comparison import _arguments
from tests.tolerance.tolerance_test_support import assert_unlisted_tuple_is_analytic
from tests.tolerance_calibration.test_tolerance_calibration import (
    assert_current_screen_mix,
    current_graph_rows,
    row_identity,
)
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope

_ROOT = Path(__file__).resolve().parents[3]


def test_should_keep_unlisted_phase_analytic_when_other_phases_of_the_case_are_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an explicit selector-unit specimen, not a claimed stamped production policy.
    scope = _scope("2a")
    installed = rows.comparison_policy(_ROOT)
    policy = copy.deepcopy(dict(installed))
    normative = cast(dict[str, object], policy["normative_value"])
    selected = cast(dict[str, object], normative["scope"])
    selected["calibrated_inventory"] = [
        identity
        for identity in cast(list[list[str]], selected["calibrated_inventory"])
        if identity[:4] != [*scope.case_identity, scope.phase_id]
    ]

    def specimen_policy(_root: Path) -> Mapping[str, object]:
        return policy

    monkeypatch.setattr(rows, "comparison_policy", specimen_policy)
    monkeypatch.setattr(calibration, "comparison_policy", specimen_policy)
    name = "blocks.00000000.up_projection.weight"
    # When: the shared check queries exact stored/comparison tuples for the omitted phase.
    # Then: another selected phase cannot turn this finite-selector omission into a refusal.
    assert_unlisted_tuple_is_analytic(scope, name)


@pytest.mark.parametrize("phase", ("forward", "backward"), ids=("forward", "backward"))
def test_should_report_calibration_gaps_even_when_native_graph_tensor_bytes_match(
    phase: Literal["forward", "backward"],
) -> None:
    # Given: current authenticated benign BF16 stores and their exact screen outcomes.
    arguments = _arguments("bf16", phase)
    names = {record.name for record in arguments["canonical_records"]}
    expected = current_graph_rows(arguments["scope"], names)
    # When: the native graph checker grades byte-identical answers against the calibration rows.
    actual = compare_native_graph_roles(**arguments)
    # Then: qualified positives pass; every explicit gap refuses with its identity and causes.
    assert set(expected) == {role.stored_name for role in actual}
    assert_current_screen_mix(expected, phase)
    for role in actual:
        row = expected[role.stored_name]
        if row["control_screen_met"]:
            assert not isinstance(role.result, NoEvidence)
            assert role.result.passed
        else:
            assert isinstance(role.result, NoEvidence)
            assert role.result.reason_id == "calibrated_required_control_evidence"
            assert role.result.unresolved_requirement_ids == (
                *row_identity(row),
                *cast(list[str], row["control_gaps"]),
            )


@pytest.mark.parametrize("phase", ("forward", "backward"), ids=("forward", "backward"))
def test_should_report_each_calibrated_outcome_when_the_shared_graph_checker_compares(
    phase: Literal["forward", "backward"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real checking-only shared consumer and unchanged authenticated stored operands.
    monkeypatch.syspath_prepend(str(_ROOT / "src/python/shared/src"))
    shared = importlib.import_module("kamerton_python_shared.selftest.graph_comparison")
    assert (
        shared.phase_comparison_id
        is importlib.import_module(
            "kamerton_canonical.diagnostics.tolerance_comparison_identity"
        ).phase_comparison_id
    )
    arguments = _arguments("bf16", phase)
    expected = {
        arguments["comparison_ids"][name]: row
        for name, row in current_graph_rows(arguments["scope"], arguments["comparison_ids"]).items()
    }
    pack = encode_tensorpack(arguments["canonical_records"])
    tolerance = encode_tolerance_asset(arguments["asset"])
    # When: the shared entry grades exact stored answers against the current calibration.
    actual = shared.judge_graph_capture(
        phase=phase,
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(pack),
            maximum_tensor_count=len(pack),
            maximum_total_payload_byte_count=len(pack),
        ),
        golden=pack,
        golden_sha256=hashlib.sha256(pack).hexdigest(),
        candidate=pack,
        candidate_sha256=hashlib.sha256(pack).hexdigest(),
        tolerance=tolerance,
        tolerance_sha256=hashlib.sha256(tolerance).hexdigest(),
        route_bindings=arguments["route_bindings"],
        catalog=arguments["envelope_catalog"],
        scope=arguments["scope"],
    )
    # Then: mapper identities, qualified positives and each explicit refusal survive the wire.
    assert set(expected) == {name for name, _payload in actual}
    assert_current_screen_mix(expected, phase)
    for name, payload in actual:
        result = json.loads(payload)
        row = expected[name]
        if row["control_screen_met"]:
            assert result["status"] == "pass"
            assert result["comparisons"][0]["comparison_id"] == name
            assert result["comparisons"][0]["passed"] is True
        else:
            assert result["status"] == "no_evidence"
            assert result["reason_id"] == "calibrated_required_control_evidence"
            assert result["detail_ids"] == [
                *row_identity(row),
                *cast(list[str], row["control_gaps"]),
            ]

"""Partial optimizer diagnostics never widen whole-asset acceptance."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_calibration import (
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
    resolve_calibrated_comparisons,
)
from kamerton_canonical.diagnostics.tolerance_numeric import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonVerdict,
)
from kamerton_canonical.diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance import tolerance_comparison
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    encode_optimizer_tolerance_asset,
    optimizer_tolerance_asset_sha256,
)
from kamerton_canonical.optimizer.tolerance.tolerance_comparison import (
    OptimizerApplyComparisonArguments,
    compare_optimizer_apply,
    compare_optimizer_apply_roles,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.optimizer_tolerance.test_optimizer_tolerance_comparison import (
    Context,
    _context,
    _with_parameters,
)
from tests.tolerance_calibration.test_tolerance_scope_authentication import _scope


@pytest.fixture(scope="module")
def context() -> Context:
    return _context(q8=False)


def _arguments(context: Context) -> OptimizerApplyComparisonArguments:
    graph, optimizer, golden, asset, bindings = context
    return {
        "parameter_plan": plan_parameter_shapes(graph),
        "optimizer": optimizer,
        "golden": golden,
        "candidate": golden,
        "asset": asset,
        "route_bindings": bindings,
        "envelope_catalog": canonical_elementary_envelope_catalog(),
        "parameter_registry_port": canonical_optimizer_parameter_registry_port(),
    }


def test_should_keep_global_no_evidence_when_independent_roles_pass(context: Context) -> None:
    # Given: One missing actual route binding, with independent moment/cohort inputs.
    arguments = _arguments(context)
    arguments["route_bindings"] = arguments["route_bindings"][:-1]
    # When: The public role API retains independent diagnostics.
    result = compare_optimizer_apply_roles(**arguments)
    # Then: Passing rows cannot replace the unchanged global envelope refusal.
    assert result.whole_asset_result == compare_optimizer_apply(**arguments)
    assert isinstance(result.whole_asset_result, ComparisonNoEvidence)
    assert result.whole_asset_result.reason_id == "unresolved_elementary_function_envelope"
    assert any(
        isinstance(row, NumericComparisonDiagnostic) and row.passed for _, row in result.comparisons
    )
    missing = [(name, row) for name, row in result.comparisons if isinstance(row, NoEvidence)]
    assert len(missing) == 1
    assert missing[0][1].unresolved_requirement_ids == result.whole_asset_result.detail_ids


@pytest.mark.parametrize(
    "collect_partial",
    [pytest.param(False, id="whole-asset-stop"), pytest.param(True, id="partial")],
)
def test_should_fail_the_existing_predicate_when_one_observed_master_is_wrong(
    context: Context, collect_partial: bool
) -> None:
    # Given: A finite wrong stored parameter with all actual route prerequisites bound.
    arguments = _arguments(context)
    name = "output_projection.weight"
    value = arguments["golden"].parameter_registry[name].copy()
    value[0, 0] = np.float32(1.0e20)
    arguments["candidate"] = _with_parameters(arguments["golden"], name, value)
    # When: Both collection modes use the one canonical role judge.
    result = compare_optimizer_apply_roles(collect_partial=collect_partial, **arguments)
    # Then: Whole-asset failure and the existing normwise reason remain exact.
    assert result.whole_asset_result == compare_optimizer_apply(**arguments)
    assert isinstance(result.whole_asset_result, ToleranceComparisonVerdict)
    assert result.whole_asset_result.status == "fail"
    row = dict(result.comparisons)[name + ".master_parameter"]
    assert isinstance(row, NumericComparisonDiagnostic)
    assert row.failure_reason_ids == ("normwise_limit",)


def test_should_retain_exact_count_failure_when_candidate_ages_differ(context: Context) -> None:
    # Given: Candidate ages differ by one diagnostic update from the authenticated golden.
    arguments = _arguments(context)
    state = arguments["golden"].optimizer_state
    arguments["candidate"] = replace(
        arguments["golden"],
        optimizer_state=replace(
            state,
            cohort_ages=replace(state.cohort_ages, update_count=state.cohort_ages.update_count + 1),
        ),
    )
    # When: The public judge compares actual ages, not merely the retained asset literal.
    result = compare_optimizer_apply_roles(**arguments)
    # Then: Per-role numeric passes cannot erase the exact-count failure.
    assert result.exact_failure_reason_ids == ("exact_update_count",)
    assert result.whole_asset_result == compare_optimizer_apply(**arguments)
    assert result.whole_asset_result.status == "fail"


@pytest.mark.parametrize(
    "collect_partial",
    [pytest.param(False, id="whole-asset-stop"), pytest.param(True, id="partial")],
)
def test_should_refuse_asset_count_when_authenticated_golden_ages_disagree(
    context: Context, collect_partial: bool
) -> None:
    # Given: The selected tolerance asset carries a count unlike its golden state.
    arguments = _arguments(context)
    arguments["asset"] = replace(
        arguments["asset"], exact_update_count=arguments["asset"].exact_update_count + 1
    )
    # When: Either collection mode enters the shared authenticated state boundary.
    with pytest.raises(CanonicalReferenceError, match="disagrees with its golden state") as refusal:
        compare_optimizer_apply_roles(collect_partial=collect_partial, **arguments)
    # Then: Partial diagnostics never bypass golden ages validation.
    assert refusal.match("disagrees with its golden state")


def test_should_skip_invalid_dependent_bindings_when_whole_asset_calibration_refuses(
    context: Context, tmp_path: Path
) -> None:
    # Given: Required calibration evidence is absent and later route bindings are invalid.
    arguments = _arguments(context)
    arguments["calibrated_scope"] = replace(_scope("1-adv"), source_root=tmp_path)
    arguments["route_bindings"] = (cast(ElementaryRouteBinding, object()),)
    # When: Whole-asset comparison and explicit no-partial collection stop at the first refusal.
    result = compare_optimizer_apply_roles(collect_partial=False, **arguments)
    # Then: Neither validates descendants or fabricates a numeric result after that refusal.
    assert result.whole_asset_result == compare_optimizer_apply(**arguments)
    assert isinstance(result.whole_asset_result, ComparisonNoEvidence)
    assert result.whole_asset_result.reason_id == "calibrated_asset_evidence_unavailable"
    assert result.comparisons == ()


def test_should_refuse_malformed_dependent_bindings_when_partial_collection_needs_them(
    context: Context,
) -> None:
    # Given: A valid asset with an invalid actual route binding rather than missing evidence.
    arguments = _arguments(context)
    arguments["route_bindings"] = (cast(ElementaryRouteBinding, object()),)
    # When: Partial collection reaches the existing binding validator.
    with pytest.raises(CanonicalReferenceError, match="exact record type") as refusal:
        compare_optimizer_apply_roles(**arguments)
    # Then: Invalid dependent inputs are refused rather than converted to passing rows.
    assert refusal.match("exact record type")


def test_should_bind_encoded_asset_digest_when_calibration_is_resolved(
    context: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: One parsed asset and the existing canonical calibration resolver.
    arguments = _arguments(context)
    original = resolve_calibrated_comparisons
    digests: list[str] = []

    def observed_resolution(
        scope: CalibratedToleranceScope | None, roles: tuple[tuple[str, str], ...], digest: str
    ) -> Mapping[str, CalibratedRoleTolerance | None] | NoEvidence:
        digests.append(digest)
        return original(scope, roles, digest)

    monkeypatch.setattr(tolerance_comparison, "resolve_calibrated_comparisons", observed_resolution)
    # When: The public judge resolves calibration for the whole selected asset.
    result = compare_optimizer_apply_roles(**arguments)
    # Then: The digest binds canonical encoded bytes, never an external transport reference.
    assert result.whole_asset_result.status == "pass"
    assert digests == [
        optimizer_tolerance_asset_sha256(encode_optimizer_tolerance_asset(arguments["asset"]))
    ]

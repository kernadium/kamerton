"""Host fail-closed contract tests for shared raw diagnostic snapshot values and reset planning."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, cast

import pytest
from kamerton_python_shared.diagnostics.raw.contracts import (
    DiagnosticEvidenceDisposition,
    DiagnosticInspection,
    DiagnosticLevel,
    DiagnosticMetric,
    DiagnosticSubjectId,
    DiagnosticUnavailableReason,
    DiagnosticUnavailableReasonCode,
)
from kamerton_python_shared.diagnostics.raw.errors import DiagnosticError
from kamerton_python_shared.diagnostics.raw.identities import inspection_identity
from kamerton_python_shared.diagnostics.raw.registry import fields_for
from kamerton_python_shared.diagnostics.raw.reset_plan import (
    DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
    DiagnosticResetPlanRequest,
    propose_reset_plan,
    require_neuron_coordinate,
    require_reset_plan_selections,
    select_reset_coordinates,
)
from kamerton_python_shared.diagnostics.raw.snapshot_values import (
    ImmutableNumericSeriesValues,
    matrix_value_at,
    matrix_values_match,
    require_numeric_series_values,
    require_optimizer_snapshot_values,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


@dataclass(frozen=True, slots=True)
class _Series(ImmutableNumericSeriesValues):
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _OptSnapshot:
    first_moment: _Series
    second_moment: _Series
    first_beta_product: _Series
    second_beta_product: _Series
    uses_blockwise_q8: bool


def _valid_inspection() -> DiagnosticInspection:
    metric = DiagnosticMetric(
        subject_id=DiagnosticSubjectId(DiagnosticLevel.PER_NEURON, 0, 1),
        field=fields_for(DiagnosticLevel.PER_NEURON)[0],
        disposition=DiagnosticEvidenceDisposition.NO_EVIDENCE,
        raw_numbers=None,
        provenance=None,
        unavailable_reason=DiagnosticUnavailableReason.from_code(
            DiagnosticUnavailableReasonCode.ACTIVATION_SOURCE_UNAVAILABLE
        ),
        evaluation_identity_sha256=_SHA_C,
    )
    registry_version = "kamerton:diagnostics-raw-fields:1.0"
    digest = inspection_identity(registry_version, _SHA_A, _SHA_B, (metric,))
    return DiagnosticInspection(
        registry_version=registry_version,
        configuration_sha256=_SHA_A,
        snapshot_identity_sha256=_SHA_B,
        metrics=(metric,),
        inspection_identity_sha256=digest,
    )


class _StubPolicy:
    def __init__(self, result: object, *, raise_exc: Exception | None = None) -> None:
        self.policy_identity_sha256 = _SHA_C
        self._result = result
        self._raise = raise_exc

    def select(self, inspection: DiagnosticInspection) -> tuple[DiagnosticNeuronCoordinate, ...]:
        del inspection
        if self._raise is not None:
            raise self._raise
        return cast(tuple[DiagnosticNeuronCoordinate, ...], self._result)


class WhenSharedDiagnosticsCustodyRuns:
    def should_refuse_invalid_snapshot_series_matrix_and_optimizer_values_when_checked(
        self,
    ) -> None:
        # Given: valid immutable series and optimizer snapshots beside malformed variants.
        series = _Series((0.25, 0.5, 0.75, 1.0))
        valid_opt = _OptSnapshot(series, series, series, series, False)
        msgs = ("bad-series", "bad-len", "bad-q8", "bad-beta")
        # When: checking numeric series, row-major indexing, and optimizer snapshot boundaries.
        require_numeric_series_values((1.0, 2.0), ("empty", "nonfinite"), ValueError)
        assert matrix_value_at(series, (2, 2), (1, 0), "oob", ValueError) == 0.75
        assert matrix_values_match(2, 2, series, _Series)
        require_optimizer_snapshot_values(valid_opt, _Series, ValueError, msgs)
        # Then: every malformed series, out-of-bounds index, or bad optimizer value fails closed.
        with pytest.raises(ValueError, match="empty"):
            require_numeric_series_values((), ("empty", "nonfinite"), ValueError)
        with pytest.raises(ValueError, match="nonfinite"):
            require_numeric_series_values((math.nan,), ("empty", "nonfinite"), ValueError)
        with pytest.raises(ValueError, match="oob"):
            matrix_value_at(series, (2, 2), (2, 0), "oob", ValueError)
        with pytest.raises(ValueError, match="bad-series"):
            require_optimizer_snapshot_values(
                cast(Any, replace(valid_opt, first_moment=cast(Any, (0.5,)))),
                _Series,
                ValueError,
                msgs,
            )
        with pytest.raises(ValueError, match="bad-len"):
            require_optimizer_snapshot_values(
                replace(valid_opt, second_moment=_Series((0.5,))), _Series, ValueError, msgs
            )
        with pytest.raises(ValueError, match="must be nonnegative"):
            require_optimizer_snapshot_values(
                replace(valid_opt, second_moment=_Series((-0.1, 0.0, 0.0, 0.0))),
                _Series,
                ValueError,
                msgs,
            )
        with pytest.raises(ValueError, match="bad-beta"):
            require_optimizer_snapshot_values(
                replace(valid_opt, first_beta_product=_Series((1.5, 0.5, 0.5, 0.5))),
                _Series,
                ValueError,
                msgs,
            )
        with pytest.raises(ValueError, match="bad-q8"):
            require_optimizer_snapshot_values(
                replace(valid_opt, uses_blockwise_q8=cast(Any, 1)), _Series, ValueError, msgs
            )

    def should_refuse_invalid_reset_plans_and_policy_faults_when_proposed(self) -> None:
        # Given: an authenticated DiagnosticInspection with neuron (0, 1) and invalid plan inputs.
        inspection = _valid_inspection()
        coord = DiagnosticNeuronCoordinate(0, 1)
        other = DiagnosticNeuronCoordinate(0, 2)
        # When: probing valid proposal alongside coordinate, inspection, and policy refusals.
        plan = propose_reset_plan(DiagnosticResetPlanRequest(inspection, _StubPolicy((coord,))))
        # Then: valid proposal succeeds and every malformed coordinate, digest, or policy refuses.
        assert plan.selections == (coord,) and plan.advisory_only is True
        with pytest.raises(DiagnosticError, match="nonnegative integers"):
            require_neuron_coordinate(True, 0)
        with pytest.raises(DiagnosticError, match="sorted and unique"):
            DiagnosticResetPlan(_SHA_A, _SHA_B, _SHA_C, (other, coord))
        with pytest.raises(DiagnosticError, match="remain advisory"):
            DiagnosticResetPlan(_SHA_A, _SHA_B, _SHA_C, (coord,), advisory_only=False)
        with pytest.raises(DiagnosticError, match="exact coordinates"):
            require_reset_plan_selections(cast(Any, ["bad"]), DiagnosticNeuronCoordinate)
        with pytest.raises(DiagnosticError, match="exact request"):
            propose_reset_plan(cast(Any, object()))
        with pytest.raises(DiagnosticError, match="exact inspection"):
            propose_reset_plan(DiagnosticResetPlanRequest(cast(Any, object()), _StubPolicy(())))
        with pytest.raises(DiagnosticError, match="current field registry"):
            propose_reset_plan(
                DiagnosticResetPlanRequest(
                    replace(inspection, registry_version="stale"), _StubPolicy(())
                )
            )
        with pytest.raises(DiagnosticError, match="exact inspection metrics"):
            propose_reset_plan(
                DiagnosticResetPlanRequest(
                    replace(inspection, metrics=cast(Any, ("bad",))), _StubPolicy(())
                )
            )
        with pytest.raises(DiagnosticError, match="does not match its metrics"):
            propose_reset_plan(
                DiagnosticResetPlanRequest(
                    replace(inspection, inspection_identity_sha256=_SHA_A), _StubPolicy(())
                )
            )
        with pytest.raises(DiagnosticError, match="policy boom"):
            propose_reset_plan(
                DiagnosticResetPlanRequest(
                    inspection, _StubPolicy((), raise_exc=DiagnosticError("policy boom"))
                )
            )
        with pytest.raises(DiagnosticError, match="could not produce selections"):
            propose_reset_plan(
                DiagnosticResetPlanRequest(inspection, _StubPolicy((), raise_exc=ValueError("bad")))
            )
        with pytest.raises(DiagnosticError, match="immutable tuple"):
            select_reset_coordinates(cast(Any, [coord]), {coord}, DiagnosticNeuronCoordinate)
        with pytest.raises(DiagnosticError, match="too many selections"):
            select_reset_coordinates((coord, other), {coord}, DiagnosticNeuronCoordinate)
        with pytest.raises(DiagnosticError, match="invalid coordinate"):
            select_reset_coordinates(cast(Any, ("bad",)), {coord}, DiagnosticNeuronCoordinate)
        with pytest.raises(DiagnosticError, match="unique inspected neurons"):
            select_reset_coordinates((other,), {coord}, DiagnosticNeuronCoordinate)

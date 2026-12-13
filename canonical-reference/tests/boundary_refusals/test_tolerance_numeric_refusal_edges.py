"""Numeric judge refusals: private RMS arguments, row matrices, row bounds and row composition."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.data_type import Float64Tensor, immutable_float64_tensor
from kamerton_canonical.diagnostics.gradient_row_tolerance import GradientRowAllowance
from kamerton_canonical.diagnostics.tolerance_numeric import (
    compare_gradient_rows,
    derive_gradient_row_allowances,
    normwise_diagnostics,
    numeric_comparison_diagnostic,
    require_gradient_rows,
)
from kamerton_canonical.errors import CanonicalReferenceError


def _tensor(*rows: tuple[float, ...]) -> Float64Tensor:
    return immutable_float64_tensor(np.asarray(rows, dtype=np.float64))


_CENTER = _tensor((1.0, 2.0), (3.0, 4.0))


@pytest.mark.parametrize(
    ("center", "profiles", "message"),
    [
        pytest.param(
            immutable_float64_tensor(np.asarray([1.0, 2.0], dtype=np.float64)),
            (_CENTER, _CENTER, _CENTER, _CENTER),
            "nonempty binary64 matrix",
            id="vector-center",
        ),
        pytest.param(
            _CENTER, [_CENTER, _CENTER, _CENTER, _CENTER], "A/P/F/T profile tuple", id="list"
        ),
        pytest.param(
            _CENTER, (_CENTER, _CENTER, _CENTER), "A/P/F/T profile tuple", id="three-profiles"
        ),
        pytest.param(
            _CENTER,
            (_CENTER, _CENTER, _CENTER, _tensor((1.0, 2.0))),
            "profile shape differs",
            id="short-profile",
        ),
    ],
)
def test_should_refuse_row_allowances_when_the_center_or_profile_tuple_is_malformed(
    center: Float64Tensor, profiles: object, message: str
) -> None:
    # Given: a malformed center matrix or an incomplete or misshaped lawful-profile tuple.
    # When: fixed row allowances are derived from the designated center and three profiles.
    # Then: no allowance is derived from incomplete or differently shaped evidence.
    with pytest.raises(CanonicalReferenceError, match=message):
        derive_gradient_row_allowances(center, cast(tuple[Float64Tensor, ...], profiles))


@pytest.mark.parametrize(
    ("allowance_change", "message"),
    [
        pytest.param("foreign", "exact record type", id="foreign-allowance-record"),
        pytest.param("infinite", "finite nonnegative binary64", id="infinite-row-limit"),
        pytest.param("negative", "finite nonnegative binary64", id="negative-reference-rms"),
    ],
)
def test_should_refuse_row_comparison_when_an_allowance_is_foreign_or_unbounded(
    allowance_change: str, message: str
) -> None:
    # Given: lawful derived allowances with the first row replaced by a malformed record.
    derived = derive_gradient_row_allowances(_CENTER, (_CENTER, _CENTER, _CENTER, _CENTER))
    first: object = {
        "foreign": object(),
        "infinite": replace(derived[0], limit=math.inf),
        "negative": replace(derived[0], reference_rms=-1.0),
    }[allowance_change]
    allowances = (cast(GradientRowAllowance, first), *derived[1:])
    # When: every row is compared against its required allowance.
    # Then: a foreign or unbounded allowance cannot judge any row.
    with pytest.raises(CanonicalReferenceError, match=message):
        compare_gradient_rows(_CENTER, _CENTER, allowances)


def test_should_refuse_row_composition_when_no_row_diagnostic_is_supplied() -> None:
    # Given: a passing whole-matrix diagnostic and no row diagnostics at all.
    whole = numeric_comparison_diagnostic(
        comparison_id="parent",
        golden=_CENTER,
        candidate=_CENTER,
        absolute_limit=1.0,
        relative_accumulation_limit=None,
    )
    # When: the row predicate is composed onto the whole-matrix result.
    # Then: empty row coverage is refused instead of being treated as a pass.
    with pytest.raises(CanonicalReferenceError, match="must not be empty"):
        require_gradient_rows(whole, ())


def test_should_fail_the_parent_when_a_row_exceeds_its_fixed_profile_limit() -> None:
    # Given: profiles equal to the center, so each row allows only its storage floor.
    allowances = derive_gradient_row_allowances(_CENTER, (_CENTER, _CENTER, _CENTER, _CENTER))
    candidate = _tensor((1.0, 2.0), (3.5, 4.0))
    whole = numeric_comparison_diagnostic(
        comparison_id="parent",
        golden=_CENTER,
        candidate=candidate,
        absolute_limit=1.0,
        relative_accumulation_limit=None,
    )
    rows = compare_gradient_rows(_CENTER, candidate, allowances)
    # When: the failing second row is composed onto the passing whole-matrix result.
    composed = require_gradient_rows(whole, rows)
    # Then: the parent fails at the first element of the first failing row.
    assert whole.passed and [row.passed for row in rows] == [True, False]
    assert not composed.passed
    assert composed.failure_reason_ids[-1] == "below_head_gradient_row"
    assert composed.first_violating_flat_index == allowances[1].element_count


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {"_empirical_permitted_count": 1}, "requires selected RMS", id="count-without-rms"
        ),
        pytest.param({"_empirical_rms": "yes"}, "explicit bool", id="text-rms-selector"),
        pytest.param(
            {"_empirical_rms": True, "relative_accumulation_limit": 0.5},
            "absolute RMS limit",
            id="rms-with-relative-limit",
        ),
        pytest.param(
            {"_empirical_rms": True, "absolute_limit": math.inf},
            "finite and nonnegative",
            id="rms-with-infinite-limit",
        ),
        pytest.param(
            {"_empirical_rms": True, "absolute_limit": -1.0},
            "finite and nonnegative",
            id="rms-with-negative-limit",
        ),
    ],
)
def test_should_refuse_a_comparison_when_private_rms_arguments_are_inconsistent(
    overrides: dict[str, object], message: str
) -> None:
    # Given: an otherwise valid finite comparison with one inconsistent private RMS argument.
    arguments: dict[str, object] = {
        "comparison_id": "parent",
        "golden": _CENTER,
        "candidate": _CENTER,
        "absolute_limit": 1.0,
        "relative_accumulation_limit": None,
        **overrides,
    }
    # When: the numeric judge resolves its limits before evaluating any error.
    # Then: the private selector cannot change the law without its exact argument shape.
    with pytest.raises(CanonicalReferenceError, match=message):
        numeric_comparison_diagnostic(**cast(Any, arguments))


@pytest.mark.parametrize(
    "candidate",
    [
        pytest.param(_CENTER.astype(np.float32), id="binary32-candidate"),
        pytest.param(_tensor((1.0, 2.0)), id="short-candidate"),
    ],
)
def test_should_refuse_private_rms_when_the_candidate_store_contract_differs(
    candidate: Float64Tensor,
) -> None:
    # Given: a binary64 center and a candidate whose dtype or shape differs from it.
    # When: the shared normwise predicate evaluates the private RMS comparison.
    # Then: the candidate is refused instead of being broadcast or converted.
    with pytest.raises(CanonicalReferenceError, match="dtype and shape must match"):
        normwise_diagnostics("parent", _CENTER, candidate, 1.0, empirical_rms=True)

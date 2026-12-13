"""Permanent frozen planted errors, known limitations, lawful stores and row-bound controls."""

from dataclasses import replace

import numpy as np
import pytest

from kamerton_canonical.data_type import immutable_float64_tensor
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.diagnostics.tolerance_numeric import (
    compare_gradient_rows,
    derive_gradient_row_allowances,
    numeric_comparison_diagnostic,
    require_gradient_rows,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import TensorRecord
from tests.tolerance.gradient_row_fixture_support import (
    FrozenGradientRowFixture,
    frozen_row_fixtures,
)

_FIXTURES = frozen_row_fixtures()
_POSITIVE_CASES = [
    pytest.param(row, label, record) for row in _FIXTURES for label, record in row.positives
]


@pytest.mark.parametrize(
    "fixture",
    _FIXTURES,
    ids=[
        "1a-phase01-B0-down",
        "1a-phase01-B0-gate",
        "1a-phase01-B0-up",
        "1a-phase01-B1-down",
        "1a-phase01-B1-gate",
        "1a-phase01-B1-up",
        "2a-apply02-B0-gate",
        "2a-apply02-B0-up",
        "2a-apply02-input",
        "2a-apply03-B0-down",
        "2a-apply03-B0-gate",
        "2a-apply03-B0-up",
        "2a-apply03-B1-down",
        "2a-apply03-B1-gate",
        "2a-apply03-B1-up",
        "2a-apply03-input",
        "2a-apply04-B0-down",
        "2a-apply04-B0-gate",
        "2a-apply04-B0-up",
        "2a-apply04-B1-down",
        "2a-apply04-B1-gate",
        "2a-apply04-B1-up",
        "2a-apply04-input",
        "2b-apply04-B0-gate",
        "3-apply03-B0-down",
        "3-apply04-B0-gate",
    ],
)
def test_should_reject_frozen_wrong_gradient_when_the_additional_row_predicate_is_applied(
    fixture: FrozenGradientRowFixture,
) -> None:
    # Given: An immutable original fault and bounds fixed before the candidate was evaluated.
    center, _ = calibrated_record_values(fixture.center)
    candidate, _ = calibrated_record_values(fixture.candidate)
    # When: The actual production row predicate checks every logical row.
    rows = compare_gradient_rows(center, candidate, fixture.allowances)
    # Then: All 24 row-checked negatives reject, while the 2 excluded row-floor-dilution cases
    # remain accepted by the row formula (so the judge withholds a row verdict on them).
    if fixture.expected == "known_failure":
        assert all(row.passed for row in rows)
    else:
        assert not all(row.passed for row in rows)


@pytest.mark.parametrize(
    "fixture",
    _FIXTURES,
    ids=[
        "1a-phase01-B0-down",
        "1a-phase01-B0-gate",
        "1a-phase01-B0-up",
        "1a-phase01-B1-down",
        "1a-phase01-B1-gate",
        "1a-phase01-B1-up",
        "2a-apply02-B0-gate",
        "2a-apply02-B0-up",
        "2a-apply02-input",
        "2a-apply03-B0-down",
        "2a-apply03-B0-gate",
        "2a-apply03-B0-up",
        "2a-apply03-B1-down",
        "2a-apply03-B1-gate",
        "2a-apply03-B1-up",
        "2a-apply03-input",
        "2a-apply04-B0-down",
        "2a-apply04-B0-gate",
        "2a-apply04-B0-up",
        "2a-apply04-B1-down",
        "2a-apply04-B1-gate",
        "2a-apply04-B1-up",
        "2a-apply04-input",
        "2b-apply04-B0-gate",
        "3-apply03-B0-down",
        "3-apply04-B0-gate",
    ],
)
def test_should_derive_frozen_bounds_when_only_the_designated_center_and_profiles_are_supplied(
    fixture: FrozenGradientRowFixture,
) -> None:
    # Given: The original H/A/P/F payloads, without an engine candidate argument.
    center, _ = calibrated_record_values(fixture.center)
    profiles = tuple(calibrated_record_values(record)[0] for record in fixture.profiles)
    # When: The production derivation computes every row's fixed margin and FP32 floor.
    actual = derive_gradient_row_allowances(center, profiles, expected_profile_count=3)
    # Then: The complete frozen bounds are reproduced exactly, not fitted to today's candidate.
    assert actual == fixture.allowances


@pytest.mark.parametrize(
    "fixture,label,record",
    _POSITIVE_CASES,
    ids=[
        "1a-phase01-B0-down-H1",
        "1a-phase01-B0-down-H2-identical-not-independent-vote",
        "1a-phase01-B0-down-C",
        "1a-phase01-B0-down-A",
        "1a-phase01-B0-down-P",
        "1a-phase01-B0-down-F",
        "1a-phase01-B0-down-engine:cpp_hip",
        "1a-phase01-B0-down-engine:rust_educational",
        "1a-phase01-B0-down-engine:python_triton",
        "1a-phase01-B0-down-engine:dotnet_heldout",
        "1a-phase01-B0-gate-H1",
        "1a-phase01-B0-gate-H2-identical-not-independent-vote",
        "1a-phase01-B0-gate-C",
        "1a-phase01-B0-gate-A",
        "1a-phase01-B0-gate-P",
        "1a-phase01-B0-gate-F",
        "1a-phase01-B0-gate-engine:cpp_hip",
        "1a-phase01-B0-gate-engine:rust_educational",
        "1a-phase01-B0-gate-engine:python_triton",
        "1a-phase01-B0-gate-engine:dotnet_heldout",
        "1a-phase01-B0-up-H1",
        "1a-phase01-B0-up-H2-identical-not-independent-vote",
        "1a-phase01-B0-up-C",
        "1a-phase01-B0-up-A",
        "1a-phase01-B0-up-P",
        "1a-phase01-B0-up-F",
        "1a-phase01-B0-up-engine:cpp_hip",
        "1a-phase01-B0-up-engine:rust_educational",
        "1a-phase01-B0-up-engine:python_triton",
        "1a-phase01-B0-up-engine:dotnet_heldout",
        "1a-phase01-B1-down-H1",
        "1a-phase01-B1-down-H2-identical-not-independent-vote",
        "1a-phase01-B1-down-C",
        "1a-phase01-B1-down-A",
        "1a-phase01-B1-down-P",
        "1a-phase01-B1-down-F",
        "1a-phase01-B1-down-engine:cpp_hip",
        "1a-phase01-B1-down-engine:rust_educational",
        "1a-phase01-B1-down-engine:python_triton",
        "1a-phase01-B1-down-engine:dotnet_heldout",
        "1a-phase01-B1-gate-H1",
        "1a-phase01-B1-gate-H2-identical-not-independent-vote",
        "1a-phase01-B1-gate-C",
        "1a-phase01-B1-gate-A",
        "1a-phase01-B1-gate-P",
        "1a-phase01-B1-gate-F",
        "1a-phase01-B1-gate-engine:cpp_hip",
        "1a-phase01-B1-gate-engine:rust_educational",
        "1a-phase01-B1-gate-engine:python_triton",
        "1a-phase01-B1-gate-engine:dotnet_heldout",
        "1a-phase01-B1-up-H1",
        "1a-phase01-B1-up-H2-identical-not-independent-vote",
        "1a-phase01-B1-up-C",
        "1a-phase01-B1-up-A",
        "1a-phase01-B1-up-P",
        "1a-phase01-B1-up-F",
        "1a-phase01-B1-up-engine:cpp_hip",
        "1a-phase01-B1-up-engine:rust_educational",
        "1a-phase01-B1-up-engine:python_triton",
        "1a-phase01-B1-up-engine:dotnet_heldout",
        "2a-apply02-B0-gate-H1",
        "2a-apply02-B0-gate-H2-identical-not-independent-vote",
        "2a-apply02-B0-gate-C",
        "2a-apply02-B0-gate-A",
        "2a-apply02-B0-gate-P",
        "2a-apply02-B0-gate-F",
        "2a-apply02-B0-up-H1",
        "2a-apply02-B0-up-H2-identical-not-independent-vote",
        "2a-apply02-B0-up-C",
        "2a-apply02-B0-up-A",
        "2a-apply02-B0-up-P",
        "2a-apply02-B0-up-F",
        "2a-apply02-input-H1",
        "2a-apply02-input-H2-identical-not-independent-vote",
        "2a-apply02-input-C",
        "2a-apply02-input-A",
        "2a-apply02-input-P",
        "2a-apply02-input-F",
        "2a-apply03-B0-down-H1",
        "2a-apply03-B0-down-H2-identical-not-independent-vote",
        "2a-apply03-B0-down-C",
        "2a-apply03-B0-down-A",
        "2a-apply03-B0-down-P",
        "2a-apply03-B0-down-F",
        "2a-apply03-B0-gate-H1",
        "2a-apply03-B0-gate-H2-identical-not-independent-vote",
        "2a-apply03-B0-gate-C",
        "2a-apply03-B0-gate-A",
        "2a-apply03-B0-gate-P",
        "2a-apply03-B0-gate-F",
        "2a-apply03-B0-up-H1",
        "2a-apply03-B0-up-H2-identical-not-independent-vote",
        "2a-apply03-B0-up-C",
        "2a-apply03-B0-up-A",
        "2a-apply03-B0-up-P",
        "2a-apply03-B0-up-F",
        "2a-apply03-B1-down-H1",
        "2a-apply03-B1-down-H2-identical-not-independent-vote",
        "2a-apply03-B1-down-C",
        "2a-apply03-B1-down-A",
        "2a-apply03-B1-down-P",
        "2a-apply03-B1-down-F",
        "2a-apply03-B1-gate-H1",
        "2a-apply03-B1-gate-H2-identical-not-independent-vote",
        "2a-apply03-B1-gate-C",
        "2a-apply03-B1-gate-A",
        "2a-apply03-B1-gate-P",
        "2a-apply03-B1-gate-F",
        "2a-apply03-B1-up-H1",
        "2a-apply03-B1-up-H2-identical-not-independent-vote",
        "2a-apply03-B1-up-C",
        "2a-apply03-B1-up-A",
        "2a-apply03-B1-up-P",
        "2a-apply03-B1-up-F",
        "2a-apply03-input-H1",
        "2a-apply03-input-H2-identical-not-independent-vote",
        "2a-apply03-input-C",
        "2a-apply03-input-A",
        "2a-apply03-input-P",
        "2a-apply03-input-F",
        "2a-apply04-B0-down-H1",
        "2a-apply04-B0-down-H2-identical-not-independent-vote",
        "2a-apply04-B0-down-C",
        "2a-apply04-B0-down-A",
        "2a-apply04-B0-down-P",
        "2a-apply04-B0-down-F",
        "2a-apply04-B0-gate-H1",
        "2a-apply04-B0-gate-H2-identical-not-independent-vote",
        "2a-apply04-B0-gate-C",
        "2a-apply04-B0-gate-A",
        "2a-apply04-B0-gate-P",
        "2a-apply04-B0-gate-F",
        "2a-apply04-B0-up-H1",
        "2a-apply04-B0-up-H2-identical-not-independent-vote",
        "2a-apply04-B0-up-C",
        "2a-apply04-B0-up-A",
        "2a-apply04-B0-up-P",
        "2a-apply04-B0-up-F",
        "2a-apply04-B1-down-H1",
        "2a-apply04-B1-down-H2-identical-not-independent-vote",
        "2a-apply04-B1-down-C",
        "2a-apply04-B1-down-A",
        "2a-apply04-B1-down-P",
        "2a-apply04-B1-down-F",
        "2a-apply04-B1-gate-H1",
        "2a-apply04-B1-gate-H2-identical-not-independent-vote",
        "2a-apply04-B1-gate-C",
        "2a-apply04-B1-gate-A",
        "2a-apply04-B1-gate-P",
        "2a-apply04-B1-gate-F",
        "2a-apply04-B1-up-H1",
        "2a-apply04-B1-up-H2-identical-not-independent-vote",
        "2a-apply04-B1-up-C",
        "2a-apply04-B1-up-A",
        "2a-apply04-B1-up-P",
        "2a-apply04-B1-up-F",
        "2a-apply04-input-H1",
        "2a-apply04-input-H2-identical-not-independent-vote",
        "2a-apply04-input-C",
        "2a-apply04-input-A",
        "2a-apply04-input-P",
        "2a-apply04-input-F",
        "2b-apply04-B0-gate-H1",
        "2b-apply04-B0-gate-H2-identical-not-independent-vote",
        "2b-apply04-B0-gate-C",
        "2b-apply04-B0-gate-A",
        "2b-apply04-B0-gate-P",
        "2b-apply04-B0-gate-F",
        "3-apply03-B0-down-H1",
        "3-apply03-B0-down-H2-identical-not-independent-vote",
        "3-apply03-B0-down-C",
        "3-apply03-B0-down-A",
        "3-apply03-B0-down-P",
        "3-apply03-B0-down-F",
        "3-apply03-B0-down-julia-reactant-route",
        "3-apply04-B0-gate-H1",
        "3-apply04-B0-gate-H2-identical-not-independent-vote",
        "3-apply04-B0-gate-C",
        "3-apply04-B0-gate-A",
        "3-apply04-B0-gate-P",
        "3-apply04-B0-gate-F",
        "3-apply04-B0-gate-julia-reactant-route",
    ],
)
def test_should_accept_original_lawful_store_when_the_frozen_row_bounds_are_applied(
    fixture: FrozenGradientRowFixture,
    label: str,
    record: TensorRecord,
) -> None:
    # Given: One retained reference/profile/native positive, labelled without independence credit.
    center, _ = calibrated_record_values(fixture.center)
    candidate, _ = calibrated_record_values(record)
    # When: The same production row predicate is used without any engine-specific adjustment.
    actual = compare_gradient_rows(center, candidate, fixture.allowances)
    # Then: Every row accepts the unchanged lawful payload, including the retained native stores.
    assert all(row.passed for row in actual), (fixture.fixture_id, label)


@pytest.mark.parametrize(
    "fault",
    ["missing", "order", "extent", "floor", "limit"],
    ids=["missing", "order", "extent", "floor", "limit"],
)
def test_should_refuse_row_evidence_when_coverage_or_the_fixed_formula_is_changed(
    fault: str,
) -> None:
    # Given: A real frozen bound tuple with one malformed declaration, not a new tolerance choice.
    fixture = _FIXTURES[0]
    center, _ = calibrated_record_values(fixture.center)
    bounds = fixture.allowances
    if fault == "missing":
        bounds = bounds[:-1]
    elif fault == "order":
        bounds = tuple(reversed(bounds))
    elif fault == "extent":
        bounds = (replace(bounds[0], element_count=1), *bounds[1:])
    elif fault == "floor":
        bounds = (replace(bounds[0], storage_floor=1.0), *bounds[1:])
    else:
        bounds = (replace(bounds[0], limit=1.0), *bounds[1:])
    # When: The production predicate validates the full row evidence against its center.
    # Then: Missing rows, altered extents and a changed formula cannot silently pass.
    with pytest.raises(CanonicalReferenceError):
        compare_gradient_rows(center, center, bounds)


def test_should_preserve_whole_matrix_failure_when_every_row_passes() -> None:
    # Given: A nonzero whole tensor with a zero row and lawful nonzero row spread.
    center = immutable_float64_tensor(np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64))
    profile = immutable_float64_tensor(np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64))
    candidate = immutable_float64_tensor(np.asarray([[0.5, 0.5], [1.0, 1.0]], dtype=np.float64))
    bounds = derive_gradient_row_allowances(center, (profile, profile, profile, profile))
    # When: Row RMS passes, but an independent whole-matrix predicate has already failed.
    rows = compare_gradient_rows(center, candidate, bounds)
    whole = numeric_comparison_diagnostic(
        comparison_id="parent",
        golden=center,
        candidate=candidate,
        absolute_limit=0.0,
        relative_accumulation_limit=None,
    )
    actual = require_gradient_rows(whole, rows)
    # Then: No recursive row-zero law is invented, and passing rows cannot rescue the parent.
    assert all(row.passed for row in rows)
    assert not whole.passed and actual == whole


def test_should_fail_nonfinite_candidate_when_the_reference_and_row_bounds_are_valid() -> None:
    # Given: Genuine frozen evidence and a nonfinite candidate at one required store.
    fixture = _FIXTURES[0]
    center, _ = calibrated_record_values(fixture.center)
    candidate = np.array(center, copy=True)
    candidate[0, 0] = np.nan
    # When: The production row predicate executes its existing finite-value component.
    actual = compare_gradient_rows(center, immutable_float64_tensor(candidate), fixture.allowances)
    # Then: The bad row fails without an invented finite error or a relaxed bound.
    assert not actual[0].passed and actual[0].error_rms is None

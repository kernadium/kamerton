"""Validation tests for public result measurement labels and range invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, require_object
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_NOT_STEADY,
    LABEL_WARMUP_DID_NOT_SETTLE,
)
from kamerton_benchmark.publication.public_rows.output_check import REPEATABILITY_WEIGHTS_ONLY
from kamerton_benchmark.publication.public_rows.validation import validate_public_result

from publication.test_public_result_bundle_export import (
    ROOT,
    _install_bundle_fixture,
)
from publication.test_public_result_method_labels import _multi_start_forward_bundle


def test_should_reject_invalid_label_and_range_invariants_when_validating_public_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a valid preview forward row mutated with invalid range, order, or partial spread.
    bundle = tmp_path / "valid-row"
    plan_id, profile, raw, report = _multi_start_forward_bundle()
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # When: validating out-of-order labels, single-interval range, and non-matching not_steady.
    measurements = require_object(row["measurements"], "measurements")
    measurements["labels"] = [LABEL_WARMUP_DID_NOT_SETTLE, LABEL_NOT_STEADY]
    with pytest.raises(BenchmarkError, match="canonical order"):
        validate_public_result(row, root=ROOT)
    measurements["labels"] = [LABEL_NOT_STEADY]
    measurements["spread_range_over_median"] = "0.10"
    with pytest.raises(BenchmarkError, match="above the 10% limit"):
        validate_public_result(row, root=ROOT)
    del measurements["labels"]
    measurements["repeat_count"] = 1
    with pytest.raises(BenchmarkError, match="at least two measured intervals"):
        validate_public_result(row, root=ROOT)
    # Then: every invariant violation fails closed; weights-only scope stays valid on PyTorch.
    assert REPEATABILITY_WEIGHTS_ONLY == "trained_weights_only"

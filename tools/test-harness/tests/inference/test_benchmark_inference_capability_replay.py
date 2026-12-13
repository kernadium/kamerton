"""Raw observation replay must agree with authenticated capability discovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, require_object
from kamerton_benchmark.measurement.measurement_admission import verify_resident_support_observation

from inference.test_benchmark_inference_policy import _capability_fixture


def test_should_refuse_replay_when_only_the_retained_raw_observation_is_tampered(
    tmp_path: Path,
) -> None:
    # Given: Matching authenticated report/evidence and its nonaffirmative raw projection.
    raw = _capability_fixture(tmp_path, "not_started")
    # When: Only the raw projection falsely claims implementation; discovery bytes stay intact.
    require_object(raw["resident_forward_sequence"], "raw observation")["status"] = "implemented"
    # Then: The production raw-versus-observed admission join itself refuses the mismatch.
    with pytest.raises(BenchmarkError, match="retained resident support observation differs"):
        verify_resident_support_observation(tmp_path, raw)

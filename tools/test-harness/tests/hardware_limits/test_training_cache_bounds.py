"""Training cache-fit controls for graph and optimizer traffic on the theoretical ceiling."""

import pytest
from kamerton_benchmark.hardware_limits.task_limits import training_work
from kamerton_benchmark.hardware_limits.theoretical_limits import (
    CACHE_CEILING_REASON,
    MeasuredBasis,
    load_theoretical_device,
)
from kamerton_benchmark.hardware_limits.training_ceiling import theoretical_training_summary
from kamerton_benchmark.jsonio import JsonObject

from hardware_limits.hardware_limits_e2e_support import NETWORK_1, NETWORK_2, ROOT, STRIX_REL

_TINY_NET: JsonObject = {
    "input_width": 32,
    "model_width": 64,
    "intermediate_width": 128,
    "block_count": 1,
    "output_width": 1,
    "output_bias": False,
}


@pytest.mark.parametrize(
    ("arm", "expect_refused"),
    [
        pytest.param("cache-bound-flag", True, id="arm1-basis-cache-bound"),
        pytest.param("graph-fits-cache", True, id="arm2-graph-bytes-fit-cache"),
        pytest.param("optimizer-fits-cache", True, id="arm3-optimizer-bytes-fit-cache"),
        pytest.param("neither-fits-cache", False, id="control-both-exceed-cache"),
    ],
)
def test_should_trigger_each_training_cache_guard_arm_when_evaluated_independently(
    arm: str, expect_refused: bool
) -> None:
    # Given: Strix Halo (256 GB/s) and workloads separating graph_moved_bytes vs
    # optimizer_moved_bytes so each cache-guard arm is toggled with the other two False.
    strix = load_theoretical_device(ROOT, STRIX_REL)
    if arm == "optimizer-fits-cache":
        # Tiny network at batch 16,384: input/output traffic makes graph_moved_bytes > opt_bytes.
        work = training_work(_TINY_NET, 16384, "bf16", optimizer="adamw32")
        assert work.optimizer_moved_bytes is not None
        assert work.optimizer_moved_bytes < work.graph_moved_bytes
        basis = MeasuredBasis(
            complete_bound="memory bandwidth",
            cache_bound=False,
            cache_bytes=work.optimizer_moved_bytes,
        )
    elif arm == "graph-fits-cache":
        # Network 1 at batch 1: graph_moved_bytes (~50.8 MB) < optimizer_moved_bytes (~254.2 MB).
        work = training_work(NETWORK_1, 1, "bf16", optimizer="adamw32")
        assert work.optimizer_moved_bytes is not None
        assert work.graph_moved_bytes < work.optimizer_moved_bytes
        basis = MeasuredBasis(
            complete_bound="memory bandwidth",
            cache_bound=False,
            cache_bytes=work.graph_moved_bytes,
        )
    elif arm == "cache-bound-flag":
        work = training_work(NETWORK_2, 1, "bf16", optimizer="adamw32")
        basis = MeasuredBasis(complete_bound=None, cache_bound=True, cache_bytes=None)
    else:
        work = training_work(NETWORK_1, 1, "bf16", optimizer="adamw32")
        assert work.optimizer_moved_bytes is not None
        smaller = min(work.graph_moved_bytes, work.optimizer_moved_bytes)
        basis = MeasuredBasis(
            complete_bound="memory bandwidth", cache_bound=False, cache_bytes=smaller - 1
        )
    # When: evaluating theoretical_training_summary directly on that single arm.
    summary = theoretical_training_summary(work, strix, "GPU", basis)
    # Then: every individual arm refuses off-chip LPDDR; the control activates memory bandwidth.
    if expect_refused:
        assert summary["status"] == "not_measured" and summary["reason"] == CACHE_CEILING_REASON
    else:
        assert summary["status"] == "available" and summary["bound_by"] == "memory bandwidth"

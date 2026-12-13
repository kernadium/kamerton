"""Physical ordinary later-generation composition; no synthetic reports or device doubles."""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_canonical.runner.protocol.report_records import serialize_report

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_backward
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.ordinary.apply.test_ordinary_apply_optimizer_triton import _assert_publication
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import (
    advance_document,
    apply_from_backward,
    cached_backward,
    graph_document,
)
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document

pytestmark = pytest.mark.rocm


@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=("fp32", "bf16")
)
@pytest.mark.parametrize("variant", list(OptimizerVariant), ids=("adamw32", "hybrid"))
@pytest.mark.parametrize("cache", [False, True], ids=["backward", "cached-backward"])
class WhenPhysicalOrdinaryStateContinues:
    def should_match_the_second_whole_step_from_an_actual_later_gradient_producer(
        self,
        tmp_path: Path,
        dtype: NumericDataType,
        variant: OptimizerVariant,
        cache: bool,
    ) -> None:
        # Given: native preceding-step state and report committed by the route.
        require_gpu_anchor()
        initial = cast(dict[str, Any], training_document(tmp_path, dtype=dtype, variant=variant))
        preceding = execute_ordinary_train_step(
            json.dumps(initial).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        assert preceding.status == "success", preceding.error
        current = advance_document(tmp_path, initial, preceding, "continued")
        # When: actual ordinary backward or retained forward/cache-backward produces the gradient
        if cache:
            gradient = cached_backward(tmp_path, current)
        else:
            graph = graph_document(current, verb="backward")
            gradient = execute_ordinary_backward(
                json.dumps(graph).encode(), tmp_path, tmp_path / "graph/report.json"
            )
        assert gradient.status == "success", gradient.error
        apply = apply_from_backward(tmp_path, current, gradient)
        isolated = execute_ordinary_apply_optimizer(
            json.dumps(apply).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        whole = execute_ordinary_train_step(
            json.dumps(current).encode(), tmp_path, tmp_path / "continued/report.json"
        )
        # Then: complete numerical/state bytes agree and the real diagnostic counter advances twice
        _assert_publication(tmp_path, current, isolated, whole, frozen=False)
        for report in (isolated, whole):
            evidence = json.loads(serialize_report(report))["provenance"]["update_evidence"]
            assert evidence["before"]["update_count"] == "1"
            assert evidence["after"]["update_count"] == "2"

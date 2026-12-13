"""Explicit diagnostic selection cannot replace the ordinary graph/update defaults."""

from typing import cast

import numpy as np
import pytest

from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.engine import (
    CachedForwardRequest,
    ForwardNumericRequest,
    GradientRegistry,
    forward,
)
from kamerton_canonical.engine.training import BackwardRequest, backward
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.runner.scenarios.scenario_execution import scen_optimizer_configuration
from tests.engine.graph_test_support import configuration, parameters, workload


def _unexpected_diagnostic(*_arguments: object, **_keywords: object) -> None:
    raise AssertionError("ordinary execution entered a diagnostic arithmetic owner")


@pytest.mark.parametrize(
    "numeric_mode", [pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")]
)
@pytest.mark.parametrize(
    "optimizer_variant",
    [
        pytest.param("adamw32", id="adamw32"),
        pytest.param("hybrid_blockwise_adamw8bit", id="hybrid-blockwise-adamw8bit"),
    ],
)
def test_should_leave_hooks_unexecuted_when_ordinary_graph_and_update_run(
    monkeypatch: pytest.MonkeyPatch,
    numeric_mode: NumericMode,
    optimizer_variant: str,
) -> None:
    # Given: every private arithmetic branch is observable and refuses entry.
    for owner in (
        "kamerton_canonical.kernels.operators.tolerance_dot",
        "kamerton_canonical.kernels.graph_elementary.tolerance_rms_forward",
        "kamerton_canonical.kernels.graph_elementary.tolerance_rms_backward",
        "kamerton_canonical.optimizer.update.update._reference_update_parameter",
        "kamerton_canonical.optimizer.update.age_update._reference_advance_product",
    ):
        monkeypatch.setattr(owner, _unexpected_diagnostic)
    model = configuration(output_bias=True)
    values = parameters(model)
    source = np.array([[0.25, -1], [0.75, 2]], dtype=np.float32)
    target = np.array([[1, -0.25], [0.25, -0.5]], dtype=np.float32)
    optimizer = scen_optimizer_configuration(optimizer_variant)
    state = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    # When: ordinary cached forward, reverse and a real optimizer transaction execute.
    graph = forward(
        model,
        workload(),
        values,
        source,
        CachedForwardRequest(
            "ordinary-default", "c" * 64, ForwardNumericRequest(numeric_mode, True)
        ),
    )
    reverse = backward(model, workload(), values, graph, BackwardRequest(target, "c" * 64))
    result = apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        request=OptimizerStepRequest(
            parameter_registry=values,
            gradient_registry=reverse.gradient_registry,
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
            phase_context=OptimizerOnlyContext(),
        ),
    )
    # Then: none of the hooks ran, and the ordinary apply produced its complete generation.
    assert graph._lifecycle_authority.tolerance_profile is None
    assert result.optimizer_state.cohort_ages.update_count == 1
    assert result.optimizer_state.parameter_generation_id != state.parameter_generation_id


@pytest.mark.parametrize("invalid", (None, 1, "true"), ids=("none", "integer", "string"))
def test_should_refuse_reference_selection_when_the_selector_is_not_an_exact_bool(
    invalid: object,
) -> None:
    # Given: an actual complete ordinary request and one forged private selector.
    model = configuration()
    values = parameters(model)
    optimizer = scen_optimizer_configuration("adamw32")
    state = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    request = OptimizerStepRequest(
        parameter_registry=values,
        gradient_registry=GradientRegistry(
            entries={name: np.ones_like(value) for name, value in values.items()},
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
        phase_context=OptimizerOnlyContext(),
    )
    # When: a truthy value attempts to select the high-precision diagnostic path.
    with pytest.raises(OptimizerError, match="exact bool"):
        apply_step(
            graph_configuration=model,
            optimizer_configuration=optimizer,
            request=request,
            high_precision_between_stores=cast(bool, invalid),
        )
    # Then: the original request state remains unadvanced after refusal.
    assert state.cohort_ages.update_count == 0

"""Bounded native carriers beyond16MiB, with independent default/model refusals."""

import re
from dataclasses import replace

import pytest
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
)

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    create_state,
    dump_state,
    load_state,
)
from kamerton_triton.optimizer.persistence_codec import state_tensorpack_budget
from kamerton_triton.tensorpack import ResourceBudget
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)


@pytest.fixture(scope="module")
def large_model_carrier_roundtrip() -> tuple[
    OptimizerStateArtifactPayloads, OptimizerStateArtifactPayloads, ResourceBudget
]:
    # Given: a modest model whose persisted moments exceed 16 MiB, not full network-2 storage.
    configuration = optimizer_configuration(
        OptimizerVariant.ADAMW32,
        OptimizerFixtureSettings(
            input_width=2,
            model_width=512,
            intermediate_width=1370,
            output_width=1,
            output_bias=False,
        ),
    )
    source, device = FixedParameterSource(), FixedDeviceOperations()
    state = create_state(configuration, source, device)
    joined = OptimizerStateAndLedger(
        optimizer_state=state,
        neuron_reset_generation_ledger=create_neuron_reset_generation_ledger_root("a" * 64),
    )
    # When: production dump construction and load snapshot validation receive the native budget.
    persisted = dump_state(configuration, source, joined, device)
    loaded = load_state(
        configuration, source, persisted.payloads, persisted.descriptor_identity, device
    )
    repeated = dump_state(configuration, source, loaded, device)
    return persisted.payloads, repeated.payloads, state_tensorpack_budget(configuration)


def should_round_trip_carrier_when_model_bounded_state_exceeds_small_adapter_limit(
    large_model_carrier_roundtrip: tuple[
        OptimizerStateArtifactPayloads, OptimizerStateArtifactPayloads, ResourceBudget
    ],
) -> None:
    # Given: the production fixture has one model-bounded state above the small adapter limit.
    payloads, repeated, _budget = large_model_carrier_roundtrip
    # When: that fixture dumps, loads and redumps through the native persistence path.
    # Then: the large carrier is byte-identical after the complete round trip.
    assert len(payloads.state_tensorpack_bytes) > 16 << 20
    assert repeated == payloads


@pytest.mark.parametrize(
    ("default_adapter", "reason"),
    [
        pytest.param(
            True,
            "state_tensorpack_bytes exceeds its whole-bytes adapter limit",
            id="small-default-adapter",
        ),
        pytest.param(
            False,
            "state_tensorpack_bytes exceeds its model-derived resource budget",
            id="undersized-model-budget",
        ),
    ],
)
def should_refuse_carrier_when_selected_budget_is_smaller_than_the_state(
    large_model_carrier_roundtrip: tuple[
        OptimizerStateArtifactPayloads, OptimizerStateArtifactPayloads, ResourceBudget
    ],
    default_adapter: bool,
    reason: str,
) -> None:
    # Given: the same genuine >16MiB state, without repeating its expensive allocation.
    payloads, _repeated, budget = large_model_carrier_roundtrip
    selected = (
        None
        if default_adapter
        else replace(budget, maximum_file_bytes=len(payloads.state_tensorpack_bytes) - 1)
    )
    # When: the ordinary carrier receives either its small default or an undersized model bound.
    with pytest.raises(ValueError, match=re.escape(reason)) as caught:
        OptimizerStateArtifactPayloads(
            descriptor_bytes=payloads.descriptor_bytes,
            state_tensorpack_bytes=payloads.state_tensorpack_bytes,
            neuron_reset_generation_ledger_bytes=payloads.neuron_reset_generation_ledger_bytes,
            state_resource_budget=selected,
        )
    # Then: each distinct refusal has its own exact cause, not a shared permissive regexp.
    assert str(caught.value) == reason

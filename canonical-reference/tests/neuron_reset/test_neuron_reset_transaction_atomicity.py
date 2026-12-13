"""Late-failure and q8 block atomicity controls for neuron reset."""

from collections.abc import Mapping
from copy import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import (
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
)
from kamerton_canonical.engine import initialization as initialization_module
from kamerton_canonical.engine.registry import GradientRegistry, ParameterRegistry
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import FreezeSelection
from kamerton_canonical.optimizer.neuron_reset import neuron_reset
from kamerton_canonical.optimizer.neuron_reset import (
    neuron_reset_material as neuron_reset_material_module,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import OptimizerNeuronResetPorts
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    encode_neuron_reset_event,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import OptimizerParameterRegistryPort
from kamerton_canonical.optimizer.state_persistence.codec import (
    CODEC_BLOCK_SIZE,
    BlockwiseMomentEncoding,
    decode_moment,
    encode_second_moment,
)
from kamerton_canonical.optimizer.state_persistence.storage import (
    HybridBlockwiseAdamW8bitPayload,
    store_reset_payload,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest, apply_step
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.random_number_generation import RandomInputError
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.neuron_reset.test_neuron_reset_transaction import (
    _MAXIMUM_NEURON_RESET_GENERATION,
    _REPEATED_GENERATION,
    _adam_snapshot,
    _context,
    _request,
    _runner_reset_neurons,
)
from tests.neuron_reset.test_optimizer_neuron_reset_edges import _provider, _valid_inputs


def test_should_preserve_inputs_when_late_sampler_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two valid selections whose second private PRNG materialization refuses
    context = _context()
    request = _request(context, selected_coordinates=((0, 0), (0, 1)))
    before = _adam_snapshot(context, request)
    real_materialize = initialization_module._materialize_neuron_reset_weights_from_seed
    call_count = 0

    def fail_second_call(
        *,
        configuration: ModelConfiguration,
        parameter_seed: int,
        slice_address: NeuronResetSliceAddress,
    ) -> NeuronResetWeightSlices:
        nonlocal call_count
        call_count += 1
        if call_count == _REPEATED_GENERATION:
            raise RandomInputError("diagnostic sampler refusal")
        return real_materialize(
            configuration=configuration,
            parameter_seed=parameter_seed,
            slice_address=slice_address,
        )

    payload_store = Mock(wraps=store_reset_payload)
    monkeypatch.setattr(
        initialization_module, "_materialize_neuron_reset_weights_from_seed", fail_second_call
    )
    monkeypatch.setattr(neuron_reset_material_module, "store_reset_payload", payload_store)

    # When: the second sampler refuses after the first private materialization exists
    # Then: no state is stored or published and all request bytes remain unchanged
    with pytest.raises(RandomInputError, match="diagnostic sampler refusal"):
        _runner_reset_neurons(context, request)
    assert call_count == _REPEATED_GENERATION
    assert payload_store.call_count == 0
    assert _adam_snapshot(context, request) == before


def test_should_store_hybrid_payload_once_when_multiple_slices_share_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two selected cohorts intersect the same eligible q8 parameter blocks
    context = _context(q8=True)
    state = context[3]
    payload_store = Mock(wraps=store_reset_payload)
    monkeypatch.setattr(neuron_reset_material_module, "store_reset_payload", payload_store)

    # When: both logical resets complete in one hybrid transaction
    result = _runner_reset_neurons(
        context,
        _request(context, selected_coordinates=((0, 1), (0, 2))),
    )

    # Then: the complete post-reset logical payload is stored only once and receipt is preserved
    assert payload_store.call_count == 1
    assert result.optimizer_state.optimizer_variant == "hybrid_blockwise_adamw8bit"
    assert result.optimizer_state.cohort_ages.update_count == state.cohort_ages.update_count
    assert tuple(value.neuron_reset_generation for value in result.event.selected_slices) == (1, 1)


def test_should_preserve_nonintersecting_q8_block_bytes_when_other_block_resets() -> None:
    # Given: an admitted off-encoder-image q8 block outside the selected reset slice
    context = _context(applied=True, q8=True)
    state = context[3]
    payload = cast(HybridBlockwiseAdamW8bitPayload, state.payload)
    parameter_name = "blocks.00000000.up_projection.weight"
    prior_second = cast(BlockwiseMomentEncoding, payload.second_moment[parameter_name])
    codes = prior_second.moment_code.copy()
    scales = prior_second.moment_scale.copy()
    nonintersecting_start = CODEC_BLOCK_SIZE
    nonintersecting_stop = 2 * CODEC_BLOCK_SIZE
    codes.reshape(-1)[nonintersecting_start:nonintersecting_stop] = np.uint8(1)
    codes.reshape(-1)[nonintersecting_start] = np.uint8(255)
    scales[1] = np.nextafter(np.float32(0.0), np.float32(1.0))
    admissible_second = BlockwiseMomentEncoding(
        kind="unsigned_second_moment",
        moment_code=codes,
        moment_scale=scales,
    )
    second_moments = dict(payload.second_moment)
    second_moments[parameter_name] = admissible_second
    prior_payload = replace(payload, second_moment=second_moments)
    prior_state = replace(state, payload=prior_payload)
    prior_context = (*context[:3], prior_state, *context[4:])

    # When: intermediate row one resets wholly inside the preceding q8 block
    result = _runner_reset_neurons(prior_context, _request(prior_context))

    # Then: the intersecting block has the exact complete post-reset encoding
    result_payload = cast(HybridBlockwiseAdamW8bitPayload, result.optimizer_state.payload)
    result_second = cast(BlockwiseMomentEncoding, result_payload.second_moment[parameter_name])
    expected_logical = decode_moment(admissible_second).copy()
    expected_logical[1, :] = np.float32(0.0)
    expected_intersecting = encode_second_moment(expected_logical.reshape(-1)[:CODEC_BLOCK_SIZE])
    assert result_second.moment_code.reshape(-1)[:CODEC_BLOCK_SIZE].tobytes() == (
        expected_intersecting.moment_code.tobytes()
    )
    assert result_second.moment_scale[0:1].tobytes() == expected_intersecting.moment_scale.tobytes()

    # And: the unrelated admitted block retains its exact stored representation
    assert (
        result_second.moment_code.reshape(-1)[nonintersecting_start:nonintersecting_stop].tobytes()
        == admissible_second.moment_code.reshape(-1)[
            nonintersecting_start:nonintersecting_stop
        ].tobytes()
    )
    assert result_second.moment_scale[1:2].tobytes() == (
        admissible_second.moment_scale[1:2].tobytes()
    )


@pytest.mark.parametrize("operation", ("apply", "reset"), ids=("apply", "reset"))
@pytest.mark.parametrize(
    ("fault", "reason"),
    (
        ("generation", "did not adopt derived generation"),
        ("content", "changed authenticated bytes"),
    ),
    ids=("generation", "content"),
)
def test_should_refuse_publication_when_parameter_generation_or_content_is_not_adopted(
    operation: str, fault: str, reason: str
) -> None:
    # Given: a valid transaction and a truthful port except for one final adoption fault
    graph, optimizer, parameters, state, request = _valid_inputs()
    context = (
        graph,
        optimizer,
        parameters,
        state,
        request.neuron_reset_generation_ledger_payload,
        request.neuron_reset_generation_ledger_sha256,
    )
    before = _adam_snapshot(context, request)
    canonical_port = canonical_optimizer_parameter_registry_port()
    fault_count = 0

    def faulty_bind(
        registry: Mapping[str, FloatTensor], generation: str, fingerprint: str
    ) -> Mapping[str, FloatTensor]:
        nonlocal fault_count
        current_generation = canonical_port.generation_id(registry, fingerprint)
        if generation == current_generation:
            return canonical_port.bind_generation(registry, generation, fingerprint)
        fault_count += 1
        if fault == "generation":
            return canonical_port.bind_generation(
                registry, state.parameter_generation_id, fingerprint
            )
        changed = {name: tensor.copy() for name, tensor in registry.items()}
        changed[next(iter(changed))].flat[0] += np.float32(1.0)
        return ParameterRegistry(
            entries=changed,
            parameter_generation_id=generation,
            parameter_fingerprint_sha256=canonical_port.fingerprint(changed),
        )

    provider = cast(
        OptimizerParameterRegistryPort,
        SimpleNamespace(
            specifications=canonical_port.specifications,
            fingerprint=canonical_port.fingerprint,
            generation_id=canonical_port.generation_id,
            bind_generation=faulty_bind,
        ),
    )
    # When: apply or reset verifies the actual post-bind generation/content pair
    # Then: no result/state/event is returned and every borrowed input byte remains unchanged
    with pytest.raises(CanonicalReferenceError, match=reason):
        if operation == "apply":
            apply_step(
                parameter_plan=plan_parameter_shapes(graph),
                optimizer_configuration=optimizer,
                request=OptimizerStepRequest(
                    parameter_registry=parameters,
                    gradient_registry=GradientRegistry(
                        entries=parameters,
                        source_parameter_generation_id=state.parameter_generation_id,
                    ),
                    optimizer_state=state,
                    freeze_selection=FreezeSelection(update_cohort_ordinals=()),
                    phase_context=OptimizerOnlyContext(),
                ),
                parameter_registry_port=provider,
            )
        else:
            neuron_reset.reset_neurons(
                parameter_plan=plan_parameter_shapes(graph),
                optimizer_configuration=optimizer,
                current=(parameters, state),
                request=request,
                ports=OptimizerNeuronResetPorts(
                    parameter_registry_port=provider,
                    reset_material_provider=_provider(graph, optimizer),
                ),
            )
    assert fault_count == 1
    assert _adam_snapshot(context, request) == before


def test_should_refuse_reset_when_derived_event_generation_does_not_advance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: valid reset inputs and truthful registry behavior, but a faulty event derivation
    context = _context()
    request = _request(context)
    before = _adam_snapshot(context, request)

    def unchanged_generation(event: NeuronResetEvent) -> NeuronResetEvent:
        return replace(event, post_parameter_generation_id=event.pre_parameter_generation_id)

    event_binder = Mock(side_effect=unchanged_generation)
    payload_store = Mock(wraps=store_reset_payload)
    event_encoder = Mock(wraps=encode_neuron_reset_event)
    monkeypatch.setattr(neuron_reset, "bind_neuron_reset_event_generation", event_binder)
    monkeypatch.setattr(neuron_reset_material_module, "store_reset_payload", payload_store)
    monkeypatch.setattr(neuron_reset, "encode_neuron_reset_event", event_encoder)
    # When: the derived event repeats the pre-reset generation after truthful registry adoption
    # Then: no result is returned, state/event storage is not reached, and inputs remain exact
    with pytest.raises(CanonicalReferenceError, match="did not advance parameter_generation_id"):
        _runner_reset_neurons(context, request)
    assert event_binder.call_count == 1
    assert payload_store.call_count == 0
    assert event_encoder.call_count == 0
    assert _adam_snapshot(context, request) == before


@pytest.mark.parametrize(
    "failure",
    ("duplicate", "out-of-range", "digest", "state", "maximum"),
    ids=("duplicate", "out-of-range", "digest", "state", "maximum"),
)
def test_should_refuse_before_sampling_when_authority_is_invalid(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one malformed selection, digest, state, or maximum-generation authority
    context = _context()
    graph, _optimizer_value, _, state, _, _ = context
    request = _request(context)
    if failure == "duplicate":
        request = _request(context, selected_coordinates=((0, 1), (0, 1)))
    elif failure == "out-of-range":
        request = _request(context, selected_coordinates=((1, 0),))
    elif failure == "digest":
        request = _request(context, ledger_sha256="ff" * 32)
    elif failure == "state":
        request = _request(context, state=replace(state, parameter_generation_id="ff" * 32))
    else:
        maximum = NeuronResetGenerationLedger(
            initialization_event_identity_sha256=request.initialization_event_identity_sha256,
            neuron_reset_generation_entries=(
                NeuronResetGenerationEntry(
                    block_number=0,
                    intermediate_index=1,
                    neuron_reset_generation=_MAXIMUM_NEURON_RESET_GENERATION,
                ),
            ),
        )
        maximum_payload = encode_neuron_reset_generation_ledger(
            plan_parameter_shapes(graph), maximum
        )
        request = _request(
            context,
            ledger_payload=maximum_payload,
            ledger_sha256=neuron_reset_generation_ledger_sha256(maximum_payload),
        )
    before = _adam_snapshot(context, request)
    sampler = Mock(wraps=initialization_module._materialize_neuron_reset_weights_from_seed)
    payload_store = Mock(wraps=store_reset_payload)
    monkeypatch.setattr(
        initialization_module, "_materialize_neuron_reset_weights_from_seed", sampler
    )
    monkeypatch.setattr(neuron_reset_material_module, "store_reset_payload", payload_store)
    # When: complete preflight evaluates the invalid authority
    # Then: it refuses before sampling or storage and leaves every borrowed byte unchanged
    with pytest.raises(CanonicalReferenceError):
        _runner_reset_neurons(context, request)
    assert sampler.call_count == 0
    assert payload_store.call_count == 0
    assert _adam_snapshot(context, request) == before

"""Ordinary reset providers/events preserve complete Muon cohorts and peers."""

from copy import replace

import numpy as np
import pytest

from kamerton_canonical.configuration import OptimizerVariant, plan_parameter_shapes
from kamerton_canonical.configuration.consumed_versions import neuron_reset_event_versions
from kamerton_canonical.engine import initialize_parameters
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.muon.codebook import MUON_ZERO_CODE
from kamerton_canonical.optimizer.muon.codec import MuonMomentumEncoding
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import decode_neuron_reset_event
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    create_state,
    reset_neurons,
)
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.muon.reset_support import with_nonfixed_second_neuron
from tests.muon.support import apply_muon, muon_configuration, state_bytes
from tests.neuron_reset.test_optimizer_neuron_reset_edges import _configuration_record, _request
from tests.optimizer_state.optimizer_state_codec_support import graph


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_reset_exact_selected_momentum_when_real_provider_reinitializes_one_neuron(
    variant: OptimizerVariant,
) -> None:
    # Given: A warm Muon state with real canonical PRNG initialization and ordinary reset authority.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    record = _configuration_record(model, optimizer)
    values = initialize_parameters(model, authenticated_initialization_input())
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    warm = apply_muon(model, optimizer, values, initial)
    if variant == "muon_hybrid_blockwise8bit":
        warm = with_nonfixed_second_neuron(warm)
    before = state_bytes(model, warm.optimizer_state)
    _, _, initialization = produced_initialization_record_authority(record)
    ledger = create_neuron_reset_generation_ledger_root(initialization)
    request = _request(
        model,
        optimizer,
        warm.optimizer_state,
        ledger_payload=encode_neuron_reset_generation_ledger(plan_parameter_shapes(model), ledger),
    )
    # When: Actual provider authentication, reset, generation, ledger and event composition run.
    result = reset_neurons(
        authority=produced_optimizer_reset_authority(record),
        current=(warm.parameter_registry, warm.optimizer_state),
        request=request,
    )
    # Then: Selected up/gate rows and down column zero directly; every peer's stored bytes survive.
    assert type(result.optimizer_state.payload) is MuonHybridPayload
    assert type(warm.optimizer_state.payload) is MuonHybridPayload
    for name, momentum in result.optimizer_state.payload.muon_momentum.items():
        old = warm.optimizer_state.payload.muon_momentum[name]
        selected = (slice(None), 0) if ".down_projection." in name else (0, slice(None))
        peer = (slice(None), 1) if ".down_projection." in name else (1, slice(None))
        if type(momentum) is MuonMomentumEncoding:
            assert type(old) is MuonMomentumEncoding
            assert bool((momentum.moment_code[selected] == MUON_ZERO_CODE).all())
            assert momentum.moment_code[peer].tobytes() == old.moment_code[peer].tobytes()
            scale_selected = (slice(None), 0) if ".down_projection." in name else (0, slice(None))
            scale_peer = (slice(None), 1) if ".down_projection." in name else (1, slice(None))
            assert not momentum.moment_scale[scale_selected].view(np.uint32).any()
            assert (
                momentum.moment_scale[scale_peer].tobytes()
                == old.moment_scale[scale_peer].tobytes()
            )
        else:
            assert isinstance(old, np.ndarray)
            assert not momentum[selected].view(np.uint32).any()
            assert momentum[peer].tobytes() == old[peer].tobytes()
    assert (
        result.optimizer_state.cohort_ages.update_count
        == warm.optimizer_state.cohort_ages.update_count
    )
    assert state_bytes(model, warm.optimizer_state) == before
    decoded = decode_neuron_reset_event(
        model,
        result.event_payload,
        parameter_seed_identity=request.parameter_seed_identity,
        expected_byte_count=len(result.event_payload),
        expected_sha256=result.event_sha256,
    )
    assert decoded == result.event
    assert decoded.consumed_versions == neuron_reset_event_versions(variant)
    assert (
        dict(decoded.consumed_versions.spec_versions)["optimizer_age"]
        == "muon_hybrid_cohort_products_freeze_reset_v1"
    )
    with pytest.raises(CanonicalReferenceError, match="version"):
        replace(decoded, consumed_versions=neuron_reset_event_versions())

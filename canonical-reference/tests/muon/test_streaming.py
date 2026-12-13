"""Current bounded streamed state paths and exact continuation, not resident-only adapters."""

import hashlib
from copy import replace

import pytest

from kamerton_canonical.configuration import OptimizerVariant
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
    dump_state_to_stage_set,
    load_state_from_sources,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_artifact_stage import (
    runner_optimizer_artifact_stage_set,
)
from tests.muon.support import (
    apply_muon,
    muon_configuration,
    q8_state_record_fixture,
    state_bytes,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    parameters,
    with_state_records,
)
from tests.optimizer_state.test_optimizer_state_streaming import _MemorySource


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_continue_identically_when_actual_streamed_state_is_restored(
    variant: OptimizerVariant,
) -> None:
    # Given: An updated state, exact live parameter generation and ordinary private staging.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = candidate(model, optimizer, values)
    warm = apply_muon(model, optimizer, values, initial.optimizer_state)
    saved = replace(initial, optimizer_state=warm.optimizer_state)
    sources = dump_state_to_stage_set(
        bindings=bindings(model, optimizer, warm.parameter_registry),
        candidate=saved,
        stage_set=runner_optimizer_artifact_stage_set(),
    )
    # When: Actual bounded sources feed the staged TensorPack sink and complete semantic validation.
    loaded = load_state_from_sources(
        bindings=bindings(model, optimizer, warm.parameter_registry),
        sources=sources,
        descriptor_byte_count=len(sources.descriptor_bytes),
        descriptor_sha256=hashlib.sha256(sources.descriptor_bytes).hexdigest(),
    )
    direct = apply_muon(model, optimizer, warm.parameter_registry, warm.optimizer_state)
    resumed = apply_muon(model, optimizer, warm.parameter_registry, loaded.optimizer_state)
    # Then: Both trajectories have identical native generation, masters and persisted state bytes.
    assert (
        direct.optimizer_state.parameter_generation_id
        == resumed.optimizer_state.parameter_generation_id
    )
    assert tuple(value.tobytes() for value in direct.parameter_registry.values()) == tuple(
        value.tobytes() for value in resumed.parameter_registry.values()
    )
    assert state_bytes(model, direct.optimizer_state) == state_bytes(model, resumed.optimizer_state)


def test_should_discard_streamed_candidate_when_authenticated_q8_record_uses_reserved_code() -> (
    None
):
    # Given: A native code255 mutation with consistent TensorPack and outer descriptor hashes.
    fixture = q8_state_record_fixture()
    records = list(fixture.decoded_records)
    number = next(
        number for number, record in enumerate(records) if record.name.endswith(".moment_code")
    )
    records[number] = replace(records[number], payload=bytes([255]) + records[number].payload[1:])
    bad = with_state_records(fixture.payloads, tuple(records))
    state_source = _MemorySource(bad.state_tensorpack_bytes)
    ledger_source = _MemorySource(bad.neuron_reset_generation_ledger_bytes)
    sources = OptimizerStateArtifactSources(
        descriptor_bytes=bad.descriptor_bytes,
        state_tensorpack_source=state_source,
        neuron_reset_generation_ledger_source=ledger_source,
    )
    # When: The real nonseekable staged reader reaches its complete semantic commit boundary.
    with pytest.raises(ValueError, match="reserved"):
        load_state_from_sources(
            bindings=fixture.bindings,
            sources=sources,
            descriptor_byte_count=len(bad.descriptor_bytes),
            descriptor_sha256=hashlib.sha256(bad.descriptor_bytes).hexdigest(),
        )
    # Then: Both private sources close and no partial candidate or mutation escapes.
    assert state_source.closed and ledger_source.closed
    assert state_bytes(fixture.model, fixture.candidate.optimizer_state) == (
        fixture.before_state_bytes
    )

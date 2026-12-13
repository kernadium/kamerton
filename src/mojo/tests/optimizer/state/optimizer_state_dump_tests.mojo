"""BDD tests for canonical authenticated optimizer-state dumping."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.optimizer import (
    create_state,
    dump_state,
    load_state,
    OptimizerMomentKind,
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from tests.graph.graph_forward_support import _model
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.optimizer.state.optimizer_state_create_support import (
    _codec_encoded,
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _CONFIGURATION_SHA256,
    _fixture,
    _hash,
    _INITIALIZATION_SHA256,
    _payloads,
    _small_model,
    _VALID,
)


def _load_candidate(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
) raises -> OptimizerStateAndLedger:
    var fixture = _fixture(model, "adamw32", _source_generation(source), _VALID)
    var payloads = _payloads(fixture)
    var execution = _execution("fp32")
    try:
        return load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            UInt64(len(fixture.descriptor_bytes)),
            fixture.descriptor_sha256,
        )
    except error:
        raise Error(
            "unexpected_optimizer_state_load_refusal:" + error.identifier()
        )


def _create_state(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
) raises -> OptimizerState:
    try:
        return create_state(configuration, model, source)
    except error:
        raise Error(
            "unexpected_optimizer_state_create_refusal:" + error.identifier()
        )


def _candidate(
    var state: OptimizerState,
    generation: UInt32 = 3,
) -> OptimizerStateAndLedger:
    var entries = List[NeuronResetGenerationEntry]()
    entries.append(
        NeuronResetGenerationEntry(
            _block_number=0,
            _intermediate_index=2,
            _neuron_reset_generation=generation,
        )
    )
    var ledger = NeuronResetGenerationLedger(_INITIALIZATION_SHA256, entries^)
    return OptimizerStateAndLedger(state^, ledger^)


def _dump(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
    candidate: OptimizerStateAndLedger,
) raises -> OptimizerStateArtifactPayloads:
    var execution = _execution("fp32")
    try:
        return dump_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            candidate,
        )
    except error:
        raise Error(
            "unexpected_optimizer_state_dump_refusal:" + error.identifier()
        )


def _refusal(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
    candidate: OptimizerStateAndLedger,
) raises -> String:
    var execution = _execution("fp32")
    try:
        _ = dump_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            candidate,
        )
    except error:
        return error.identifier()
    return "not_refused"


def test_should_emit_all_three_canonical_members_when_candidate_authenticates() raises:
    # Given: One loaded exact AdamW32 state-and-ledger adoption candidate.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var fixture = _fixture(model, "adamw32", _source_generation(source), _VALID)
    var candidate = _load_candidate(configuration, model, source)
    # When: Dump authenticates the candidate and canonically emits all members.
    var dumped = _dump(configuration, model, source, candidate)
    var descriptor = dumped.descriptor_bytes()
    var state = dumped.state_tensorpack_bytes()
    var ledger = dumped.neuron_reset_generation_ledger_bytes()
    # Then: Every byte matches the independently assembled load fixture exactly.
    assert_equal(descriptor, fixture.descriptor_bytes)
    assert_equal(state, fixture.state_tensorpack_bytes)
    assert_equal(ledger, fixture.ledger_bytes)
    assert_equal(_hash(descriptor), fixture.descriptor_sha256)


def test_should_retain_owned_members_when_returned_views_are_mutated() raises:
    # Given: A successful dump whose three public member views are independent copies.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var candidate = _load_candidate(configuration, model, source)
    var dumped = _dump(configuration, model, source, candidate)
    var descriptor = dumped.descriptor_bytes()
    var state = dumped.state_tensorpack_bytes()
    var ledger = dumped.neuron_reset_generation_ledger_bytes()
    var original_descriptor_first = descriptor[0]
    var original_state_first = state[0]
    var original_ledger_first = ledger[0]
    # When: A caller mutates every returned view after atomic publication.
    descriptor[0] ^= UInt8(0xFF)
    state[0] ^= UInt8(0xFF)
    ledger[0] ^= UInt8(0xFF)
    # Then: The privately owned complete artifact remains byte-identical.
    assert_equal(dumped.descriptor_bytes()[0], original_descriptor_first)
    assert_equal(dumped.state_tensorpack_bytes()[0], original_state_first)
    assert_equal(
        dumped.neuron_reset_generation_ledger_bytes()[0],
        original_ledger_first,
    )


def test_should_refuse_without_publication_when_candidates_are_invalid_or_mismatched() raises:
    # Given: Candidates with a stale generation, wrong variant, or invalid ledger.
    var model = _small_model()
    var source = _source(model)
    var adam = _optimizer_configuration("adamw32")
    var hybrid = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var stale_candidate = _load_candidate(adam, model, source)
    var changed_model = _model(
        output_bias=False,
        output_width=1,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )
    var changed_source = _source(changed_model, 1)
    var wrong_variant_candidate = _load_candidate(adam, model, source)
    var invalid_ledger_state = _create_state(adam, model, source)
    var invalid_ledger_candidate = _candidate(invalid_ledger_state^, 0)
    # When: Each malformed candidate crosses the dump authentication boundary.
    var stale = _refusal(
        adam,
        changed_model,
        changed_source,
        stale_candidate,
    )
    var wrong_variant = _refusal(
        hybrid,
        model,
        source,
        wrong_variant_candidate,
    )
    var invalid_ledger = _refusal(
        adam,
        model,
        source,
        invalid_ledger_candidate,
    )
    # Then: Stable typed refusals escape and no partial member set is returned.
    assert_equal(stale, "parameter_generation_mismatch")
    assert_equal(
        wrong_variant, "incompatible_optimizer_state:optimizer_variant"
    )
    assert_equal(invalid_ledger, "invalid_neuron_reset_ledger")


def test_should_roundtrip_without_reencoding_when_current_state_is_hybrid_q8() raises:
    # Given: Actual eligible matrix q8 moments and an ordinary FP32 master.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var state = _create_state(configuration, model, source)
    var candidate = _candidate(state^)
    # A negative-only block is deliberately not a decode/reencode fixed point:
    # code 0 stores -0.992968738 at the ORIGINAL absmax 1, not a rescaled endpoint.
    var negative = List[UInt32]()
    for _ in range(4096):
        negative.append(UInt32(0xBF800000))
    candidate._optimizer_state._parameter_states[
        0
    ]._first_moment = _codec_encoded(negative, OptimizerMomentKind.first)
    # When: Current storage is published, admitted, and published once more.
    var payloads = _dump(configuration, model, source, candidate)
    var execution = _execution("fp32")
    var descriptor = payloads.descriptor_bytes()
    var descriptor_sha256 = _hash(descriptor)
    var loaded: OptimizerStateAndLedger
    try:
        loaded = load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            UInt64(len(descriptor)),
            descriptor_sha256,
        )
    except error:
        raise Error("unexpected_hybrid_load_refusal:" + error.identifier())
    var republished = _dump(configuration, model, source, loaded)
    # Then: Complete authenticated artifacts retain their original bytes.
    assert_equal(
        payloads.state_tensorpack_bytes(), republished.state_tensorpack_bytes()
    )
    assert_equal(payloads.descriptor_bytes(), republished.descriptor_bytes())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

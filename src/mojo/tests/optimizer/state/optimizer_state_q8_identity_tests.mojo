"""Closed codec admission before positive-scale unsigned moment decoding."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _codec_identity,
    _derive_compatibility,
    _encode_compatibility,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _codec_encoded,
    _optimizer_configuration,
    _source,
)
from tests.optimizer.state.optimizer_state_dump_tests import (
    _create_state,
    _candidate,
    _dump,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _Fixture,
    _hash,
    _CONFIGURATION_SHA256,
)
from tests.byte_support import _bytes
from tests.optimizer.state.optimizer_state_compatibility_tests import (
    _load_fixture,
    _load_refusal,
    _replace_descriptor,
)


def _positive_scale_fixture(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    source: _EngineParameterSource,
) raises -> _Fixture:
    var state = _create_state(optimizer, model, source)
    var candidate = _candidate(state^)
    var values = List[UInt32](length=4096, fill=UInt32(0))
    values[1] = UInt32(0x3F800000)
    candidate._optimizer_state._parameter_states[
        0
    ]._second_moment = _codec_encoded(values, OptimizerMomentKind.second)
    var saved = _dump(optimizer, model, source, candidate)
    var descriptor = saved.descriptor_bytes()
    var descriptor_sha256 = _hash(descriptor)
    return _Fixture(
        descriptor^,
        saved.state_tensorpack_bytes(),
        saved.neuron_reset_generation_ledger_bytes(),
        descriptor_sha256,
    )


def _copy_fixture(fixture: _Fixture) -> _Fixture:
    return _Fixture(
        fixture.descriptor_bytes.copy(),
        fixture.state_tensorpack_bytes.copy(),
        fixture.ledger_bytes.copy(),
        fixture.descriptor_sha256,
    )


def _unselected_codec_fixture(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    source: _Fixture,
) raises -> _Fixture:
    var execution = _execution("fp32")
    var projection: List[UInt8]
    try:
        projection = _encode_compatibility(
            _derive_compatibility(model, optimizer, execution)
        )
    except error:
        raise Error("codec_fixture_projection:" + error.identifier())
    var unsupported = _bytes(
        String(from_utf8=projection).replace(
            "dynamic_blockwise_q8_moment_tensors_v1",
            "dynamic_blockwise_q8_moment_tensors_v2",
        )
    )
    var fixture = _copy_fixture(source)
    _replace_descriptor(
        fixture, String(from_utf8=projection), String(from_utf8=unsupported)
    )
    _replace_descriptor(fixture, _hash(projection), _hash(unsupported))
    return fixture^


def test_should_refuse_unselected_codec_before_decode_when_unsigned_code_zero_has_positive_scale() raises:
    # Given: Authenticated current q8 state with code0 at scale one and a v1 codec mutation.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var source = _source(model)
    var optimizer = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var execution = _execution("fp32")
    var current = _positive_scale_fixture(model, optimizer, source)
    var loaded = _load_fixture(
        model, optimizer, execution, _CONFIGURATION_SHA256, source, current
    )
    var code: UInt8
    var scale: UInt32
    try:
        code = loaded._optimizer_state.moment_q8_codes_at(
            0, OptimizerMomentKind.second
        )[0]
        scale = loaded._optimizer_state.moment_q8_scale_bits_at(
            0, OptimizerMomentKind.second
        )[0]
    except error:
        raise Error("positive_scale_control:" + error.identifier())
    assert_equal(code, UInt8(0))
    assert_equal(scale, UInt32(0x3F800000))
    var unselected = _unselected_codec_fixture(model, optimizer, current)
    var unselected_bad_payload = _copy_fixture(unselected)
    unselected_bad_payload.state_tensorpack_bytes[0] ^= UInt8(1)
    var current_bad_payload = _copy_fixture(current)
    current_bad_payload.state_tensorpack_bytes[0] ^= UInt8(1)
    # When: The full load boundary sees valid or deliberately corrupt moment payloads.
    var codec_refusal = _load_refusal(
        model, optimizer, execution, source, unselected
    )
    var ordering_refusal = _load_refusal(
        model, optimizer, execution, source, unselected_bad_payload
    )
    var payload_refusal = _load_refusal(
        model, optimizer, execution, source, current_bad_payload
    )
    # Then: Unselected codec always fails first; the current-codec payload control reaches decode.
    assert_equal(codec_refusal, "invalid_descriptor")
    assert_equal(ordering_refusal, "invalid_descriptor")
    assert_equal(payload_refusal, "invalid_state_tensorpack")


def test_should_preserve_fp32_identity_when_current_codec_is_selected() raises:
    # Given: The two existing optimizer variants.
    var fp32: String
    var q8: String
    # When: Their closed codec identities are selected.
    try:
        fp32 = _codec_identity("adamw32")
        q8 = _codec_identity("hybrid_blockwise_adamw8bit")
    except error:
        raise Error("codec_identity:" + error.identifier())
    # Then: Only blockwise-q8 uses its selected v2 identity.
    assert_equal(fp32, "fp32_moment_tensors_v1")
    assert_equal(q8, "dynamic_blockwise_q8_moment_tensors_v1")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

"""BDD tests for reset sampling addresses and authenticated retained receipts."""

from std.collections import List
from std.testing import (
    assert_equal,
    TestSuite,
)
from kamerton_mojo.optimizer import (
    OptimizerResetEvent,
    OptimizerResetMaterialResult,
    OptimizerResetSliceMaterial,
)
from kamerton_mojo.cryptography import _hex_digit
from kamerton_mojo.optimizer.reset.reset_evidence import (
    _complete_reset_evidence,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import (
    _encode_reset_generation_projection,
)
from kamerton_mojo.runner.reset.reset_material_provider import (
    NativeResetMaterialProvider,
    CapturedResetMaterialProvider,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    admit_reset_event,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import _encode_event
from kamerton_mojo.random_number_generation.normal_conversion import (
    _neuron_reset_normal_address,
)
from tests.optimizer.reset.optimizer_reset_state_support import (
    _INITIALIZATION_SHA256,
    _NEXT_GENERATION,
    _PRNG_SEMANTICS_ID,
    _UNKNOWN_PRNG_TOKEN,
)
from tests.optimizer.reset.optimizer_reset_material_support import (
    _address_refusal,
)
from tests.optimizer.reset.optimizer_reset_evidence_support import (
    _hybrid_reset_evidence_fixture,
    _retained_event_payload,
)


def test_should_match_complete_explicit_neuron_reset_address_domain_when_mapping_checked_neuron_reset_coordinates() raises:
    # Given: First, generation-stride, and complete-boundary PRNG-001 coordinates.
    var first_stream: UInt64
    var first_counter: UInt64
    var first_lane: UInt8
    var second_lane: UInt8
    var stride_stream: UInt64
    var boundary_stream: UInt64
    var boundary_counter: UInt64
    var boundary_first_lane: UInt8
    var boundary_second_lane: UInt8
    try:
        var first = _neuron_reset_normal_address(1, 2, 1, 0)
        var stride = _neuron_reset_normal_address(1, 2, 2, 0)
        var boundary = _neuron_reset_normal_address(
            300000000, 4611686014132420608, 30023997, 255
        )
        first_stream = first.stream_id
        first_counter = first.block_counter
        first_lane = first.first_lane
        second_lane = first.second_lane
        stride_stream = stride.stream_id
        boundary_stream = boundary.stream_id
        boundary_counter = boundary.block_counter
        boundary_first_lane = boundary.first_lane
        boundary_second_lane = boundary.second_lane
    except error:
        raise Error(
            "unexpected_neuron_reset_address_refusal:" + error.identifier()
        )
    # When: The checked reset address map derives streams, counters, and lanes.
    var zero_ordinal = _address_refusal(0, 0, 1, 0)
    var zero_generation = _address_refusal(1, 0, 0, 0)
    var element_tail = _address_refusal(1, 4611686014132420609, 1, 0)
    # Then: Exact KATs match and every excluded coordinate refuses.
    assert_equal(first_stream, UInt64(0x4000000000000080))
    assert_equal(first_counter, UInt64(2))
    assert_equal(first_lane, UInt8(0))
    assert_equal(second_lane, UInt8(1))
    assert_equal(stride_stream, UInt64(0x40000008F0D18180))
    assert_equal(boundary_stream, UInt64(0x4FFFFFFD2D8CBC7F))
    assert_equal(boundary_counter, UInt64(4611686014132420608))
    assert_equal(boundary_first_lane, UInt8(2))
    assert_equal(boundary_second_lane, UInt8(3))
    assert_equal(zero_ordinal, "random_matrix_ordinal_out_of_range")
    assert_equal(zero_generation, "neuron_reset_generation_out_of_range")
    assert_equal(element_tail, "neuron_reset_block_counter_out_of_range")


def test_should_sample_native_reset_material_with_original_matrix_addresses_when_materializing_authenticated_reset_slices() raises:
    # Given: The existing independently exercised reference provider and authenticated generation-one request.
    var fixture = _hybrid_reset_evidence_fixture()
    var request = fixture.prepared.material_request()
    var actual: OptimizerResetMaterialResult
    var captured: OptimizerResetMaterialResult
    # When: Native and captured providers materialize the same authenticated reset addresses.
    try:
        var provider = NativeResetMaterialProvider(
            fixture.model, UInt64(0), _INITIALIZATION_SHA256
        )
        actual = provider.materialize_reset_material(request)
        var cached = CapturedResetMaterialProvider(actual.copy())
        captured = cached.materialize_reset_material(request)
    except error:
        raise Error(
            "unexpected_native_reset_material_refusal:" + error.identifier()
        )
    # Then: Up/gate rows and the strided down column have exact reference FP32 words and digest identities.
    assert_equal(actual.slice_count(), fixture.material.slice_count())
    for index in range(Int(actual.slice_count())):
        var left: OptimizerResetSliceMaterial
        var right: OptimizerResetSliceMaterial
        var repeated: OptimizerResetSliceMaterial
        try:
            left = actual.slice_at(UInt64(index))
            right = fixture.material.slice_at(UInt64(index))
            repeated = captured.slice_at(UInt64(index))
        except error:
            raise Error(
                "unexpected_native_reset_slice_refusal:" + error.identifier()
            )
        assert_equal(
            left.up_projection_row().payload(),
            right.up_projection_row().payload(),
        )
        assert_equal(
            left.gate_projection_row().payload(),
            right.gate_projection_row().payload(),
        )
        assert_equal(
            left.down_projection_column().payload(),
            right.down_projection_column().payload(),
        )
        assert_equal(
            left.down_projection_column().payload_sha256(),
            right.down_projection_column().payload_sha256(),
        )
        assert_equal(
            left.down_projection_column().payload(),
            repeated.down_projection_column().payload(),
        )


def test_should_omit_post_generation_key_from_exact_fresh_reset_projection_when_encoding_the_pre_generation_projection() raises:
    # Given: A complete real reset projection, independent of any chosen post-generation identity.
    var fixture = _hybrid_reset_evidence_fixture()
    var projection: List[UInt8]
    var completed: List[UInt8]
    # When: The prepared reset is encoded before and after its recorded generation is bound.
    try:
        projection = _encode_reset_generation_projection(fixture.prepared)
        var evidence = _complete_reset_evidence(
            fixture.prepared, _NEXT_GENERATION
        )
        completed = evidence.reset_artifacts().event_payload()
    except error:
        raise Error(
            "unexpected_reset_generation_projection_refusal:"
            + error.identifier()
        )
    var projection_text = String(from_utf8=projection)
    var event_text = String(from_utf8=completed)
    # Then: Exactly the full member is omitted; no null, dummy value or other evidence alteration is admitted.
    assert_equal(
        projection_text,
        event_text.replace(
            ',"post_parameter_generation_id":"' + _NEXT_GENERATION + '"', ""
        ),
    )
    assert_equal("post_parameter_generation_id" in projection_text, False)


def test_should_decode_exact_retained_event_without_recomputing_its_recorded_generation_when_admitting_a_historical_reset_receipt() raises:
    # Given: Actual prepared material/evidence with an independently recorded generation identity.
    var fixture = _hybrid_reset_evidence_fixture()
    var event_bytes: List[UInt8]
    try:
        var evidence = _complete_reset_evidence(
            fixture.prepared, _NEXT_GENERATION
        )
        event_bytes = evidence.reset_artifacts().event_payload()
    except _:
        raise Error("retained_reset_test_event_completion_failed")
    var payload = _retained_event_payload(event_bytes)
    var decoded: OptimizerResetEvent
    # When: The historical receipt decoder authenticates the retained event payload.
    try:
        decoded = admit_reset_event(payload)
    except error:
        raise Error("retained_reset_test_admission_failed:" + error.message())
    # Then: Historical decoding authenticates typed bytes, not a fresh reset or generation derivation.
    assert_equal(decoded.post_parameter_generation_id(), _NEXT_GENERATION)
    assert_equal(
        decoded.initialization_event_identity_sha256(), _INITIALIZATION_SHA256
    )
    var encoded: List[UInt8]
    try:
        encoded = _encode_event(decoded)
    except _:
        raise Error("retained_reset_test_reencoding_failed")
    assert_equal(encoded, event_bytes)


def test_should_refuse_wrong_semantic_law_or_noncanonical_bytes_when_admitting_mutated_reset_receipts() raises:
    # Given: Exact retained reset bytes with independently updated artifact authentication.
    var fixture = _hybrid_reset_evidence_fixture()
    var event_bytes: List[UInt8]
    try:
        var evidence = _complete_reset_evidence(
            fixture.prepared, _NEXT_GENERATION
        )
        event_bytes = evidence.reset_artifacts().event_payload()
    except _:
        raise Error("retained_reset_test_event_completion_failed")
    var event_text = String(from_utf8=event_bytes)
    # When: Semantic identity and canonical spelling are mutated separately before admission.
    for noncanonical in [False, True]:
        var damaged = event_text.replace(
            '{"action_identity_sha256":', '{ "action_identity_sha256":'
        ) if noncanonical else event_text.replace(
            _PRNG_SEMANTICS_ID, _UNKNOWN_PRNG_TOKEN
        )
        assert_equal(damaged != event_text, True)
        var bytes = List[UInt8]()
        for byte in damaged.as_bytes():
            bytes.append(byte)
        # Authentication is independently updated, so refusal must come from the actual retained codec.
        var payload = _retained_event_payload(bytes)
        var code = Int32(0)
        try:
            _ = admit_reset_event(payload)
        except error:
            code = error.exit_code()
        # Then: Both authenticated mutations receive retained-codec format refusal.
        assert_equal(code, Int32(4))


def test_should_preserve_seed_hex_digits_when_all_nibbles_are_encoded() raises:
    # Given: The complete canonical sixteen-digit table used by masked seed nibbles.
    var expected: List[String] = [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
    ]
    var actual = List[String](capacity=16)
    # When: Every admitted nibble is converted by the canonical seed encoder.
    for value in range(16):
        actual.append(_hex_digit(UInt8(value)))
    # Then: All sixteen digits match; no out-of-contract byte behavior is frozen.
    for value in range(16):
        assert_equal(actual[value], expected[value])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

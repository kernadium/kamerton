"""BDD tests for authenticated fresh optimizer-state construction."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
)
from kamerton_mojo.optimizer.state import OptimizerMomentStorage
from tests.graph.graph_forward_support import _model
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import (
    _q8_payload,
    _q8_codebook_upload_request,
)
from kamerton_mojo.optimizer.q8.q8_codec import (
    _decode_q8,
    _validate_q8,
    _nearest_q8,
    _q8_table,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    cpu_encode_q8_moment,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _WRONG_COUNT,
    _WRONG_NAME,
    _WRONG_SHAPE,
    _INVALID_GENERATION,
    _NONFINITE_VALUE,
    _optimizer_configuration,
    _source,
    _create,
    _source_generation,
    _parameter_name,
    _parameter_shape,
    _storage_kind,
    _fp32_bits,
    _q8_codes,
    _q8_scales,
    _product_bits,
    _element_count,
    _all_u32,
    _all_u8,
    _first_parameter_state,
    _codec_encoded,
    _refusal,
    _signed_q8_known_answer_values,
    _assert_signed_q8_scale_one_and_zero_tail,
)


def test_should_publish_complete_positive_zero_adamw32_state_when_creating_fresh_adamw32_state() raises:
    # Given: An asymmetric plan and a zero-copy adapter over one finite generation.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    # When: Fresh AdamW32 state is created through the consumer-owned source port.
    var state = _create(configuration, model, source)
    # Then: Every moment is fresh independent fp32 storage and OPT-AGE-001 age is complete.
    assert_equal(state.optimizer_variant().identifier(), "adamw32")
    assert_equal(state.parameter_generation_id(), _source_generation(source))
    assert_equal(state.parameter_state_count(), UInt64(7))
    for parameter_index in range(Int(state.parameter_state_count())):
        var logical_index = UInt64(parameter_index)
        var element_count = _element_count(
            _parameter_shape(state, logical_index)
        )
        assert_equal(
            _storage_kind(
                state, logical_index, OptimizerMomentKind.first
            ).identifier(),
            OptimizerMomentStorageKind.fp32.identifier(),
        )
        assert_equal(
            _storage_kind(
                state, logical_index, OptimizerMomentKind.second
            ).identifier(),
            OptimizerMomentStorageKind.fp32.identifier(),
        )
        var first = _fp32_bits(state, logical_index, OptimizerMomentKind.first)
        var second = _fp32_bits(
            state, logical_index, OptimizerMomentKind.second
        )
        assert_equal(UInt64(len(first)), element_count)
        assert_equal(UInt64(len(second)), element_count)
        assert_equal(_all_u32(first, UInt32(0)), True)
        assert_equal(_all_u32(second, UInt32(0)), True)
    assert_equal(_parameter_name(state, 0), "input_projection.weight")
    assert_equal(state.cohort_count(), UInt64(10))
    for cohort_ordinal in range(Int(state.cohort_count())):
        assert_equal(
            _product_bits(
                state, OptimizerMomentKind.first, UInt64(cohort_ordinal)
            ),
            UInt32(0x3F800000),
        )
        assert_equal(
            _product_bits(
                state, OptimizerMomentKind.second, UInt64(cohort_ordinal)
            ),
            UInt32(0x3F800000),
        )
    assert_equal(state.update_count(), UInt64(0))


def test_should_use_q8_only_for_eligible_matrix_weights_when_creating_fresh_hybrid_state() raises:
    # Given: Five 4096-element matrices and two 4096-element normalization vectors.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=1,
        model_width=4096,
        intermediate_width=1,
    )
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    # When: Fresh hybrid state derives representation solely from plan metadata.
    var state = _create(configuration, model, source)
    # Then: Matrix moments use role-specific zero codes; normalization stays fp32.
    for parameter_index in range(Int(state.parameter_state_count())):
        var logical_index = UInt64(parameter_index)
        var uses_q8 = (
            parameter_index == 0
            or parameter_index == 2
            or parameter_index == 3
            or parameter_index == 4
            or parameter_index == 6
        )
        if uses_q8:
            var first_codes = _q8_codes(
                state, logical_index, OptimizerMomentKind.first
            )
            var second_codes = _q8_codes(
                state, logical_index, OptimizerMomentKind.second
            )
            assert_equal(
                _storage_kind(
                    state, logical_index, OptimizerMomentKind.first
                ).identifier(),
                OptimizerMomentStorageKind.blockwise_q8.identifier(),
            )
            assert_equal(
                _all_u8(
                    first_codes,
                    UInt8(127),
                ),
                True,
            )
            assert_equal(
                _all_u8(
                    second_codes,
                    UInt8(0),
                ),
                True,
            )
            var first_scales = _q8_scales(
                state, logical_index, OptimizerMomentKind.first
            )
            var second_scales = _q8_scales(
                state, logical_index, OptimizerMomentKind.second
            )
            assert_equal(len(first_codes), 4096)
            assert_equal(len(second_codes), 4096)
            assert_equal(len(first_scales), 16)
            assert_equal(len(second_scales), 16)
            assert_equal(_all_u32(first_scales, UInt32(0)), True)
            assert_equal(_all_u32(second_scales, UInt32(0)), True)
        else:
            assert_equal(
                _storage_kind(
                    state, logical_index, OptimizerMomentKind.first
                ).identifier(),
                OptimizerMomentStorageKind.fp32.identifier(),
            )


def test_should_observe_q8_threshold_and_partial_final_block_when_creating_threshold_adjacent_matrices() raises:
    # Given: Matrix extents immediately below, at, and above the 4096 threshold.
    var below_model = _model(
        output_bias=False,
        output_width=1,
        input_width=273,
        model_width=15,
        intermediate_width=1,
    )
    var exact_model = _model(
        output_bias=False,
        output_width=1,
        input_width=256,
        model_width=16,
        intermediate_width=1,
    )
    var above_model = _model(
        output_bias=False,
        output_width=1,
        input_width=241,
        model_width=17,
        intermediate_width=1,
    )
    # When: Each complete fresh hybrid candidate is constructed.
    var below = _first_parameter_state(below_model)
    var exact = _first_parameter_state(exact_model)
    var above = _first_parameter_state(above_model)
    # Then: 4095 is fp32, 4096 is 16 q8 blocks, and 4097 has a 17th partial block.
    assert_equal(
        _storage_kind(below, 0, OptimizerMomentKind.first).identifier(),
        OptimizerMomentStorageKind.fp32.identifier(),
    )
    assert_equal(
        _storage_kind(exact, 0, OptimizerMomentKind.first).identifier(),
        OptimizerMomentStorageKind.blockwise_q8.identifier(),
    )
    assert_equal(
        _storage_kind(above, 0, OptimizerMomentKind.first).identifier(),
        OptimizerMomentStorageKind.blockwise_q8.identifier(),
    )
    assert_equal(len(_q8_scales(exact, 0, OptimizerMomentKind.first)), 16)
    assert_equal(len(_q8_scales(above, 0, OptimizerMomentKind.first)), 17)


def test_should_preserve_codebook_upload_and_lower_code_midpoint_ties_when_reading_current_codebooks() raises:
    # Given: Both full committed role-specific q8 tables and midpoint probes.
    # When: Their actual upload bytes, anchor entries, and lower-code tie choices are read.
    # Then: Upload integrity and independent numerical anchors/tie codes match.
    # The runtime adapter's typed raw request retains those exact owned bytes;
    # it cannot select another codebook or regenerate floating-point values.
    var upload = _q8_codebook_upload_request()
    assert_equal(upload.signed, _q8_payload[_SIGNED_Q8_CODEBOOK_BITS]())
    assert_equal(upload.unsigned, _q8_payload[_UNSIGNED_Q8_CODEBOOK_BITS]())
    assert_equal(_sha256_hex(upload.signed), upload.signed_sha256)
    assert_equal(_sha256_hex(upload.unsigned), upload.unsigned_sha256)
    var signed = _q8_table(OptimizerMomentKind.first)
    var unsigned = _q8_table(OptimizerMomentKind.second)
    assert_equal(signed[0], UInt32(0xBF7E3333))
    assert_equal(signed[127], UInt32(0))
    assert_equal(signed[255], UInt32(0x3F800000))
    assert_equal(unsigned[254], UInt32(0x3F7F199A))
    assert_equal(
        _nearest_q8(bitcast[DType.float32](UInt32(0xBF78CCCD)), signed),
        UInt8(1),
    )
    assert_equal(
        _nearest_q8(bitcast[DType.float32](UInt32(0x3DDB3333)), unsigned),
        UInt8(127),
    )


def test_should_encode_current_q8_scale_one_zeros_partial_and_subnormal_blocks_when_encoding_known_answer_blocks() raises:
    # Given: Exact signed, subnormal, and unsigned codebook known-answer vectors.
    var values = _signed_q8_known_answer_values()
    # When: Each vector is encoded with its role-specific current q8 codebook.
    var encoded = _codec_encoded(values, OptimizerMomentKind.first)
    # Then: Codes and scales retain every committed known-answer byte.
    _assert_signed_q8_scale_one_and_zero_tail(encoded)
    var codes: List[UInt8]
    var scales: List[UInt32]
    var tiny: List[UInt32] = [0x00000009, 0x80000009, 0x0000004F]
    var subnormal = _codec_encoded(tiny, OptimizerMomentKind.first)
    try:
        codes = subnormal.q8_codes()
        scales = subnormal.q8_scale_bits()
    except error:
        raise Error("unexpected_q8_read_refusal:" + error.identifier())
    assert_equal(codes, [UInt8(191), UInt8(63), UInt8(255)])
    assert_equal(scales, [UInt32(0x0000004F)])
    var unsigned_values: List[UInt32] = [
        0,
        0x322BCC77,
        0x358637BD,
        0x38D1B717,
        0x3C23D70A,
        0x3DCCCCCD,
        0x3F000000,
        0x3F800000,
    ]
    var unsigned = _codec_encoded(unsigned_values, OptimizerMomentKind.second)
    try:
        codes = unsigned.q8_codes()
        scales = unsigned.q8_scale_bits()
    except error:
        raise Error("unexpected_q8_read_refusal:" + error.identifier())
    assert_equal(
        codes,
        [
            UInt8(0),
            UInt8(0),
            UInt8(2),
            UInt8(14),
            UInt8(62),
            UInt8(126),
            UInt8(183),
            UInt8(255),
        ],
    )
    assert_equal(scales, [UInt32(0x3F800000)])


def test_should_decode_negative_absmax_without_rescaling_or_reencoding_when_decoding_signed_q8_storage() raises:
    # Given: One negative absolute maximum in a signed q8 moment.
    var values: List[UInt32] = [UInt32(0xBF800000)]
    var encoded = _codec_encoded(values, OptimizerMomentKind.first)
    var codes: List[UInt8]
    var scales: List[UInt32]
    var decoded: List[UInt32]
    try:
        codes = encoded.q8_codes()
        scales = encoded.q8_scale_bits()
        # When: Stored signed codes and scales are decoded without reencoding.
        decoded = _decode_q8(codes, scales, OptimizerMomentKind.first)
    except error:
        raise Error("unexpected_q8_decode_refusal:" + error.identifier())
    # Then: The lower endpoint remains the committed decoded value and scale.
    assert_equal(codes, [UInt8(0)])
    assert_equal(scales, [UInt32(0x3F800000)])
    assert_equal(decoded, [UInt32(0xBF7E3333)])


def test_should_preserve_untouched_q8_bytes_and_reencode_only_touched_blocks_when_encoding_a_partially_active_q8_candidate() raises:
    # Given: An untouched first block and an active zero-valued final block.
    var values = List[Float32]()
    var old_codes = List[UInt8]()
    for _ in range(256):
        values.append(bitcast[DType.float32](UInt32(0xBF7E3333)))
        old_codes.append(UInt8(0))
    values.append(Float32(0))
    old_codes.append(UInt8(255))
    var scales: List[Float32] = [Float32(1.0), Float32(1.0)]
    var touched: List[UInt8] = [UInt8(0), UInt8(1)]
    # When: Only the active block is encoded into the candidate.
    var encoded = cpu_encode_q8_moment(
        values,
        old_codes,
        scales,
        _q8_payload[_SIGNED_Q8_CODEBOOK_BITS](),
        touched,
        Int32(0),
        Int32(2),
    )
    assert_equal(encoded.status, Int32(0))
    var code_slot = encoded.codes.take()
    var scale_slot = encoded.scales.take()
    var codes = code_slot.data.copy()
    var observed_scales = scale_slot.data.copy()
    # Then: All untouched codes remain byte-identical and the active block is zero.
    for index in range(256):
        assert_equal(codes[index], old_codes[index])
    assert_equal(codes[256], UInt8(127))
    assert_equal(bitcast[DType.uint32](observed_scales[0]), UInt32(0x3F800000))
    assert_equal(bitcast[DType.uint32](observed_scales[1]), UInt32(0))


def test_should_reject_invalid_q8_scales_zero_codes_and_missing_absmax_when_validating_mutated_q8_storage() raises:
    # Given: Five adjacent invalid-scale, code, maximum, and inventory mutations.
    var observed = List[String]()
    # When: Each mutation crosses q8 storage validation in its original order.
    for fault in range(5):
        var codes: List[UInt8] = [UInt8(127)]
        var scales: List[UInt32] = [UInt32(0)]
        if fault == 0:
            scales[0] = UInt32(0x80000000)
        elif fault == 1:
            scales[0] = UInt32(0x7F800000)
        elif fault == 2:
            codes[0] = UInt8(128)
        elif fault == 3:
            scales[0] = UInt32(0x3F800000)
        else:
            scales.clear()
        try:
            _validate_q8(codes, scales, UInt64(1), OptimizerMomentKind.first)
            observed.append("not_refused")
        except error:
            observed.append(error.identifier())
    # Then: Stable typed refusals preserve the mutation ordering.
    assert_equal(
        observed,
        [
            String("invalid_state_value"),
            String("nonfinite_state_value"),
            String("invalid_state_value"),
            String("invalid_state_value"),
            String("state_inventory_mismatch"),
        ],
    )


def test_should_refuse_malformed_parameter_sources_without_publication_when_authenticating_adjacent_source_mutations() raises:
    # Given: Adjacent count, name, shape, generation, and finite-value source mutations.
    # When: Each mutation crosses the complete create-state authentication boundary.
    var wrong_count = _refusal(_WRONG_COUNT)
    var wrong_name = _refusal(_WRONG_NAME)
    var wrong_shape = _refusal(_WRONG_SHAPE)
    var invalid_generation = _refusal(_INVALID_GENERATION)
    var nonfinite = _refusal(_NONFINITE_VALUE)
    # Then: Each attempt returns its stable typed refusal and publishes no candidate.
    assert_equal(wrong_count, "parameter_plan_mismatch")
    assert_equal(wrong_name, "parameter_plan_mismatch")
    assert_equal(wrong_shape, "parameter_plan_mismatch")
    assert_equal(invalid_generation, "invalid_parameter_generation_id")
    assert_equal(nonfinite, "nonfinite_parameter_value")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

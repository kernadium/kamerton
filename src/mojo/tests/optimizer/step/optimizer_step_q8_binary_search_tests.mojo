"""BDD coverage for binary-search q8 quantization, gradient digest parity, and late-block refusal."""

from std.collections import Array, List
from std.math import abs
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.q8.q8_codec import _nearest_q8, _q8_table
from kamerton_mojo.runner.graph.model_graph_execution import (
    encode_model_backward_packs,
)
from kamerton_mojo.runner.optimizer.optimizer_gradient_source import (
    upload_supplied_gradients,
)
from kamerton_mojo.tensorpack import hash_tensor_pack
from tests.graph.graph_backward_support import _cpu_backward
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _workload,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
)
from tests.optimizer.step.optimizer_step_support import (
    _GradientTable,
    _current,
    _open_step_trainer,
    _step_authority,
)


def _linear_nearest_q8(value: Float32, table: Array[UInt32, 256]) -> UInt8:
    var nearest = UInt8(0)
    var distance = abs(
        Float64(value) - Float64(bitcast[DType.float32](table[0]))
    )
    for code in range(1, 256):
        var candidate = abs(
            Float64(value) - Float64(bitcast[DType.float32](table[code]))
        )
        if candidate < distance:
            nearest = UInt8(code)
            distance = candidate
    return nearest


def _append_ulp_neighborhood(mut probes: List[Float32], center: Float32):
    var center_bits = bitcast[DType.uint32](center)
    for offset in range(-3, 4):
        var candidate_bits = UInt32(Int64(center_bits) + Int64(offset))
        if (candidate_bits & UInt32(0x7F800000)) != UInt32(0x7F800000):
            probes.append(bitcast[DType.float32](candidate_bits))


def _codebook_boundary_probes(table: Array[UInt32, 256]) -> List[Float32]:
    var probes: List[Float32] = [
        Float32(-2.0),
        Float32(-1.0),
        Float32(-0.0),
        Float32(0.0),
        bitcast[DType.float32](UInt32(1)),
        bitcast[DType.float32](UInt32(0x80000001)),
        Float32(1.0),
        Float32(2.0),
    ]
    for code in range(256):
        _append_ulp_neighborhood(probes, bitcast[DType.float32](table[code]))
    for code in range(255):
        var left = Float64(bitcast[DType.float32](table[code]))
        var right = Float64(bitcast[DType.float32](table[code + 1]))
        _append_ulp_neighborhood(probes, Float32(0.5 * (left + right)))
    return probes^


def test_should_match_linear_codebook_scan_when_searching_signed_and_unsigned_boundaries() raises:
    # Given: All 256 codebook entries, all 255 midpoints, subnormals, and +-3 ULP neighbors.
    var signed_table = _q8_table(OptimizerMomentKind.first)
    var unsigned_table = _q8_table(OptimizerMomentKind.second)
    var signed_probes = _codebook_boundary_probes(signed_table)
    var unsigned_probes = _codebook_boundary_probes(unsigned_table)
    # When: Binary-search quantization is compared against the 256-entry linear scan.
    var mismatch_count = 0
    for index in range(len(signed_probes)):
        if _nearest_q8(
            signed_probes[index], signed_table
        ) != _linear_nearest_q8(signed_probes[index], signed_table):
            mismatch_count += 1
    for index in range(len(unsigned_probes)):
        if _nearest_q8(
            unsigned_probes[index], unsigned_table
        ) != _linear_nearest_q8(unsigned_probes[index], unsigned_table):
            mismatch_count += 1
    # Then: Every single probe selects the exact same code and lower-index tie break.
    assert_equal(mismatch_count, 0)


def test_should_match_encoded_tensorpack_digest_when_computing_trainer_gradient_digest() raises:
    # Given: A completed BF16 multi-block reverse pass producing canonical fp32 gradients.
    var model = _model(
        output_bias=True,
        output_width=2,
        block_count=2,
        input_width=4,
        model_width=8,
        intermediate_width=12,
    )
    var source_engine = _initialize(model, 7)
    var workload = _workload(batch_size=2)
    var runtime = _cpu_engine[DType.bfloat16](source_engine, workload)
    _ = runtime.execute_forward(
        [
            Float32(1.0),
            Float32(-0.5),
            Float32(0.25),
            Float32(-0.125),
            Float32(1.0),
            Float32(0.375),
            Float32(-0.75),
            Float32(0.0625),
        ],
        "grad-hash-parity",
        ModelLossInput.mse(
            [Float32(0.25), Float32(-0.5), Float32(1.0), Float32(-0.25)]
        ),
    )
    var reverse = _cpu_backward(runtime, "grad-hash-parity")
    var gradient_bytes: List[UInt8]
    try:
        gradient_bytes = encode_model_backward_packs(
            reverse, [UInt64(2), UInt64(4)]
        ).gradient_bytes.copy()
    except error:
        raise Error("unexpected_gradient_pack_refusal:" + error.message())
    var materialized_digest: String
    try:
        materialized_digest = hash_tensor_pack(gradient_bytes)
    except _:
        raise Error("unexpected_gradient_snapshot_hash_refusal")
    # When: CpuOptimizerOps computes the gradient digest from uploaded gradient buffers.
    var opt_cfg = _optimizer_configuration("adamw32")
    var source = _source(model)
    var current = _current(model, source, opt_cfg)
    var trainer = _open_step_trainer(model, opt_cfg, source, current)
    var table = _GradientTable(model)
    for param_index in range(len(reverse.gradients)):
        ref entry = reverse.gradients[param_index]
        for elem_index in range(len(entry.storage_bits)):
            table.set_bits(
                UInt64(param_index),
                UInt64(elem_index),
                UInt32(entry.storage_bits[elem_index]),
            )
    var packed_grads = table.to_records()
    var uploaded = upload_supplied_gradients(
        trainer.ops, trainer.engine._backend, model, packed_grads.records
    )
    var computed_digest = trainer.ops.compute_gradient_digest(
        trainer.engine._backend, uploaded, trainer.buffers
    )
    # Then: The trainer digest matches the TensorPack SHA-256 bit-for-bit.
    assert_equal(computed_digest, materialized_digest)


def test_should_preserve_source_and_state_when_late_q8_block_gradient_is_nonfinite() raises:
    # Given: Eligible multi-block q8 matrices with a frozen cohort and nonfinite element in block 1.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=65, output_width=64
    )
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var source = _source(model)
    var current = _current(model, source, configuration)
    var trainer = _open_step_trainer(model, configuration, source, current)
    var original_generation = trainer.parameter_generation_id()
    var original_first_word = (
        trainer.engine._masters.input_projection_weight.data[0]
    )
    var gradients = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    gradients.set_bits(0, 300, UInt32(0x7FC00000))
    var packed = gradients.to_records()
    var authority = _step_authority(
        model,
        _workload(),
        configuration,
        original_generation,
        UInt64(0),
        [UInt64(1)],
    )
    # When: ModelTrainer encounters the late-block nonfinite gradient.
    var refusal = String("not_refused")
    var exit_code = Int32(0)
    try:
        _ = trainer.apply_supplied_gradients(
            authority, packed.records, packed.sha256
        )
    except error:
        refusal = error.message()
        exit_code = error.exit_code()
    # Then: The step refuses with exit three and leaves resident weights and state untouched.
    assert_equal(exit_code, Int32(3))
    assert_equal(refusal, "optimizer:gradient_nonfinite_refused")
    assert_equal(trainer.parameter_generation_id(), original_generation)
    assert_equal(
        trainer.engine._masters.input_projection_weight.data[0],
        original_first_word,
    )
    assert_equal(trainer.current_update_count(), UInt64(0))
    assert_equal(trainer.buffers.update_count.data[0], UInt64(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

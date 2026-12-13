"""Physical prepared-generation ownership and low-level work-witness regressions."""

from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine import EngineStateArtifact
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelForwardResult,
    ModelLossInput,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    portable_tensor_payloads,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.tensorpack import ResourceBudget
from tests.engine.engine_state_load_support import (
    _load,
    _state_bytes,
    _state_model,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.max_gpu.max_gpu_resident_prediction_tests import (
    _gpu_execution,
    _ordinary,
    _owner,
    _predict,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_step,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.optimizer.step.optimizer_step_support import _configuration
from tests.ordinary.ordinary_forward_sequence_tests import _sequence_inputs
from tests.ordinary.ordinary_forward_tests import _payload, _request
from tests.tensorpack.tensorpack_support import (
    _read_admitted,
    _records_admitted,
)


def _forward[
    dtype: DType
](
    mut engine: ModelEngine[MaxGpuComputeBackend[dtype]], identity: String
) raises -> ModelForwardResult:
    try:
        return engine.execute_forward(
            [Float32(2)],
            identity,
            ModelLossInput.mse([Float32(0)]),
            ForwardOutputCapture.capture(),
        )
    except error:
        raise Error("generation_forward_refused:" + error.message())


def _backward[
    dtype: DType
](
    mut engine: ModelEngine[MaxGpuComputeBackend[dtype]], identity: String
) raises:
    try:
        _ = engine.execute_backward(identity)
    except error:
        raise Error("generation_backward_refused:" + error.message())


def _cache_records(
    mut engine: ModelEngine[MaxGpuComputeBackend[DType.bfloat16]],
) raises -> List[PortableTensorPayload]:
    var bytes = engine.export_activation_cache(_gpu_execution("bf16"))
    var budget = ResourceBudget(UInt64(1048576), UInt32(256), UInt64(1048576))
    var pack = _read_admitted(bytes, _hash(bytes), budget)
    return portable_tensor_payloads(_records_admitted(pack))


def test_should_discard_recorded_weights_when_backward_consumes_a_restored_cache() raises:
    # Given: Live prepared weights and a payload-only cache from different masters.
    var model = _model(
        input_width=1, model_width=1, intermediate_width=1, output_width=1
    )
    var source = _initialize(model)
    var foreign_source = _initialize(model, 0x456)
    var engine = _gpu_engine[DType.bfloat16](source, _workload())
    var foreign = _gpu_engine[DType.bfloat16](foreign_source, _workload())
    var expected = _forward(engine, "current-before")
    _backward(engine, "current-before")
    var recorded = _forward(foreign, "foreign")
    assert_equal(expected.output_bits != recorded.output_bits, True)
    var records = _cache_records(foreign)
    # When: The library restores recorded operands, then completes their reverse pass.
    try:
        engine.restore_activation_cache(
            records, "restored", ModelLossInput.mse([Float32(0)])
        )
    except error:
        raise Error("generation_restore_refused:" + error.message())
    _backward(engine, "restored")
    # Then: Recorded parameters cannot replace this generation's prepared masters.
    var actual = _forward(engine, "current-after")
    assert_equal(actual.output_bits, expected.output_bits)
    _backward(engine, "current-after")


def test_should_invalidate_prepared_bf16_when_training_publishes_new_masters() raises:
    # Given: A live BF16 trainer before and after one committed resident step.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var trainer = _gpu_trainer[DType.bfloat16](
        source^, _workload(), _configuration()
    )
    var before_out = _forward(trainer.engine, "before-step")
    _backward(trainer.engine, "before-step")
    var before_gen = trainer.parameter_generation_id()
    # When: A real resident training step changes the master generation.
    _ = _trainer_step(trainer, [Float32(2)], [Float32(0)], "bf16-training")
    # Then: Generation advances and subsequent forward uses the updated masters.
    assert_equal(trainer.parameter_generation_id() != before_gen, True)
    var after_out = _forward(trainer.engine, "after-step")
    assert_equal(after_out.output_bits != before_out.output_bits, True)


def test_should_disclose_repreparation_when_a_numerical_failure_discards_device_candidates() raises:
    # Given: A finite FP32 input that overflows BF16 round-in, not an admission error.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var owner = _owner[DType.bfloat16](source)
    var refused = False
    # When: Finite postflight refuses it, then an explicit valid retry runs.
    try:
        _ = owner.predict_bits(
            [bitcast[DType.float32](UInt32(0x7F7FFFFF))], "overflow"
        )
    except error:
        refused = error.exit_code() == Int32(3)
    assert_equal(refused, True)
    assert_equal(owner.completed_forward_count(), UInt64(0))
    assert_equal(owner.compute_preparation_count(), UInt64(1))
    _ = _predict(owner, [Float32(2)], "explicit-retry")
    # Then: No cached return/fallback hides the failed pass.
    assert_equal(owner.completed_forward_count(), UInt64(1))


def test_should_reject_bad_control_first_when_max_parameters_are_nonfinite() raises:
    # Given: Authenticated nonfinite parameter bytes plus an invalid sequence control.
    var source = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var inputs = _sequence_inputs(
        '{"forward_count":true,"schema":"kamerton.forward-sequence-control/v1"}'
    )
    inputs[0] = _payload(
        "parameters", _state_bytes(source, nonfinite_first_value=True)
    )
    var request = _request(False, "bf16", inputs)
    var refused = False
    # When: The forward adapter admits the same public grammar on GPU.
    try:
        _ = prepare_forward_artifacts(
            request, inputs, target=Optional(ExecutionTarget.max_gpu())
        )
    except error:
        refused = error.exit_code() == 2
    # Then: It refuses usage before creating any GPU engine or checking parameter values.
    assert_equal(refused, True)


def _exercise_stale_snapshot[dtype: DType](dtype_name: String) raises:
    for reuse_generation in [False, True]:
        var case_id = dtype_name + (
            "-same-generation" if reuse_generation else "-new-generation"
        )
        var source = _initialize(_state_model(), 0)
        var replacement = _initialize(_state_model(), 1)
        var owner = _owner[dtype](source)
        var first = _predict(owner, [Float32(2)], "before-adopt")
        var bytes = _state_bytes(replacement)
        var digest = _hash(bytes)
        var generation = (
            source.parameter_generation_id() if reuse_generation else replacement.parameter_generation_id()
        )
        var artifact: EngineStateArtifact
        try:
            artifact = EngineStateArtifact(
                UInt64(len(bytes)),
                digest,
                generation,
                replacement.parameter_fingerprint_sha256(),
            )
        except error:
            raise Error(
                "replacement_state_fixture_refused:" + error.identifier()
            )
        _load(source, bytes, artifact)
        var before = owner.completed_projection_count()
        var refused = False
        try:
            _ = owner.predict_bits([Float32(2)], "stale")
        except error:
            refused = (
                error.message()
                == "model_prediction:parameter_generation_mismatch"
            )
        assert_equal(refused, True, case_id)
        assert_equal(owner.completed_projection_count(), before, case_id)
        assert_equal(owner.completed_forward_count(), UInt64(1), case_id)
        var expected = _ordinary[dtype](source, [Float32(2)])
        try:
            owner.adopt(source)
        except error:
            raise Error(
                "explicit_prediction_adoption_refused:" + error.message()
            )
        var actual = _predict(owner, [Float32(2)], "after-adopt")
        assert_equal(actual, expected, case_id)
        assert_equal(actual != first, True, case_id)
        assert_equal(owner.parameter_generation_id(), generation, case_id)
        assert_equal(owner.completed_forward_count(), UInt64(2), case_id)
        assert_equal(
            owner.completed_projection_count(), before + UInt64(5), case_id
        )


def test_should_refuse_stale_snapshot_when_authenticated_source_is_replaced() raises:
    # Given: A warmed physical owner and distinct authenticated source parameters.
    # When: The source changes before and after explicit adoption.
    _exercise_stale_snapshot[DType.float32]("fp32")
    _exercise_stale_snapshot[DType.bfloat16]("bf16")
    # Then: Only explicit adoption publishes the new values and real native work.


def test_should_preserve_old_owner_when_explicit_parameter_adoption_fails() raises:
    # Given: A valid warmed owner and an incompatible but authenticated model.
    var source = _initialize(_state_model(), 0)
    var owner = _owner[DType.bfloat16](source)
    var expected = _predict(owner, [Float32(2)], "old")
    var incompatible = _initialize(_model(input_width=2))
    var preparations = owner.compute_preparation_count()
    var refused = False
    # When: Explicit adoption cannot preserve the owner's model binding.
    try:
        owner.adopt(incompatible)
    except error:
        refused = error.message() == "model_prediction:model_mismatch"
    var actual = _predict(owner, [Float32(2)], "still-old")
    # Then: Refusal leaves the old token, prepared weights and owner operational.
    assert_equal(refused, True)
    assert_equal(actual, expected)
    assert_equal(owner.compute_preparation_count(), preparations)
    assert_equal(owner.completed_forward_count(), UInt64(2))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

"""Direct ModelTrainer and CpuOptimizerOps validation, Q8, and refusal tests."""

from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    STATUS_INVALID_FP32_STATE,
    STATUS_INVALID_Q8_STATE,
    STATUS_UPDATE_COUNT_OVERFLOW,
    raise_optimizer_reset_status_failure,
    raise_optimizer_update_status_failure,
)
from kamerton_mojo.engine.device_backend import STATUS_NON_FINITE
from kamerton_mojo.engine.model_forward_port import ForwardOutputCapture
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_codebook_upload_request
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    cpu_encode_q8_moment,
    cpu_validate_cohort_products,
    cpu_validate_fp32_second_moment,
    cpu_validate_q8_moment,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainStepResult,
    ModelTrainer,
    loss_input_from_authority,
)
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_continuity import (
    capture_optimizer_continuity,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_update_authority,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
    admit_training_state,
)
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.tensorpack import TensorRecord
from kamerton_mojo.tensorpack.tensor_view_projection import _record_from_view
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)
from tests.ordinary.ordinary_model_trainer_q8_value_support import (
    check_independent_cpu_q8_trainer_values,
)
from tests.ordinary.ordinary_model_trainer_value_support import (
    check_independent_cpu_fp32_trainer_values,
)


def test_should_reject_invalid_q8_and_fp32_moments_when_cpu_optimizer_validates_state() raises:
    # Given: Canonical valid and malformed FP32, cohort-product, and Q8 moment arrays.
    var valid_zero_codes = List[UInt8](length=4, fill=UInt8(127))
    var valid_zero_scales: List[Float32] = [Float32(0)]
    var bad_zero_codes = List[UInt8](length=4, fill=UInt8(127))
    bad_zero_codes[2] = UInt8(128)
    var no_endpoint_codes = List[UInt8](length=4, fill=UInt8(128))
    var unit_scales: List[Float32] = [Float32(1)]
    var neg_scales: List[Float32] = [Float32(-1)]
    var nan_val = bitcast[DType.float32](UInt32(0x7FC00000))
    var neg_zero = bitcast[DType.float32](UInt32(0x80000000))
    # When: Each closed CPU state validator inspects valid and corrupt inputs.
    var ok_q8 = cpu_validate_q8_moment(
        valid_zero_codes, valid_zero_scales, Int32(0), STATUS_INVALID_Q8_STATE
    )
    var bad_zero = cpu_validate_q8_moment(
        bad_zero_codes, valid_zero_scales, Int32(0), STATUS_INVALID_Q8_STATE
    )
    var bad_endpoint = cpu_validate_q8_moment(
        no_endpoint_codes, unit_scales, Int32(0), STATUS_INVALID_Q8_STATE
    )
    var bad_scale = cpu_validate_q8_moment(
        valid_zero_codes, neg_scales, Int32(0), STATUS_INVALID_Q8_STATE
    )
    var ok_m2 = cpu_validate_fp32_second_moment(
        [Float32(0), neg_zero, Float32(2)], STATUS_INVALID_FP32_STATE
    )
    var neg_m2 = cpu_validate_fp32_second_moment(
        [Float32(0), Float32(-0.25)], STATUS_INVALID_FP32_STATE
    )
    var nan_m2 = cpu_validate_fp32_second_moment(
        [Float32(0), nan_val], STATUS_INVALID_FP32_STATE
    )
    var ok_cohort = cpu_validate_cohort_products(
        [Float32(0), Float32(0.5), Float32(1)], STATUS_INVALID_FP32_STATE
    )
    var gt1_cohort = cpu_validate_cohort_products(
        [Float32(1.01)], STATUS_INVALID_FP32_STATE
    )
    var neg_cohort = cpu_validate_cohort_products(
        [Float32(-0.1)], STATUS_INVALID_FP32_STATE
    )
    # Then: Valid canonical states pass and every corruption maps to its closed status code.
    assert_equal(ok_q8, Int32(0))
    assert_equal(bad_zero, STATUS_INVALID_Q8_STATE)
    assert_equal(bad_endpoint, STATUS_INVALID_Q8_STATE)
    assert_equal(bad_scale, STATUS_INVALID_Q8_STATE)
    assert_equal(ok_m2, Int32(0))
    assert_equal(neg_m2, STATUS_INVALID_FP32_STATE)
    assert_equal(nan_m2, STATUS_NON_FINITE)
    assert_equal(ok_cohort, Int32(0))
    assert_equal(gt1_cohort, STATUS_INVALID_FP32_STATE)
    assert_equal(neg_cohort, STATUS_INVALID_FP32_STATE)


def test_should_preserve_untouched_q8_blocks_byte_for_byte_when_encoding_subset() raises:
    # Given: Two Q8 blocks (300 values) with sentinel prior codes/scale in untouched block 1.
    var cb_req = _q8_codebook_upload_request()
    var logical = List[Float32](length=300, fill=Float32(0))
    logical[0] = Float32(2.0)
    logical[1] = Float32(-1.0)
    logical[260] = Float32(99.0)
    var prior_codes = List[UInt8](length=300, fill=UInt8(127))
    prior_codes[260] = UInt8(42)
    prior_codes[299] = UInt8(255)
    var prior_scales: List[Float32] = [Float32(0), Float32(7.5)]
    var touched: List[UInt8] = [UInt8(1), UInt8(0)]
    # When: cpu_encode_q8_moment encodes only touched block 0.
    var encoded = cpu_encode_q8_moment(
        logical,
        prior_codes,
        prior_scales,
        cb_req.signed,
        touched,
        Int32(0),
        STATUS_INVALID_Q8_STATE,
    )
    var out_codes = encoded.codes.take()
    var out_scales = encoded.scales.take()
    # Then: Block 0 is canonically quantized and block 1 preserves prior scale and codes verbatim.
    assert_equal(encoded.status, Int32(0))
    assert_equal(out_scales.data[0], Float32(2.0))
    assert_equal(out_codes.data[0], UInt8(255))
    assert_equal(out_scales.data[1], Float32(7.5))
    assert_equal(out_codes.data[260], UInt8(42))
    assert_equal(out_codes.data[299], UInt8(255))


def test_should_map_closed_status_codes_when_optimizer_or_reset_refuses() raises:
    # Given: Closed status codes for overflow, invalid Q8/FP32 state, and non-finite outputs.
    var overflow_msg = String("")
    var q8_msg = String("")
    var upd_fp32_msg = String("")
    var rst_fp32_msg = String("")
    var nonfinite_code = Int32(0)
    # When: Update and reset status translators raise typed failures.
    try:
        raise_optimizer_update_status_failure(STATUS_UPDATE_COUNT_OVERFLOW)
    except error:
        overflow_msg = error.message()
    try:
        raise_optimizer_update_status_failure(STATUS_INVALID_Q8_STATE)
    except error:
        q8_msg = error.message()
    try:
        raise_optimizer_update_status_failure(STATUS_INVALID_FP32_STATE)
    except error:
        upd_fp32_msg = error.message()
    try:
        raise_optimizer_reset_status_failure(STATUS_INVALID_FP32_STATE)
    except error:
        rst_fp32_msg = error.message()
    try:
        raise_optimizer_update_status_failure(STATUS_NON_FINITE)
    except error:
        nonfinite_code = error.exit_code()
    # Then: Each closed status produces its exact message and exit code.
    assert_equal(overflow_msg, "optimizer:update_count_overflow")
    assert_equal(q8_msg, "optimizer:invalid_q8_state")
    assert_equal(upd_fp32_msg, "optimizer:invalid_optimizer_state")
    assert_equal(rst_fp32_msg, "optimizer:invalid_reset_state")
    assert_equal(nonfinite_code, Int32(3))


def _admit_test_config(
    request: EngineRequest,
) raises -> ConfigurationRecord:
    try:
        return _admit_configuration(request)
    except _:
        raise Error("trainer_test_configuration_refused")


def _payload_or_fail(
    inputs: List[RunnerInputPayload], role: String
) raises -> RunnerInputPayload:
    try:
        return _payload(inputs, role)
    except error:
        raise Error(error.message())


def _nan_gradient_records(
    model: ModelConfiguration,
) raises -> List[TensorRecord]:
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("trainer_test_shape_plan_failed")
    var fp32: ElementDataType
    try:
        fp32 = ElementDataType.from_identifier("fp32")
    except _:
        raise Error("trainer_test_dtype_failed")
    var out = List[TensorRecord](capacity=Int(plan.descriptor_count()))
    for idx in range(Int(plan.descriptor_count())):
        var name: String
        var dims: List[UInt64]
        var count: Int
        try:
            var desc = plan.descriptor_at(Int64(idx))
            name = desc.canonical_name()
            dims = desc.shape().dimensions()
            count = Int(desc.shape().checked_element_count())
        except _:
            raise Error("trainer_test_descriptor_failed")
        var bits = List[UInt64](length=count, fill=UInt64(0))
        if idx == 0:
            bits[0] = UInt64(0x7FC00000)
        var view: TensorView
        try:
            view = TensorView.contiguous(bits^, dims, fp32)
        except _:
            raise Error("trainer_test_view_failed")
        try:
            out.append(_record_from_view(name, view))
        except _:
            raise Error("trainer_test_record_failed")
    return out^


def _open_test_trainer(
    request: EngineRequest,
    config: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    mut state: AuthenticatedTrainingState,
    init: AuthenticatedInitializationInput,
) raises -> ModelTrainer[CpuOptimizerOps[DType.float32]]:
    var workload: WorkloadConfiguration
    try:
        workload = config.workload_configuration()
    except _:
        raise Error("trainer_test_workload_failed")
    try:
        var retained = capture_optimizer_continuity(
            request,
            inputs,
            state,
            init,
            evidence_refusal="trainer_test_evidence_refused",
            continuity_refusal="trainer_test_continuity_refused",
        )
        return open_cpu_trainer[DType.float32](
            state.parameters,
            workload,
            config,
            state.optimizer,
            retained.continuity,
        )
    except error:
        raise Error(error.message())


def _build_step_authority(
    request: EngineRequest,
    initial_gen: String,
    init_sha: String,
    init: AuthenticatedInitializationInput,
    inputs: List[RunnerInputPayload],
) raises -> _OptimizerDeviceUpdateAuthority:
    var step_cfg = _admit_test_config(request)
    var freeze_payload = _payload_or_fail(inputs, "freeze_selection")
    var step0_in = _payload_or_fail(inputs, "step_00000000_input")
    var step0_tgt = _payload_or_fail(inputs, "step_00000000_target")
    try:
        return _admit_device_update_authority(
            step_cfg^,
            initial_gen,
            UInt64(0),
            init_sha,
            init,
            step0_in,
            step0_tgt,
            freeze_payload,
        )
    except error:
        raise Error(error.message())


def test_should_refuse_nonfinite_gradient_and_advance_finite_step_when_model_trainer_runs() raises:
    # Given: An initialized CPU ModelTrainer opened from an authenticated checkpoint.
    var fixture = _native_train_fixture("fp32", False, True)
    var config = _admit_test_config(fixture.request)
    var state: AuthenticatedTrainingState
    try:
        state = admit_training_state(fixture.request, config, fixture.inputs)
    except error:
        raise Error(error.message())
    var init = AuthenticatedInitializationInput(
        state.initialization.parameter_seed()
    )
    state.parameters._engine._initialization_input = Optional(init)
    var trainer = _open_test_trainer(
        fixture.request, config, fixture.inputs, state, init
    )
    var initial_gen = trainer.parameter_generation_id()
    var nan_grads = _nan_gradient_records(config.model_configuration())
    var step_auth = _build_step_authority(
        fixture.request,
        initial_gen,
        state.initialization.sha256(),
        init,
        fixture.inputs,
    )
    # When: First a NaN supplied gradient is rejected with exit 3, then a finite step runs.
    var nan_exit = Int32(0)
    try:
        _ = trainer.apply_supplied_gradients(
            step_auth, nan_grads, String("0" * 64)
        )
    except error:
        nan_exit = error.exit_code()
    var gen_after_refusal = trainer.parameter_generation_id()
    var step: ModelTrainStepResult
    try:
        var loss_in = loss_input_from_authority(
            trainer.engine.workload_configuration(), step_auth
        )
        step = trainer.execute_resident_train_step(
            step_auth, loss_in, "trainer-step-0", ForwardOutputCapture.omit()
        )
    except error:
        raise Error(error.message())
    assert_equal(trainer.engine.has_parameter_fingerprint(), False)
    var deferred_refusal = String()
    try:
        _ = trainer.engine.capture_terminal_parameters()
    except error:
        deferred_refusal = error.message()
    assert_equal(
        deferred_refusal, "model_engine:parameter_fingerprint_deferred"
    )
    var pub = trainer.publish_checkpoint(config)
    var cached_fp: String
    var published_fp: String
    try:
        cached_fp = trainer.parameter_fingerprint_sha256()
    except error:
        raise Error(error.message())
    try:
        published_fp = pub.parameters.artifact().parameter_fingerprint_sha256()
    except _:
        raise Error("trainer_test_published_fingerprint_refused")
    # Then: Non-finite gradient leaves trainer intact and finite step defers fingerprint until checkpoint.
    assert_equal(nan_exit, Int32(3))
    assert_equal(gen_after_refusal, initial_gen)
    assert_equal(step.before_generation, initial_gen)
    assert_equal(step.after_generation, trainer.parameter_generation_id())
    assert_equal(trainer.current_update_count(), UInt64(1))
    assert_equal(trainer.has_forward_cache(), False)
    assert_equal(trainer.engine.has_parameter_fingerprint(), True)
    assert_equal(cached_fp, published_fp)
    assert_equal(pub.update_count, UInt64(1))


def test_should_preserve_lowest_index_precedence_when_parallel_cpu_validators_run() raises:
    # Given: Multi-core-sized FP32 and Q8 arrays (>1024 elements) with faults in distinct chunks.
    var count = 1100
    var nan_val = bitcast[DType.float32](UInt32(0x7FC00000))
    var neg_first = List[Float32](length=count, fill=Float32(0.5))
    neg_first[12] = Float32(-0.5)
    neg_first[950] = nan_val
    var nan_first = List[Float32](length=count, fill=Float32(0.5))
    nan_first[12] = nan_val
    nan_first[950] = Float32(-0.5)
    var cb_req = _q8_codebook_upload_request()
    var logical = List[Float32](length=count, fill=Float32(0))
    logical[0] = Float32(1.0)
    logical[512] = Float32(-2.0)
    var prior_codes = List[UInt8](length=count, fill=UInt8(127))
    prior_codes[300] = UInt8(77)
    var prior_scales = List[Float32](length=5, fill=Float32(0))
    prior_scales[1] = Float32(3.5)
    var touched: List[UInt8] = [
        UInt8(1),
        UInt8(0),
        UInt8(1),
        UInt8(0),
        UInt8(0),
    ]
    # When: Parallel CPU validators and Q8 encoder run across multiple physical-core chunks.
    var st_neg_first = cpu_validate_fp32_second_moment(
        neg_first, STATUS_INVALID_FP32_STATE
    )
    var st_nan_first = cpu_validate_fp32_second_moment(
        nan_first, STATUS_INVALID_FP32_STATE
    )
    var encoded = cpu_encode_q8_moment(
        logical,
        prior_codes,
        prior_scales,
        cb_req.signed,
        touched,
        Int32(0),
        STATUS_INVALID_Q8_STATE,
    )
    var out_codes = encoded.codes.take()
    var out_scales = encoded.scales.take()
    # Then: Lowest-index status wins deterministically and untouched Q8 blocks stay intact.
    assert_equal(st_neg_first, STATUS_INVALID_FP32_STATE)
    assert_equal(st_nan_first, STATUS_NON_FINITE)
    assert_equal(encoded.status, Int32(0))
    assert_equal(out_scales.data[0], Float32(1.0))
    assert_equal(out_scales.data[1], Float32(3.5))
    assert_equal(out_codes.data[300], UInt8(77))
    assert_equal(out_scales.data[2], Float32(2.0))


def test_should_match_independent_adamw32_and_q8_values_when_cpu_trainer_updates() raises:
    # Given: Independent closed-form step-1 AdamW32 math for FP32 and 4096-element Q8.
    # When: ModelTrainer[CpuOptimizerOps] executes one resident step for each variant.
    check_independent_cpu_fp32_trainer_values()
    check_independent_cpu_q8_trainer_values()
    # Then: Updated master weights and stored FP32/Q8 moments match independent math.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

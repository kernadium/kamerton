"""Independent closed-form step-1 and step-2 AdamW32 value checks for CPU ModelTrainer."""

from std.math import sqrt
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    OptimizerConfiguration,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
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
    admit_training_state,
)
from kamerton_mojo.runner.types import EngineRequest
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)


def _admit_cfg(request: EngineRequest) raises -> ConfigurationRecord:
    try:
        return _admit_configuration(request)
    except _:
        raise Error("val_check_config_refused")


@no_inline
def _ref_add_f32(left: Float32, right: Float32) -> Float32:
    return left + right


@no_inline
def _ref_sub32(left: Float32, right: Float32) -> Float32:
    return left - right


@no_inline
def _ref_mul32(left: Float32, right: Float32) -> Float32:
    return left * right


@no_inline
def _ref_div32(numerator: Float32, denominator: Float32) -> Float32:
    return numerator / denominator


@no_inline
def _ref_sqrt32(value: Float32) -> Float32:
    return sqrt(value)


def _expected_adamw_step(
    weight: Float32,
    grad: Float32,
    prev_m: Float32,
    prev_v: Float32,
    b1_prod: Float32,
    b2_prod: Float32,
    opt: OptimizerConfiguration,
) -> Tuple[Float32, Float32, Float32]:
    var b1 = opt.beta_one()
    var b2 = opt.beta_two()
    var lr = opt.learning_rate()
    var eps = opt.optimizer_epsilon()
    var wd = opt.weight_decay()
    var next_m = _ref_add_f32(
        _ref_mul32(b1, prev_m),
        _ref_mul32(_ref_sub32(Float32(1), b1), grad),
    )
    var next_v = _ref_add_f32(
        _ref_mul32(b2, prev_v),
        _ref_mul32(_ref_sub32(Float32(1), b2), _ref_mul32(grad, grad)),
    )
    var m_hat = _ref_div32(next_m, _ref_sub32(Float32(1), b1_prod))
    var v_hat = _ref_div32(next_v, _ref_sub32(Float32(1), b2_prod))
    var direction = _ref_div32(m_hat, _ref_add_f32(_ref_sqrt32(v_hat), eps))
    var decayed = _ref_mul32(weight, _ref_sub32(Float32(1), _ref_mul32(lr, wd)))
    var next_w = _ref_sub32(decayed, _ref_mul32(lr, direction))
    return (next_w, next_m, next_v)


def _assert_fp32_step_values(
    mut trainer: ModelTrainer[CpuOptimizerOps[DType.float32]],
    step_auth: _OptimizerDeviceUpdateAuthority,
    opt: OptimizerConfiguration,
    b1_prod: Float32,
    b2_prod: Float32,
    batch_tag: String,
) raises:
    var before_w0 = trainer.engine._masters.input_projection_weight.data[0]
    var before_m0 = trainer.buffers.parameter_states[0].fp32_first[0].data[0]
    var before_v0 = trainer.buffers.parameter_states[0].fp32_second[0].data[0]
    var before_up0 = trainer.engine._masters.blocks[
        0
    ].up_projection_weight.data[0]
    var before_up_m0 = trainer.buffers.parameter_states[2].fp32_first[0].data[0]
    var before_up_v0 = (
        trainer.buffers.parameter_states[2].fp32_second[0].data[0]
    )
    var g0: Float32
    var g_up0: Float32
    try:
        var res = trainer.execute_train_step_with_artifacts(
            step_auth, batch_tag
        )
        g0 = bitcast[DType.float32](
            UInt32(res.backward.gradients[0].storage_bits[0])
        )
        g_up0 = bitcast[DType.float32](
            UInt32(res.backward.gradients[2].storage_bits[0])
        )
    except error:
        raise Error(error.message())
    var exp0 = _expected_adamw_step(
        before_w0, g0, before_m0, before_v0, b1_prod, b2_prod, opt
    )
    assert_equal(
        bitcast[DType.uint32](
            trainer.engine._masters.input_projection_weight.data[0]
        ),
        bitcast[DType.uint32](exp0[0]),
    )
    assert_equal(
        bitcast[DType.uint32](
            trainer.buffers.parameter_states[0].fp32_first[0].data[0]
        ),
        bitcast[DType.uint32](exp0[1]),
    )
    assert_equal(
        bitcast[DType.uint32](
            trainer.buffers.parameter_states[0].fp32_second[0].data[0]
        ),
        bitcast[DType.uint32](exp0[2]),
    )
    var exp_up = _expected_adamw_step(
        before_up0, g_up0, before_up_m0, before_up_v0, b1_prod, b2_prod, opt
    )
    assert_equal(
        bitcast[DType.uint32](
            trainer.engine._masters.blocks[0].up_projection_weight.data[0]
        ),
        bitcast[DType.uint32](exp_up[0]),
    )


def check_independent_cpu_fp32_trainer_values() raises:
    var fixture = _native_train_fixture("fp32", False, True)
    var config = _admit_cfg(fixture.request)
    var auth_cfg1 = _admit_cfg(fixture.request)
    var auth_cfg2 = _admit_cfg(fixture.request)
    var trainer: ModelTrainer[CpuOptimizerOps[DType.float32]]
    var init_sha: String
    var init_seed: UInt64
    var step1_auth: _OptimizerDeviceUpdateAuthority
    try:
        var state = admit_training_state(
            fixture.request, config, fixture.inputs
        )
        init_sha = state.initialization.sha256()
        init_seed = state.initialization.parameter_seed()
        var init = AuthenticatedInitializationInput(init_seed)
        state.parameters._engine._initialization_input = Optional(init)
        var retained = capture_optimizer_continuity(
            fixture.request,
            fixture.inputs,
            state,
            init,
            evidence_refusal="val_evidence_refused",
            continuity_refusal="val_continuity_refused",
        )
        trainer = open_cpu_trainer[DType.float32](
            state.parameters,
            config._workload.value(),
            config,
            state.optimizer,
            retained.continuity,
        )
        step1_auth = _admit_device_update_authority(
            auth_cfg1^,
            trainer.parameter_generation_id(),
            UInt64(0),
            init_sha,
            init,
            _payload(fixture.inputs, "step_00000000_input"),
            _payload(fixture.inputs, "step_00000000_target"),
            _payload(fixture.inputs, "freeze_selection"),
        )
    except error:
        raise Error(error.message())
    var opt = config._optimizer.value()
    var b1 = opt.beta_one()
    var b2 = opt.beta_two()
    _assert_fp32_step_values(trainer, step1_auth, opt, b1, b2, "val-step-1")
    var step2_auth: _OptimizerDeviceUpdateAuthority
    try:
        step2_auth = _admit_device_update_authority(
            auth_cfg2^,
            trainer.parameter_generation_id(),
            UInt64(1),
            init_sha,
            AuthenticatedInitializationInput(init_seed),
            _payload(fixture.inputs, "step_00000000_input"),
            _payload(fixture.inputs, "step_00000000_target"),
            _payload(fixture.inputs, "freeze_selection"),
        )
    except error:
        raise Error(error.message())
    _assert_fp32_step_values(
        trainer, step2_auth, opt, b1 * b1, b2 * b2, "val-step-2"
    )

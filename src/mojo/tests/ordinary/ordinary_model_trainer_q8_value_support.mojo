"""Independent closed-form step-1 and step-2 Q8 value checks for CPU ModelTrainer."""

from std.collections import Array, List
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.engine import InitializedEngine, initialize
from kamerton_mojo.optimizer import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    OptimizerFreezeSelection,
    OptimizerStateAndLedger,
    create_state,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
    hash_update_step_operands,
)
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    u32_to_f32_words,
)
from tests.max_gpu.native.max_gpu_native_train_support import (
    _native_train_fixture,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.ordinary.ordinary_model_trainer_value_support import (
    _admit_cfg,
    _expected_adamw_step,
)


def _open_q8_64_trainer(
    config: ConfigurationRecord,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    opt: OptimizerConfiguration,
    init: AuthenticatedInitializationInput,
    init_sha: String,
) raises -> ModelTrainer[CpuOptimizerOps[DType.float32]]:
    var source_engine: InitializedEngine
    try:
        source_engine = initialize(model, init)
    except _:
        raise Error("q8_trainer_init_failed")
    var source = _EngineParameterSource(source_engine^)
    var cfg: ConfigurationRecord
    var cfg_bytes: List[UInt8]
    try:
        cfg = ConfigurationRecord(
            config.contract_id(),
            model,
            Optional(workload),
            Optional(opt),
            config.execution_configuration(),
        )
        cfg_bytes = serialize_configuration(cfg)
    except _:
        raise Error("q8_trainer_config_failed")
    var cfg_sha = _sha256_hex(cfg_bytes)
    var opt_state: OptimizerStateAndLedger
    var continuity: _OptimizerDeviceContinuity
    try:
        var base = create_state(opt, model, source)
        var ledger = NeuronResetGenerationLedger(
            init_sha, List[NeuronResetGenerationEntry]()
        )
        opt_state = OptimizerStateAndLedger(base^, ledger^)
        continuity = _OptimizerDeviceContinuity(
            cfg_sha,
            init_sha,
            init.parameter_seed(),
            opt_state.parameter_generation_id(),
            opt_state._neuron_reset_generation_ledger.copy(),
            Optional[OptimizerResetEvidence](),
        )
    except _:
        raise Error("q8_trainer_state_failed")
    try:
        return open_cpu_trainer[DType.float32](
            source, workload, cfg, opt_state, continuity
        )
    except error:
        raise Error(error.message())


def _build_q8_64_authority(
    var auth_cfg: ConfigurationRecord,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    gen: String,
    update_count: UInt64,
    init_sha: String,
    seed: UInt64,
    input_fill: UInt32,
    target_fill: UInt32,
) raises -> _OptimizerDeviceUpdateAuthority:
    var count = Int(workload.batch_size()) * 64
    var in_bits = List[UInt32](length=count, fill=input_fill)
    var tgt_bits = List[UInt32](length=count, fill=target_fill)
    var in_f32 = u32_to_f32_words(in_bits)
    var tgt_f32 = u32_to_f32_words(tgt_bits)
    var cfg_bytes: List[UInt8]
    try:
        cfg_bytes = serialize_configuration(auth_cfg)
    except _:
        raise Error("q8_trainer_authority_failed")
    var cfg_sha = _sha256_hex(cfg_bytes)
    try:
        var operand_sha = hash_update_step_operands(
            input_bits=in_bits, target_bits=tgt_bits
        )
        var freeze = OptimizerFreezeSelection(model, List[UInt64]())
        return _OptimizerDeviceUpdateAuthority(
            configuration=auth_cfg^,
            configuration_sha256=cfg_sha,
            source_generation=gen,
            source_update_count=update_count,
            initialization_sha256=init_sha,
            parameter_seed=seed,
            input_identity=List[UInt8]([UInt8(1)]),
            target_identity=List[UInt8]([UInt8(2)]),
            freeze_identity=List[UInt8]([UInt8(3)]),
            operand_sha256=operand_sha,
            target_bits=tgt_bits^,
            input_f32=in_f32^,
            target_f32=tgt_f32^,
            freeze_selection=freeze^,
        )
    except _:
        raise Error("q8_trainer_authority_failed")


def _independent_q8_nearest_code(
    value: Float32,
    scale: Float32,
    table: Array[UInt32, 256],
    zero_code: UInt8,
) -> UInt8:
    if scale == Float32(0):
        return zero_code
    var normalized = Float64(value / scale)
    var best_code = UInt8(0)
    var best_distance = abs(
        normalized - Float64(bitcast[DType.float32](table[0]))
    )
    for code in range(1, 256):
        var distance = abs(
            normalized - Float64(bitcast[DType.float32](table[code]))
        )
        if distance < best_distance:
            best_distance = distance
            best_code = UInt8(code)
    return best_code


def _decode_q8_block0(
    codes: List[UInt8],
    scale: Float32,
    table: Array[UInt32, 256],
) -> List[Float32]:
    var decoded = List[Float32](capacity=256)
    for idx in range(256):
        if scale == Float32(0):
            decoded.append(Float32(0))
        else:
            decoded.append(
                bitcast[DType.float32](table[Int(codes[idx])]) * scale
            )
    return decoded^


def _assert_q8_block0_step_exact(
    mut trainer: ModelTrainer[CpuOptimizerOps[DType.float32]],
    step_auth: _OptimizerDeviceUpdateAuthority,
    opt: OptimizerConfiguration,
    b1_prod: Float32,
    b2_prod: Float32,
    batch_tag: String,
    signed_table: Array[UInt32, 256],
    unsigned_table: Array[UInt32, 256],
) raises:
    var before_w = List[Float32](capacity=256)
    for idx in range(256):
        before_w.append(
            trainer.engine._masters.input_projection_weight.data[idx]
        )
    var before_m = _decode_q8_block0(
        trainer.buffers.parameter_states[0].q8_first_codes[0].data,
        trainer.buffers.parameter_states[0].q8_first_scales[0].data[0],
        signed_table,
    )
    var before_v = _decode_q8_block0(
        trainer.buffers.parameter_states[0].q8_second_codes[0].data,
        trainer.buffers.parameter_states[0].q8_second_scales[0].data[0],
        unsigned_table,
    )
    var grad_bits: List[UInt64]
    try:
        var res = trainer.execute_train_step_with_artifacts(
            step_auth, batch_tag
        )
        grad_bits = res.backward.gradients[0].storage_bits.copy()
    except error:
        raise Error(error.message())
    ref st0 = trainer.buffers.parameter_states[0]
    ref after_w = trainer.engine._masters.input_projection_weight.data
    var exp_m = List[Float32](capacity=256)
    var exp_v = List[Float32](capacity=256)
    var max_m = Float32(0)
    var max_v = Float32(0)
    for idx in range(256):
        var grad = bitcast[DType.float32](UInt32(grad_bits[idx]))
        var exp = _expected_adamw_step(
            before_w[idx],
            grad,
            before_m[idx],
            before_v[idx],
            b1_prod,
            b2_prod,
            opt,
        )
        assert_equal(
            bitcast[DType.uint32](after_w[idx]), bitcast[DType.uint32](exp[0])
        )
        exp_m.append(exp[1])
        exp_v.append(exp[2])
        if abs(exp[1]) > max_m:
            max_m = abs(exp[1])
        if exp[2] > max_v:
            max_v = exp[2]
    assert_equal(
        bitcast[DType.uint32](st0.q8_first_scales[0].data[0]),
        bitcast[DType.uint32](max_m),
    )
    assert_equal(
        bitcast[DType.uint32](st0.q8_second_scales[0].data[0]),
        bitcast[DType.uint32](max_v),
    )
    for idx in range(256):
        assert_equal(
            st0.q8_first_codes[0].data[idx],
            _independent_q8_nearest_code(
                exp_m[idx], max_m, signed_table, UInt8(127)
            ),
        )
        assert_equal(
            st0.q8_second_codes[0].data[idx],
            _independent_q8_nearest_code(
                exp_v[idx], max_v, unsigned_table, UInt8(0)
            ),
        )


def _q8_64_authority_config(
    config: ConfigurationRecord,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    opt: OptimizerConfiguration,
) raises -> ConfigurationRecord:
    try:
        return ConfigurationRecord(
            config.contract_id(),
            model,
            Optional(workload),
            Optional(opt),
            config.execution_configuration(),
        )
    except _:
        raise Error("q8_trainer_model_failed")


def check_independent_cpu_q8_trainer_values() raises:
    var fixture = _native_train_fixture("fp32", False, True)
    var config = _admit_cfg(fixture.request)
    var opt = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var workload = config._workload.value()
    var model: ModelConfiguration
    try:
        model = ModelConfiguration(64, 64, 64, 1, 64, True, 1e-6)
    except _:
        raise Error("q8_trainer_model_failed")
    var auth_cfg1 = _q8_64_authority_config(config, model, workload, opt)
    var auth_cfg2 = _q8_64_authority_config(config, model, workload, opt)
    var init = AuthenticatedInitializationInput(UInt64(7))
    var init_sha = String("b") * 64
    var trainer = _open_q8_64_trainer(
        config, model, workload, opt, init, init_sha
    )
    var signed_table = materialize[_SIGNED_Q8_CODEBOOK_BITS]()
    var unsigned_table = materialize[_UNSIGNED_Q8_CODEBOOK_BITS]()
    var b1 = opt.beta_one()
    var b2 = opt.beta_two()
    var auth1 = _build_q8_64_authority(
        auth_cfg1^,
        model,
        workload,
        trainer.parameter_generation_id(),
        UInt64(0),
        init_sha,
        init.parameter_seed(),
        UInt32(0x3E800000),
        UInt32(0x3F000000),
    )
    _assert_q8_block0_step_exact(
        trainer, auth1, opt, b1, b2, "q8-step-1", signed_table, unsigned_table
    )
    assert_equal(len(trainer.buffers.parameter_states[0].q8_first_scales), 1)
    assert_equal(
        len(trainer.buffers.parameter_states[0].q8_first_scales[0].data), 16
    )
    assert_equal(
        trainer.buffers.parameter_states[0].q8_first_scales[0].data[0]
        > Float32(0),
        True,
    )
    assert_equal(
        trainer.buffers.parameter_states[0].q8_second_scales[0].data[0]
        > Float32(0),
        True,
    )
    var auth2 = _build_q8_64_authority(
        auth_cfg2^,
        model,
        workload,
        trainer.parameter_generation_id(),
        UInt64(1),
        init_sha,
        init.parameter_seed(),
        UInt32(0x3EC00000),
        UInt32(0x3E800000),
    )
    _assert_q8_block0_step_exact(
        trainer,
        auth2,
        opt,
        b1 * b1,
        b2 * b2,
        "q8-step-2",
        signed_table,
        unsigned_table,
    )

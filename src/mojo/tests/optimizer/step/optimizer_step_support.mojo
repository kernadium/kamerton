"""Authenticated ModelTrainer CPU optimizer step fixtures and scalar reference math."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.optimizer import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    OptimizerFreezeSelection,
    OptimizerMomentKind,
    OptimizerState,
    OptimizerStateAndLedger,
    create_state,
    load_state,
)
from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
    _adamw32_values,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
    hash_update_step_operands,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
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
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    write_tensor_pack,
)
from tests.byte_support import _u32_le_payload
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _workload
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)


comptime _INITIALIZATION_SHA256 = (
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)
comptime _FP32_EXPONENT_MASK = UInt32(0x7F800000)


def _configuration() raises -> OptimizerConfiguration:
    var variant = _optimizer_configuration("adamw32").optimizer_variant()
    try:
        return OptimizerConfiguration(
            variant,
            0.01,
            0.9,
            0.999,
            0.00000001,
            0.1,
        )
    except _:
        raise Error("unexpected_step_configuration_refusal")


def _current(
    model: ModelConfiguration,
    source: _EngineParameterSource,
    configuration: OptimizerConfiguration,
) raises -> OptimizerStateAndLedger:
    var state: OptimizerState
    try:
        state = create_state(configuration, model, source)
    except error:
        raise Error("unexpected_step_state_refusal:" + error.identifier())
    var entries = List[NeuronResetGenerationEntry]()
    var ledger = NeuronResetGenerationLedger(_INITIALIZATION_SHA256, entries^)
    return OptimizerStateAndLedger(state^, ledger^)


def _output_weight_index(model: ModelConfiguration) raises -> UInt64:
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_step_plan_refusal:" + error.identifier())
    return UInt64(
        plan.descriptor_count()
        - (Int64(2) if model.output_bias() else Int64(1))
    )


def _source_parameter_bits(
    source: _EngineParameterSource,
    parameter_index: UInt64,
    logical_index: UInt64,
) raises -> UInt64:
    try:
        return source.parameter_logical_bits_at(parameter_index, logical_index)
    except error:
        raise Error("unexpected_source_parameter_refusal:" + error.identifier())


def _kat_element(
    configuration: OptimizerConfiguration,
    parameter_bits: UInt32,
    gradient_bits: UInt32,
) raises -> Tuple[UInt32, UInt32, UInt32]:
    var elem = _AdamW32Element(
        bitcast[DType.float32](parameter_bits),
        bitcast[DType.float32](gradient_bits),
        Float32(0),
        Float32(0),
        bitcast[DType.float32](UInt32(0x3F666666)),
        bitcast[DType.float32](UInt32(0x3F7FBE77)),
    )
    var hyper = _AdamW32Hyperparameters(
        configuration.beta_one(),
        configuration.beta_two(),
        configuration.learning_rate(),
        configuration.optimizer_epsilon(),
        configuration.weight_decay(),
        True,
    )
    var out = _adamw32_values(elem, hyper)
    if not out.all_intermediates_finite:
        raise Error("unexpected_step_kat_nonfinite")
    return (
        bitcast[DType.uint32](out.parameter),
        bitcast[DType.uint32](out.first),
        bitcast[DType.uint32](out.second),
    )


@fieldwise_init
struct _PackedGradients(Movable):
    var records: List[TensorRecord]
    var sha256: String


struct _GradientTable(Movable):
    var _names: List[String]
    var _shapes: List[List[UInt64]]
    var _offsets: List[Int]
    var _values: List[UInt64]

    def __init__(
        out self,
        model: ModelConfiguration,
        fill_bits: UInt32 = 0,
    ) raises:
        var plan: ParameterShapePlan
        try:
            plan = plan_parameter_shapes(model)
        except error:
            raise Error("unexpected_gradient_plan:" + error.identifier())
        var count = Int(plan.descriptor_count())
        self._names = List[String](capacity=count)
        self._shapes = List[List[UInt64]](capacity=count)
        self._offsets = List[Int](capacity=count)
        self._values = List[UInt64]()
        for index in range(count):
            try:
                var desc = plan.descriptor_at(Int64(index))
                var shape = desc.shape()
                self._names.append(desc.canonical_name())
                self._shapes.append(shape.dimensions())
                self._offsets.append(len(self._values))
                for _ in range(Int(shape.checked_element_count())):
                    self._values.append(UInt64(fill_bits))
            except error:
                raise Error("unexpected_gradient_desc:" + error.identifier())

    def set_bits(
        mut self,
        parameter_index: UInt64,
        logical_index: UInt64,
        bits: UInt32,
    ):
        var pos = self._offsets[Int(parameter_index)] + Int(logical_index)
        self._values[pos] = UInt64(bits)

    def to_records(self) raises -> _PackedGradients:
        var fp32: ElementDataType
        try:
            fp32 = ElementDataType.from_identifier("fp32")
        except _:
            raise Error("unexpected_fp32_dtype")
        var records = List[TensorRecord](capacity=len(self._names))
        for index in range(len(self._names)):
            var start = self._offsets[index]
            var stop = self._offsets[index + 1] if index + 1 < len(
                self._names
            ) else len(self._values)
            var words = List[UInt64](capacity=stop - start)
            for pos in range(start, stop):
                words.append(self._values[pos])
            try:
                records.append(
                    TensorRecord(
                        self._names[index],
                        fp32,
                        self._shapes[index].copy(),
                        _u32_le_payload(words),
                    )
                )
            except error:
                raise Error("unexpected_grad_record:" + error.identifier())
        var digest: String
        try:
            var packed = write_tensor_pack(
                records, ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
            )
            digest = hash_tensor_pack(packed)
        except error:
            raise Error("unexpected_grad_digest:" + error.identifier())
        return _PackedGradients(records^, digest)


def _step_config(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    dtype_name: String = "fp32",
) raises -> ConfigurationRecord:
    var execution = _execution(dtype_name)
    try:
        return ConfigurationRecord(
            "kamerton:configuration:1.0",
            model,
            Optional(workload),
            Optional(optimizer),
            execution^,
        )
    except _:
        raise Error("unexpected_step_config_refusal")


def _config_sha256(cfg: ConfigurationRecord) raises -> String:
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(cfg)
    except _:
        raise Error("unexpected_step_config_serialize_refusal")
    return _sha256_hex(bytes)


def _step_authority(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    generation: String,
    update_count: UInt64,
    frozen: List[UInt64],
    dtype_name: String = "fp32",
) raises -> _OptimizerDeviceUpdateAuthority:
    var cfg = _step_config(model, workload, optimizer, dtype_name)
    var cfg_sha = _config_sha256(cfg)
    var freeze: OptimizerFreezeSelection
    try:
        freeze = OptimizerFreezeSelection(model, frozen)
    except error:
        raise Error(error.identifier())
    var in_bits = List[UInt32]([UInt32(0)])
    var tgt_bits = List[UInt32]([UInt32(0)])
    var in_f32 = u32_to_f32_words(in_bits)
    var tgt_f32 = u32_to_f32_words(tgt_bits)
    try:
        var operand_sha = hash_update_step_operands(
            input_bits=in_bits, target_bits=tgt_bits
        )
        return _OptimizerDeviceUpdateAuthority(
            configuration=cfg^,
            configuration_sha256=cfg_sha,
            source_generation=generation,
            source_update_count=update_count,
            initialization_sha256=_INITIALIZATION_SHA256,
            parameter_seed=UInt64(0),
            input_identity=List[UInt8]([UInt8(1)]),
            target_identity=List[UInt8]([UInt8(2)]),
            freeze_identity=List[UInt8]([UInt8(3)]),
            operand_sha256=operand_sha,
            target_bits=tgt_bits^,
            input_f32=in_f32^,
            target_f32=tgt_f32^,
            freeze_selection=freeze^,
        )
    except error:
        raise Error(error.identifier())


def _open_step_trainer(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    dtype_name: String = "fp32",
) raises -> ModelTrainer[CpuOptimizerOps[DType.float32]]:
    var workload = _workload()
    var cfg = _step_config(model, workload, optimizer, dtype_name)
    var cfg_sha = _config_sha256(cfg)
    var ledger_copy: NeuronResetGenerationLedger
    try:
        ledger_copy = current._neuron_reset_generation_ledger.copy()
    except error:
        raise Error(error.identifier())
    var continuity = _OptimizerDeviceContinuity(
        cfg_sha,
        _INITIALIZATION_SHA256,
        UInt64(0),
        current.parameter_generation_id(),
        ledger_copy^,
        Optional[OptimizerResetEvidence](),
    )
    try:
        return open_cpu_trainer[DType.float32](
            source, workload, cfg, current, continuity
        )
    except error:
        raise Error(error.message())


@fieldwise_init
struct _CpuStepPublication(Movable):
    var source: _EngineParameterSource
    var state_and_ledger: OptimizerStateAndLedger
    var configuration_sha256: String


def _decode_step_publication(
    mut trainer: ModelTrainer[CpuOptimizerOps[DType.float32]],
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    dtype_name: String = "fp32",
) raises -> _CpuStepPublication:
    var cfg = _step_config(model, workload, optimizer, dtype_name)
    var cfg_sha = _config_sha256(cfg)
    var published: ModelCheckpointPublication
    var captured: InitializedEngine
    try:
        published = trainer.publish_checkpoint(cfg)
    except error:
        raise Error("unexpected_cpu_publish_refusal:" + String(error))
    try:
        captured = trainer.engine.capture_terminal_parameters()
    except error:
        raise Error("unexpected_cpu_capture_refusal:" + error.message())
    var after_source = _EngineParameterSource(captured^)
    var execution = _execution(dtype_name)
    var descriptor_bytes = published.optimizer.descriptor_bytes()
    var descriptor_sha: String
    try:
        descriptor_sha = _hash(descriptor_bytes)
    except error:
        raise Error("unexpected_cpu_descriptor_hash:" + error.identifier())
    var loaded: OptimizerStateAndLedger
    try:
        loaded = load_state(
            optimizer,
            model,
            execution,
            cfg_sha,
            after_source,
            published.optimizer,
            UInt64(len(descriptor_bytes)),
            descriptor_sha,
        )
    except error:
        raise Error("unexpected_cpu_reload_refusal:" + error.identifier())
    return _CpuStepPublication(after_source^, loaded^, cfg_sha)


def _apply_cpu_step(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    source: _EngineParameterSource,
    gradients: _GradientTable,
    current: OptimizerStateAndLedger,
    frozen: List[UInt64],
) raises -> _CpuStepPublication:
    var workload = _workload()
    var trainer = _open_step_trainer(model, optimizer, source, current)
    var authority = _step_authority(
        model,
        workload,
        optimizer,
        current.parameter_generation_id(),
        current.update_count(),
        frozen,
    )
    var packed = gradients.to_records()
    try:
        _ = trainer.apply_supplied_gradients(
            authority, packed.records, packed.sha256
        )
    except error:
        raise Error("unexpected_cpu_step_refusal:" + error.message())
    return _decode_step_publication(trainer, model, workload, optimizer)


def _cpu_step_refusal(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    source: _EngineParameterSource,
    gradients: _GradientTable,
    current: OptimizerStateAndLedger,
    frozen: List[UInt64],
    corrupt_digest: Bool = False,
) raises -> String:
    var packed = gradients.to_records()
    var digest = String(
        "0000000000000000000000000000000000000000000000000000000000000000"
    ) if corrupt_digest else packed.sha256
    var workload = _workload()
    var trainer: ModelTrainer[CpuOptimizerOps[DType.float32]]
    try:
        trainer = _open_step_trainer(model, optimizer, source, current)
    except error:
        return String(error)
    var authority: _OptimizerDeviceUpdateAuthority
    try:
        authority = _step_authority(
            model,
            workload,
            optimizer,
            current.parameter_generation_id(),
            current.update_count(),
            frozen,
        )
    except error:
        return String(error)
    try:
        _ = trainer.apply_supplied_gradients(authority, packed.records, digest)
    except error:
        return error.message()
    return "not_refused"


def _published_parameter_bits(
    publication: _CpuStepPublication,
    parameter_index: UInt64,
    logical_index: UInt64,
) raises -> UInt64:
    try:
        return publication.source._engine.parameter_storage_bits_at(
            parameter_index
        )[Int(logical_index)]
    except error:
        raise Error("unexpected_published_param_bits:" + error.identifier())


def _published_moment_bits(
    publication: _CpuStepPublication,
    parameter_index: UInt64,
    kind: OptimizerMomentKind,
) raises -> List[UInt32]:
    try:
        return (
            publication.state_and_ledger._optimizer_state.moment_fp32_bits_at(
                parameter_index, kind
            )
        )
    except error:
        raise Error("unexpected_published_moment_bits:" + error.identifier())


def _published_product_bits(
    publication: _CpuStepPublication,
    kind: OptimizerMomentKind,
    cohort: UInt64,
) raises -> UInt32:
    try:
        return publication.state_and_ledger.cohort_product_bits_at(kind, cohort)
    except error:
        raise Error("unexpected_published_product_bits:" + error.identifier())

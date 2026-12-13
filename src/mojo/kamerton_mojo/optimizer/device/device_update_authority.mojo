"""Optimizer-owned private phase authority, populated by the existing runner admission."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.freeze_selection import (
    OptimizerFreezeSelection,
)
from kamerton_mojo.optimizer.update_generation import (
    _derive_update_generation,
    _frame,
    _frame_text,
)


def _same_model_configuration(
    expected: ModelConfiguration, actual: ModelConfiguration
) -> Bool:
    """Every architecture value of the two model configurations is equal."""
    return (
        expected.input_width() == actual.input_width()
        and expected.model_width() == actual.model_width()
        and expected.intermediate_width() == actual.intermediate_width()
        and expected.block_count() == actual.block_count()
        and expected.output_width() == actual.output_width()
        and expected.output_bias() == actual.output_bias()
        and expected.rms_epsilon() == actual.rms_epsilon()
    )


def _is_mojo_numeric_tuple(
    execution: ExecutionConfiguration, compute_dtype: String
) -> Bool:
    """Admit the Mojo numeric tuple of one compute dtype.

    Mojo engine, FP32 master and accumulation, `compute_dtype` compute and
    storage, and no materialization.
    """
    return (
        execution.route().engine_id() == "mojo"
        and execution.master_data_type().identifier() == "fp32"
        and execution.accumulation_data_type().identifier() == "fp32"
        and execution.compute_data_type().identifier() == compute_dtype
        and execution.storage_data_type().identifier() == compute_dtype
        and execution.materialization_permission() == "forbid"
    )


def _same_optimizer_configuration(
    expected: OptimizerConfiguration, actual: OptimizerConfiguration
) -> Bool:
    """The variants and the binary32 bits of every hyperparameter are equal."""
    return (
        expected.optimizer_variant().identifier()
        == actual.optimizer_variant().identifier()
        and bitcast[DType.uint32](expected.learning_rate())
        == bitcast[DType.uint32](actual.learning_rate())
        and bitcast[DType.uint32](expected.beta_one())
        == bitcast[DType.uint32](actual.beta_one())
        and bitcast[DType.uint32](expected.beta_two())
        == bitcast[DType.uint32](actual.beta_two())
        and bitcast[DType.uint32](expected.optimizer_epsilon())
        == bitcast[DType.uint32](actual.optimizer_epsilon())
        and bitcast[DType.uint32](expected.weight_decay())
        == bitcast[DType.uint32](actual.weight_decay())
    )


def hash_update_step_operands(
    *,
    input_bits: List[UInt32],
    target_bits: List[UInt32],
) raises OptimizerStateError -> String:
    """Compute one SHA-256 digest over pre-rounding input/target words before READY."""
    var payload = List[UInt8](
        capacity=len(input_bits) * 4 + len(target_bits) * 4 + 64
    )
    _frame_text(payload, "kamerton-mojo-update-operands-v1")
    var words = List[UInt8](capacity=len(input_bits) * 4)
    for bits in input_bits:
        for index in range(4):
            words.append(UInt8(bits >> UInt32(index * 8)))
    _frame(payload, words)
    words = List[UInt8](capacity=len(target_bits) * 4)
    for bits in target_bits:
        for index in range(4):
            words.append(UInt8(bits >> UInt32(index * 8)))
    _frame(payload, words)
    try:
        return _sha256_hex(payload)
    except _:
        raise OptimizerStateError.parameter_transaction_refused


def _authority_binding(
    *,
    configuration_sha: String,
    source_generation: String,
    source_count: UInt64,
    initialization_sha: String,
    parameter_seed: UInt64,
    input_identity: List[UInt8],
    target_identity: List[UInt8],
    freeze_identity: List[UInt8],
    operand_sha: String,
    selection: OptimizerFreezeSelection,
) raises OptimizerStateError -> String:
    var binding = List[UInt8]()
    _frame_text(binding, "kamerton-mojo-private-device-phase-authority-v1")
    _frame_text(binding, configuration_sha)
    _frame_text(binding, source_generation)
    _frame_text(binding, String(source_count))
    _frame_text(binding, initialization_sha)
    _frame_text(binding, String(parameter_seed))
    _frame(binding, input_identity)
    _frame(binding, target_identity)
    _frame(binding, freeze_identity)
    _frame_text(binding, operand_sha)
    _frame_text(binding, String(selection.frozen_cohort_count()))
    for index in range(Int(selection.frozen_cohort_count())):
        _frame_text(
            binding, String(selection.frozen_cohort_ordinal_at(UInt64(index)))
        )
    try:
        return _sha256_hex(binding)
    except _:
        raise OptimizerStateError.parameter_transaction_refused


struct _OptimizerDeviceUpdateAuthority(Movable):
    """One complete configuration and its authenticated pre-rounding phase inputs.

    This is an internal implementation value, never a wire shape or receipt.
    Runner proves artifact, lineage and predecessor joins before constructing it.
    Device completion separately proves the actual counter and gradient digest.
    """

    var configuration: ConfigurationRecord
    var configuration_sha256: String
    var source_generation: String
    var source_update_count: UInt64
    var initialization_sha256: String
    var parameter_seed: UInt64
    var input_identity: List[UInt8]
    var target_identity: List[UInt8]
    var freeze_identity: List[UInt8]
    var operand_sha256: String
    var target_bits: List[UInt32]
    var input_f32: List[Float32]
    var target_f32: List[Float32]
    var freeze_selection: OptimizerFreezeSelection
    var binding_sha256: String

    def __init__(
        out self,
        *,
        var configuration: ConfigurationRecord,
        configuration_sha256: String,
        source_generation: String,
        source_update_count: UInt64,
        initialization_sha256: String,
        parameter_seed: UInt64,
        var input_identity: List[UInt8],
        var target_identity: List[UInt8],
        var freeze_identity: List[UInt8],
        operand_sha256: String,
        var target_bits: List[UInt32],
        var input_f32: List[Float32],
        var target_f32: List[Float32],
        var freeze_selection: OptimizerFreezeSelection,
    ) raises OptimizerStateError:
        """Build an update authority from pre-hashed config, freeze, and Float32 pairs."""
        freeze_selection._require_layout(configuration.model_configuration())
        if not _is_lowercase_sha256(configuration_sha256):
            raise OptimizerStateError.invalid_configuration_sha256
        if not _is_lowercase_sha256(
            source_generation
        ) or not _is_lowercase_sha256(initialization_sha256):
            raise OptimizerStateError.invalid_parameter_generation_id
        if not _is_lowercase_sha256(operand_sha256):
            raise OptimizerStateError.parameter_transaction_refused
        var binding = _authority_binding(
            configuration_sha=configuration_sha256,
            source_generation=source_generation,
            source_count=source_update_count,
            initialization_sha=initialization_sha256,
            parameter_seed=parameter_seed,
            input_identity=input_identity,
            target_identity=target_identity,
            freeze_identity=freeze_identity,
            operand_sha=operand_sha256,
            selection=freeze_selection,
        )
        self.configuration = configuration^
        self.configuration_sha256 = configuration_sha256
        self.source_generation = source_generation
        self.source_update_count = source_update_count
        self.initialization_sha256 = initialization_sha256
        self.parameter_seed = parameter_seed
        self.input_identity = input_identity^
        self.target_identity = target_identity^
        self.freeze_identity = freeze_identity^
        self.operand_sha256 = operand_sha256
        self.target_bits = target_bits^
        self.input_f32 = input_f32^
        self.target_f32 = target_f32^
        self.freeze_selection = freeze_selection^
        self.binding_sha256 = binding

    def rebind_source(
        mut self,
        *,
        source_generation: String,
        source_update_count: UInt64,
    ) raises OptimizerStateError:
        """Verify existing binding, then advance an existing pair authority in O(1)."""
        self._require_record_authentication()
        if not _is_lowercase_sha256(source_generation):
            raise OptimizerStateError.invalid_parameter_generation_id
        var binding = _authority_binding(
            configuration_sha=self.configuration_sha256,
            source_generation=source_generation,
            source_count=source_update_count,
            initialization_sha=self.initialization_sha256,
            parameter_seed=self.parameter_seed,
            input_identity=self.input_identity,
            target_identity=self.target_identity,
            freeze_identity=self.freeze_identity,
            operand_sha=self.operand_sha256,
            selection=self.freeze_selection,
        )
        self.source_generation = source_generation
        self.source_update_count = source_update_count
        self.binding_sha256 = binding

    def _require_record_authentication(self) raises OptimizerStateError:
        if (
            _authority_binding(
                configuration_sha=self.configuration_sha256,
                source_generation=self.source_generation,
                source_count=self.source_update_count,
                initialization_sha=self.initialization_sha256,
                parameter_seed=self.parameter_seed,
                input_identity=self.input_identity,
                target_identity=self.target_identity,
                freeze_identity=self.freeze_identity,
                operand_sha=self.operand_sha256,
                selection=self.freeze_selection,
            )
            != self.binding_sha256
        ):
            raise OptimizerStateError.parameter_transaction_refused

    def require_binding(
        self,
        model: ModelConfiguration,
        workload: WorkloadConfiguration,
        optimizer: OptimizerConfiguration,
        generation: String,
        parameter_seed: UInt64,
        compute_dtype: String,
    ) raises OptimizerStateError:
        self._require_record_authentication()
        var expected = self.configuration.model_configuration()
        if (
            self.source_generation != generation
            or self.parameter_seed != parameter_seed
        ):
            raise OptimizerStateError.parameter_generation_mismatch
        if not _same_model_configuration(expected, model):
            raise OptimizerStateError.parameter_plan_mismatch
        var expected_workload: WorkloadConfiguration
        var expected_optimizer: OptimizerConfiguration
        var execution: ExecutionConfiguration
        var expected_loss: String
        var actual_loss: String
        try:
            expected_workload = self.configuration.workload_configuration()
            expected_optimizer = self.configuration.optimizer_configuration()
            execution = self.configuration.execution_configuration()
            expected_loss = expected_workload.loss_identity().identifier()
            actual_loss = workload.loss_identity().identifier()
        except _:
            raise OptimizerStateError.configuration_mismatch
        if (
            expected_workload.batch_size() != workload.batch_size()
            or expected_loss != actual_loss
        ):
            raise OptimizerStateError.configuration_mismatch
        if not _same_optimizer_configuration(expected_optimizer, optimizer):
            raise OptimizerStateError.configuration_mismatch
        if not _is_mojo_numeric_tuple(execution, compute_dtype):
            raise OptimizerStateError.configuration_mismatch
        self.freeze_selection._require_layout(model)

    def require_source_count(
        self, actual_count: UInt64
    ) raises OptimizerStateError:
        # Exhaustion remains unconditionally fatal at the device count gate.
        if (
            actual_count != self.source_update_count
            and actual_count != UInt64.MAX
        ):
            raise OptimizerStateError.parameter_generation_mismatch

    def derive_generation(self) raises OptimizerStateError -> String:
        var next_generation = _derive_update_generation(
            self.configuration_sha256,
            self.source_generation,
            self.source_update_count,
            self.input_identity,
            self.target_identity,
            self.freeze_identity,
            self.initialization_sha256,
        )
        if next_generation == self.source_generation:
            raise OptimizerStateError.parameter_generation_unchanged
        return next_generation

"""Immutable complete snapshot and raw metric test fixtures."""

from std.collections import (
    List,
)
from std.memory import (
    bitcast,
)
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    NumericDataType,
    OptimizerConfiguration,
    OptimizerVariant,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.diagnostics import (
    inspect,
    DiagnosticError,
    DiagnosticField,
    DiagnosticInspection,
    DiagnosticLayerSignal,
    DiagnosticMetric,
    DiagnosticNeuronSignal,
    DiagnosticNumericKind,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
)


comptime _CONFIGURATION_SHA256 = (
    "975bf4ea6f5d062ebdb28706c9aca198d698232e3368255822523673840d3126"
)
comptime _ENGINE_IDENTITY = (
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
)
comptime _OPTIMIZER_IDENTITY = (
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)
comptime _GENERATION_IDENTITY = (
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
)


def _configuration() raises -> ConfigurationRecord:
    try:
        var model = ModelConfiguration(
            2,
            2,
            2,
            1,
            2,
            False,
            0.000001,
        )
        var workload = Optional[WorkloadConfiguration](
            WorkloadConfiguration(
                3,
                Optional[LossIdentity](
                    LossIdentity.from_identifier("mean_squared_error")
                ),
            )
        )
        var optimizer: Optional[
            OptimizerConfiguration
        ] = OptimizerConfiguration(
            OptimizerVariant.from_identifier("hybrid_blockwise_adamw8bit"),
            0.01,
            0.9,
            0.999,
            0.00000001,
            0.1,
        )
        var fp32 = NumericDataType.from_identifier("fp32")
        var fp64 = NumericDataType.from_identifier("fp64")
        var execution = ExecutionConfiguration(
            "mojo_cpu",
            "host",
            "mojo",
            "fp32",
            "x86_64",
            "cpu_0",
            fp32,
            fp32,
            fp64,
            fp32,
            "deny",
        )
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            workload,
            optimizer,
            execution^,
        )
    except error:
        raise Error(
            "unexpected_diagnostic_configuration_refusal:" + error.identifier()
        )


def _extent(parameter_index: UInt64) raises DiagnosticError -> Int:
    if parameter_index >= 7:
        raise DiagnosticError.snapshot_source_refused
    if parameter_index == 1 or parameter_index == 5:
        return 2
    return 4


def _zeros(count: Int) -> List[Float64]:
    var values = List[Float64](capacity=count)
    for _ in range(count):
        values.append(0.0)
    return values^


def _parameter_values(
    parameter_index: UInt64,
) raises DiagnosticError -> List[Float64]:
    var values = _zeros(_extent(parameter_index))
    if parameter_index == 0:
        values[0] = 3.0
        values[1] = -4.0
    elif parameter_index == 2:
        values[0] = 3.0
        values[1] = 4.0
    elif parameter_index == 4:
        values[0] = 3.0
        values[2] = 4.0
    elif parameter_index == 6:
        values[0] = 1.0
        values[1] = 2.0
    return values^


def _gradient_values(
    parameter_index: UInt64,
) raises DiagnosticError -> List[Float64]:
    var values = _zeros(_extent(parameter_index))
    if parameter_index == 0:
        values[0] = 1.0
        values[1] = -3.0
    elif parameter_index == 2 or parameter_index == 6:
        values[0] = 1.0
    return values^


struct _CompleteEngineSnapshot(ReadOnlyDiagnosticEngineSnapshot):
    var _fault: UInt8

    def __init__(out self, fault: UInt8 = 0):
        self._fault = fault

    def configuration_sha256(self) raises DiagnosticError -> String:
        if self._fault == 2:
            return "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        return _CONFIGURATION_SHA256

    def parameter_generation_id(self) raises DiagnosticError -> String:
        return _GENERATION_IDENTITY

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        if self._fault == 3:
            return "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        return _ENGINE_IDENTITY

    def has_parameter_gradient(self, parameter_index: UInt64) -> Bool:
        return self._fault != 1 and parameter_index < 7

    def parameter_gradient(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        if not self.has_parameter_gradient(parameter_index):
            raise DiagnosticError.snapshot_source_refused
        return DiagnosticNumericSeries(_gradient_values(parameter_index))

    def has_per_sample_losses(self) -> Bool:
        return self._fault != 1

    def per_sample_losses(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        if not self.has_per_sample_losses():
            raise DiagnosticError.snapshot_source_refused
        return DiagnosticNumericSeries([1.0, 2.0, 4.0])

    def has_layer_signal(
        self, layer_ordinal: Int32, signal: DiagnosticLayerSignal
    ) -> Bool:
        _ = signal
        return self._fault != 1 and layer_ordinal >= 0 and layer_ordinal <= 1

    def layer_signal(
        self, layer_ordinal: Int32, signal: DiagnosticLayerSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        if not self.has_layer_signal(layer_ordinal, signal):
            raise DiagnosticError.snapshot_source_refused
        if self._fault == 4:
            return DiagnosticNumericMatrix(1, 1, [1.0])
        if layer_ordinal == 0:
            if signal == DiagnosticLayerSignal.activation:
                return DiagnosticNumericMatrix(
                    3, 2, [3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
                )
            return DiagnosticNumericMatrix(3, 2, [0.0, 0.0, 6.0, 8.0, 0.0, 0.0])
        if signal == DiagnosticLayerSignal.activation:
            return DiagnosticNumericMatrix(3, 2, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        return DiagnosticNumericMatrix(3, 2, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0])

    def has_neuron_signal(
        self, block_number: Int32, signal: DiagnosticNeuronSignal
    ) -> Bool:
        _ = signal
        return self._fault != 1 and block_number == 0

    def neuron_signal(
        self, block_number: Int32, signal: DiagnosticNeuronSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        if not self.has_neuron_signal(block_number, signal):
            raise DiagnosticError.snapshot_source_refused
        if signal == DiagnosticNeuronSignal.activation:
            return DiagnosticNumericMatrix(3, 2, [1.0, 0.0, 0.0, 0.0, 3.0, 0.0])
        if signal == DiagnosticNeuronSignal.gradient:
            return DiagnosticNumericMatrix(
                3, 2, [2.0, 1.0, -2.0, 0.0, 1.0, -1.0]
            )
        return DiagnosticNumericMatrix(
            3, 2, [10.0, -10.0, 10.0, -10.0, 10.0, -10.0]
        )

    def has_parameter(self, parameter_index: UInt64) -> Bool:
        return self._fault != 1 and parameter_index < 7

    def parameter(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        if not self.has_parameter(parameter_index):
            raise DiagnosticError.snapshot_source_refused
        return DiagnosticNumericSeries(_parameter_values(parameter_index))


struct _CompleteOptimizerSnapshot(ReadOnlyDiagnosticOptimizerSnapshot):
    var _fault: UInt8

    def __init__(out self, fault: UInt8 = 0):
        self._fault = fault

    def is_present(self) -> Bool:
        return True

    def configuration_sha256(self) raises DiagnosticError -> String:
        return _CONFIGURATION_SHA256

    def optimizer_variant_id(self) raises DiagnosticError -> String:
        return "hybrid_blockwise_adamw8bit"

    def parameter_generation_id(self) raises DiagnosticError -> String:
        if self._fault == 1:
            return "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        return _GENERATION_IDENTITY

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        return _OPTIMIZER_IDENTITY

    def has_first_moment_codebook(self) -> Bool:
        return True

    def first_moment_codebook(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        return DiagnosticNumericSeries(_zeros(256))

    def has_parameter_state(self, parameter_index: UInt64) -> Bool:
        return parameter_index < 7

    def parameter_state(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
        var count = _extent(parameter_index)
        var first = _zeros(count)
        var second = _zeros(count)
        var first_product = _zeros(count)
        var second_product = _zeros(count)
        for index in range(count):
            first_product[index] = 1.0
            second_product[index] = 1.0
        if parameter_index == 0:
            first[0] = 1.0
            first[1] = 2.0
            first[2] = 2.0
            second[0] = 4.0
        return DiagnosticOptimizerParameterSnapshot(
            first,
            second,
            first_product,
            second_product,
            parameter_index == 0,
        )


def _inspect_complete() raises -> DiagnosticInspection:
    var configuration = _configuration()
    try:
        return inspect(
            configuration,
            _CONFIGURATION_SHA256,
            _CompleteEngineSnapshot(),
            _CompleteOptimizerSnapshot(),
        )
    except error:
        raise Error(
            "unexpected_diagnostic_inspection_refusal:" + error.identifier()
        )


def _metric(
    inspection: DiagnosticInspection,
    subject_identity: String,
    field: DiagnosticField,
) raises -> DiagnosticMetric:
    for index in range(Int(inspection.metric_count())):
        var metric: DiagnosticMetric
        try:
            metric = inspection.metric_at(UInt64(index))
        except error:
            raise Error(
                "unexpected_diagnostic_metric_refusal:" + error.identifier()
            )
        if (
            metric.subject().canonical_identity() == subject_identity
            and metric.field() == field
        ):
            return metric^
    raise Error(
        "missing_diagnostic_metric:" + subject_identity + ":" + field.field_id()
    )


def _raw_bits(metric: DiagnosticMetric, index: UInt8) raises -> UInt64:
    try:
        var value = metric.value_at(index)
        if value.numeric_kind() == DiagnosticNumericKind.unsigned_count:
            return value.count()
        return bitcast[DType.uint64](value.number())
    except error:
        raise Error("unexpected_diagnostic_value_refusal:" + error.identifier())

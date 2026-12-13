"""Private runner composition of current immutable parameter/optimizer diagnostics.

The selected in-memory ports/formulas are reused unchanged. No public inspect
projection, capture shape, producer receipt or route is introduced. Optional
runtime signals not supplied to this parameter-only composition remain absent.
"""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.diagnostics import (
    AbsentDiagnosticOptimizerSnapshot,
    DiagnosticError,
    DiagnosticInspection,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
    ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
    inspect,
)
from kamerton_mojo.diagnostics.core import _append_text, _hash
from kamerton_mojo.engine.state import dump_state as dump_parameters
from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
    OptimizerStateAndLedger,
)
from kamerton_mojo.optimizer.cohort_mapping import _cohort_ordinal
from kamerton_mojo.optimizer.q8.q8_codec import (
    _logical_moment_bits,
    _q8_table,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    dump_state as dump_optimizer,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
)


def _configuration_identity(
    configuration: ConfigurationRecord,
) raises DiagnosticError -> String:
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
    except _:
        raise DiagnosticError.snapshot_mismatch
    return _hash(bytes)


def _snapshot_content_identity(
    domain: String, configuration: String, generation: String, content: String
) raises DiagnosticError -> String:
    # Private adapter identity uses the diagnostics owner's existing framing.
    # Bind full configuration, transaction generation and complete content; a
    # count/timestamp or parameter fingerprint alone cannot authorize a snapshot.
    var bytes = List[UInt8]()
    _append_text(bytes, domain)
    _append_text(bytes, configuration)
    _append_text(bytes, generation)
    _append_text(bytes, content)
    return _hash(bytes)


@fieldwise_init
struct _ParameterDiagnosticSnapshot(Movable, ReadOnlyDiagnosticEngineSnapshot):
    var _configuration_sha256: String
    var _generation: String
    var _identity: String
    var _parameters: List[DiagnosticNumericSeries]

    def configuration_sha256(self) raises DiagnosticError -> String:
        return self._configuration_sha256

    def parameter_generation_id(self) raises DiagnosticError -> String:
        return self._generation

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        return self._identity

    def has_parameter(self, index: UInt64) -> Bool:
        return index < UInt64(len(self._parameters))

    def parameter(
        self, index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        if not self.has_parameter(index):
            raise DiagnosticError.invalid_snapshot_shape
        return self._parameters[Int(index)].copy()

    def has_parameter_gradient(self, index: UInt64) -> Bool:
        return False

    def parameter_gradient(
        self, index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        raise DiagnosticError.snapshot_source_refused

    def has_per_sample_losses(self) -> Bool:
        return False

    def per_sample_losses(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        raise DiagnosticError.snapshot_source_refused

    def has_layer_signal(
        self, ordinal: Int32, signal: DiagnosticLayerSignal
    ) -> Bool:
        return False

    def layer_signal(
        self, ordinal: Int32, signal: DiagnosticLayerSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        raise DiagnosticError.snapshot_source_refused

    def has_neuron_signal(
        self, block: Int32, signal: DiagnosticNeuronSignal
    ) -> Bool:
        return False

    def neuron_signal(
        self, block: Int32, signal: DiagnosticNeuronSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        raise DiagnosticError.snapshot_source_refused


@fieldwise_init
struct _OptimizerDiagnosticSnapshot(
    Movable, ReadOnlyDiagnosticOptimizerSnapshot
):
    var _configuration_sha256: String
    var _variant: String
    var _generation: String
    var _identity: String
    var _parameters: List[DiagnosticOptimizerParameterSnapshot]
    var _first_codebook: List[Float64]

    def is_present(self) -> Bool:
        return True

    def configuration_sha256(self) raises DiagnosticError -> String:
        return self._configuration_sha256

    def optimizer_variant_id(self) raises DiagnosticError -> String:
        return self._variant

    def parameter_generation_id(self) raises DiagnosticError -> String:
        return self._generation

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        return self._identity

    def has_parameter_state(self, index: UInt64) -> Bool:
        return index < UInt64(len(self._parameters))

    def parameter_state(
        self, index: UInt64
    ) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
        if not self.has_parameter_state(index):
            raise DiagnosticError.invalid_optimizer_state
        return self._parameters[Int(index)].copy()

    def has_first_moment_codebook(self) -> Bool:
        return len(self._first_codebook) != 0

    def first_moment_codebook(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        if not self.has_first_moment_codebook():
            raise DiagnosticError.snapshot_source_refused
        return DiagnosticNumericSeries(self._first_codebook.copy())


def capture_diagnostic_parameters(
    configuration: ConfigurationRecord, source: _EngineParameterSource
) raises DiagnosticError -> _ParameterDiagnosticSnapshot:
    """Snapshot the actual complete current registry, without changing its owner."""
    var configured_model: String
    var actual_model: String
    try:
        configured_model = _model_identity(configuration.model_configuration())
        actual_model = _model_identity(source._engine.model_configuration())
    except _:
        raise DiagnosticError.parameter_plan_mismatch
    if configured_model != actual_model:
        raise DiagnosticError.snapshot_mismatch
    var configuration_sha256 = _configuration_identity(configuration)
    var generation = source._engine.parameter_generation_id()
    var content: String
    # Existing canonical dump authenticates complete names/shapes/dtypes/finiteness.
    # This read-only diagnostic operation is not a per-step resident train loop.
    try:
        content = dump_parameters(source._engine).artifact().sha256()
    except _:
        raise DiagnosticError.invalid_snapshot_value
    var parameters = List[DiagnosticNumericSeries]()
    for index in range(Int(source._engine.parameter_count())):
        var bits: List[UInt64]
        try:
            bits = source._engine.parameter_storage_bits_at(UInt64(index))
        except _:
            raise DiagnosticError.snapshot_source_refused
        var values = List[Float64](capacity=len(bits))
        for word in bits:
            if word > UInt64(UInt32.MAX):
                raise DiagnosticError.invalid_snapshot_value
            values.append(Float64(bitcast[DType.float32](UInt32(word))))
        parameters.append(DiagnosticNumericSeries(values))
    return _ParameterDiagnosticSnapshot(
        configuration_sha256,
        generation,
        _snapshot_content_identity(
            "kamerton-mojo-diagnostic-parameters-v1",
            configuration_sha256,
            generation,
            content,
        ),
        parameters^,
    )


def _logical_parameter_state(
    configuration: ConfigurationRecord,
    plan: ParameterShapePlan,
    state: OptimizerStateAndLedger,
    index: UInt64,
) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
    var first_bits: List[UInt32]
    var second_bits: List[UInt32]
    var q8: Bool
    try:
        first_bits = _logical_moment_bits(
            state._optimizer_state, index, OptimizerMomentKind.first
        )
        second_bits = _logical_moment_bits(
            state._optimizer_state, index, OptimizerMomentKind.second
        )
        q8 = (
            state.moment_storage_kind_at(index, OptimizerMomentKind.first)
            == OptimizerMomentStorageKind.blockwise_q8
        )
    except _:
        raise DiagnosticError.invalid_optimizer_state
    var descriptor: ParameterShapeDescriptor
    try:
        descriptor = plan.descriptor_at(Int64(index))
    except _:
        raise DiagnosticError.parameter_plan_mismatch
    var first = List[Float64](capacity=len(first_bits))
    var second = List[Float64](capacity=len(second_bits))
    var first_product = List[Float64](capacity=len(first_bits))
    var second_product = List[Float64](capacity=len(second_bits))
    for element in range(len(first_bits)):
        var product_one: UInt32
        var product_two: UInt32
        try:
            # All cohort policy stays in the existing optimizer owner.
            var cohort = _cohort_ordinal(
                configuration.model_configuration(), descriptor, UInt64(element)
            )
            product_one = state.cohort_product_bits_at(
                OptimizerMomentKind.first, cohort
            )
            product_two = state.cohort_product_bits_at(
                OptimizerMomentKind.second, cohort
            )
        except _:
            raise DiagnosticError.invalid_optimizer_state
        first.append(Float64(bitcast[DType.float32](first_bits[element])))
        second.append(Float64(bitcast[DType.float32](second_bits[element])))
        first_product.append(Float64(bitcast[DType.float32](product_one)))
        second_product.append(Float64(bitcast[DType.float32](product_two)))
    return DiagnosticOptimizerParameterSnapshot(
        first, second, first_product, second_product, q8
    )


def capture_diagnostic_optimizer(
    configuration: ConfigurationRecord,
    source: _EngineParameterSource,
    state: OptimizerStateAndLedger,
) raises DiagnosticError -> _OptimizerDiagnosticSnapshot:
    var configuration_sha256 = _configuration_identity(configuration)
    var optimizer: OptimizerConfiguration
    var execution: ExecutionConfiguration
    var plan: ParameterShapePlan
    try:
        optimizer = configuration.optimizer_configuration()
        execution = configuration.execution_configuration()
        plan = plan_parameter_shapes(configuration.model_configuration())
    except _:
        raise DiagnosticError.snapshot_mismatch
    var descriptor: List[UInt8]
    try:
        # The OPT-STATE-001 descriptor transitively binds the whole moment/age
        # TensorPack and initialization/reset ledger, not just decoded floats.
        descriptor = dump_optimizer(
            optimizer,
            configuration.model_configuration(),
            execution,
            configuration_sha256,
            source,
            state,
        ).descriptor_bytes()
    except _:
        raise DiagnosticError.invalid_optimizer_state
    var parameters = List[DiagnosticOptimizerParameterSnapshot]()
    var codebook = List[Float64]()
    var has_q8 = False
    for index in range(Int(state.parameter_state_count())):
        var parameter = _logical_parameter_state(
            configuration, plan, state, UInt64(index)
        )
        has_q8 = has_q8 or parameter.uses_blockwise_q8()
        parameters.append(parameter^)
    if has_q8:
        var table = _q8_table(OptimizerMomentKind.first)
        for index in range(len(table)):
            codebook.append(Float64(bitcast[DType.float32](table[index])))
    var generation = state.parameter_generation_id()
    return _OptimizerDiagnosticSnapshot(
        configuration_sha256,
        state.optimizer_variant().identifier(),
        generation,
        _snapshot_content_identity(
            "kamerton-mojo-diagnostic-optimizer-v1",
            configuration_sha256,
            generation,
            _hash(descriptor),
        ),
        parameters^,
        codebook^,
    )


def inspect_parameter_state(
    configuration: ConfigurationRecord, source: _EngineParameterSource
) raises DiagnosticError -> DiagnosticInspection:
    var parameters = capture_diagnostic_parameters(configuration, source)
    var absent = AbsentDiagnosticOptimizerSnapshot()
    return inspect(
        configuration, parameters.configuration_sha256(), parameters, absent
    )


def inspect_authenticated_training(
    configuration: ConfigurationRecord, admitted: AuthenticatedTrainingState
) raises DiagnosticError -> DiagnosticInspection:
    if admitted.configuration_sha256 != _configuration_identity(configuration):
        raise DiagnosticError.snapshot_mismatch
    try:
        admitted.initialization.require_training_lineage(
            admitted.optimizer.initialization_event_identity_sha256()
        )
    except _:
        raise DiagnosticError.snapshot_mismatch
    var parameters = capture_diagnostic_parameters(
        configuration, admitted.parameters
    )
    var optimizer = capture_diagnostic_optimizer(
        configuration, admitted.parameters, admitted.optimizer
    )
    return inspect(
        configuration, admitted.configuration_sha256, parameters, optimizer
    )

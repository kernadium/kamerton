"""Actual current artifact/state read-only diagnostic adapter controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.diagnostics import (
    DiagnosticEvidenceDisposition,
    DiagnosticInspection,
    DiagnosticMetric,
    DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot,
)
from kamerton_mojo.engine.state import capture_parameters
from kamerton_mojo.optimizer import (
    load_state,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
)
from kamerton_mojo.runner.diagnostic_snapshots import (
    _configuration_identity,
    _OptimizerDiagnosticSnapshot,
    _ParameterDiagnosticSnapshot,
    capture_diagnostic_optimizer,
    capture_diagnostic_parameters,
    inspect_authenticated_training,
    inspect_parameter_state,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
)
from kamerton_mojo.runner.initialization.initialization_lineage import (
    AuthenticatedInitializationRecord,
    decode_initialization_record,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _model
from tests.ordinary.ordinary_initialization_tests import _outputs
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.state.optimizer_state_load_support import _hash


def _configuration(
    variant: String, matrix_width: Int64 = 2
) raises -> ConfigurationRecord:
    var optimizer = _optimizer_configuration(variant)
    var model = _model(
        input_width=matrix_width,
        model_width=matrix_width,
        intermediate_width=2,
        output_width=2,
    )
    var execution = _execution("fp32")
    try:
        return ConfigurationRecord(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            Optional[OptimizerConfiguration](optimizer),
            execution^,
        )
    except error:
        raise Error(
            "unexpected_diagnostic_configuration_refusal:" + error.identifier()
        )


def _payload(
    payloads: List[RunnerOutputPayload], name: String
) raises -> List[UInt8]:
    for index in range(len(payloads)):
        if payloads[index].declaration().name() == name:
            return payloads[index].bytes()
    raise Error("missing_diagnostic_initial_payload:" + name)


def _admitted(
    configuration: ConfigurationRecord,
) raises -> AuthenticatedTrainingState:
    var payloads: List[RunnerOutputPayload]
    try:
        payloads = prepare_initialization(
            configuration, AuthenticatedInitializationInput(0), _outputs(True)
        )
    except error:
        raise Error(
            "unexpected_diagnostic_initialization_refusal:" + error.identifier()
        )
    var parameters = _payload(payloads, "initial_parameters")
    var parameters_sha = _hash(parameters)
    var record = _payload(payloads, "initialization_record")
    var record_sha = _hash(record)
    var descriptor = _payload(payloads, "initial_optimizer_state")
    var descriptor_sha = _hash(descriptor)
    var tensorpack = _payload(payloads, "initial_optimizer_state_tensorpack")
    var ledger = _payload(payloads, "initial_neuron_reset_ledger")
    var source: _EngineParameterSource
    try:
        source = _EngineParameterSource(
            capture_parameters(
                configuration.model_configuration(),
                parameters,
                UInt64(len(parameters)),
                parameters_sha,
            )
        )
    except error:
        raise Error(
            "unexpected_diagnostic_parameter_capture_refusal:"
            + error.identifier()
        )
    var configuration_bytes: List[UInt8]
    var optimizer: OptimizerConfiguration
    var execution: ExecutionConfiguration
    try:
        configuration_bytes = serialize_configuration(configuration)
        optimizer = configuration.optimizer_configuration()
        execution = configuration.execution_configuration()
    except _:
        raise Error("unexpected_diagnostic_configuration_serialization_refusal")
    var configuration_sha = _hash(configuration_bytes)
    var initialization: AuthenticatedInitializationRecord
    try:
        initialization = decode_initialization_record(
            record,
            UInt64(len(record)),
            record_sha,
            configuration.model_configuration(),
        )
    except error:
        raise Error(
            "unexpected_diagnostic_initialization_record_refusal:"
            + error.identifier()
        )
    var state: OptimizerStateAndLedger
    try:
        var members = OptimizerStateArtifactPayloads(
            descriptor, tensorpack, ledger
        )
        state = load_state(
            optimizer,
            configuration.model_configuration(),
            execution,
            configuration_sha,
            source,
            members,
            UInt64(len(descriptor)),
            descriptor_sha,
        )
    except error:
        raise Error(
            "unexpected_diagnostic_optimizer_load_refusal:" + error.identifier()
        )
    return AuthenticatedTrainingState(
        source^, state^, initialization^, configuration_sha
    )


def _engine_snapshot(
    configuration: ConfigurationRecord, admitted: AuthenticatedTrainingState
) raises -> _ParameterDiagnosticSnapshot:
    try:
        return capture_diagnostic_parameters(configuration, admitted.parameters)
    except error:
        raise Error(
            "unexpected_parameter_diagnostic_refusal:" + error.identifier()
        )


def _optimizer_snapshot(
    configuration: ConfigurationRecord, admitted: AuthenticatedTrainingState
) raises -> _OptimizerDiagnosticSnapshot:
    try:
        return capture_diagnostic_optimizer(
            configuration, admitted.parameters, admitted.optimizer
        )
    except error:
        raise Error(
            "unexpected_optimizer_diagnostic_refusal:" + error.identifier()
        )


def _inspection(
    configuration: ConfigurationRecord, admitted: AuthenticatedTrainingState
) raises -> DiagnosticInspection:
    try:
        return inspect_authenticated_training(configuration, admitted)
    except error:
        raise Error(
            "unexpected_current_diagnostic_inspection_refusal:"
            + error.identifier()
        )


def test_should_inspect_actual_parameters_and_optimizer_when_either_current_variant_is_initialized() raises:
    # Given: Actual ordinary initialization artifacts, authenticated by existing codecs.
    var variants: List[String] = ["adamw32", "hybrid_blockwise_adamw8bit"]
    for variant in variants:
        var configuration = _configuration(variant)
        var admitted = _admitted(configuration)
        var source_generation = (
            admitted.parameters._engine.parameter_generation_id()
        )
        var state_generation = admitted.optimizer.parameter_generation_id()
        var count = admitted.optimizer.update_count()
        # When: Immutable current snapshots feed the existing complete formula registry.
        var first = _inspection(configuration, admitted)
        var second = _inspection(configuration, admitted)
        var observed = UInt64(0)
        var absent = UInt64(0)
        for index in range(Int(first.metric_count())):
            var metric: DiagnosticMetric
            try:
                metric = first.metric_at(UInt64(index))
            except error:
                raise Error("unexpected_metric_refusal:" + error.identifier())
            if metric.disposition() == DiagnosticEvidenceDisposition.observed:
                observed += 1
            else:
                absent += 1
        # Then: Read-only inspection has genuine observed state and truthful missing signals.
        assert_equal(observed > 0, True)
        assert_equal(absent > 0, True)
        assert_equal(
            first.inspection_identity_sha256(),
            second.inspection_identity_sha256(),
        )
        assert_equal(
            admitted.parameters._engine.parameter_generation_id(),
            source_generation,
        )
        assert_equal(
            admitted.optimizer.parameter_generation_id(), state_generation
        )
        assert_equal(admitted.optimizer.update_count(), count)


def test_should_decode_q8_and_age_products_when_existing_optimizer_owner_materializes_state() raises:
    # Given: Real hybrid initialization with exact retained moment storage and cohort ages.
    # OPT-STATE-001 4096-element threshold: the input matrix is 64x64.
    var configuration = _configuration("hybrid_blockwise_adamw8bit", 64)
    var admitted = _admitted(configuration)
    var snapshot = _optimizer_snapshot(configuration, admitted)
    var parameter: DiagnosticOptimizerParameterSnapshot
    var table: DiagnosticNumericSeries
    try:
        parameter = snapshot.parameter_state(0)
        table = snapshot.first_moment_codebook()
    except error:
        raise Error(
            "unexpected_diagnostic_readout_refusal:" + error.identifier()
        )
    # When: Logical readout promotes the existing OPT-STATE-001 decoded FP32 bits, never re-encodes.
    var first: DiagnosticNumericSeries
    var second: DiagnosticNumericSeries
    var product: DiagnosticNumericSeries
    try:
        first = parameter.first_moment()
        second = parameter.second_moment()
        product = parameter.first_beta_product()
    except error:
        raise Error(
            "unexpected_diagnostic_moment_refusal:" + error.identifier()
        )
    # Then: Matrix-q8 zeros/products/codebook are exact; live owner remains unchanged.
    assert_equal(parameter.uses_blockwise_q8(), True)
    assert_equal(table.count(), UInt64(256))
    for index in range(Int(first.count())):
        var first_moment: Float64
        var second_moment: Float64
        var age: Float64
        try:
            first_moment = first.value_at(UInt64(index))
            second_moment = second.value_at(UInt64(index))
            age = product.value_at(UInt64(index))
        except error:
            raise Error(
                "unexpected_diagnostic_value_refusal:" + error.identifier()
            )
        assert_equal(first_moment, Float64(0))
        assert_equal(second_moment, Float64(0))
        assert_equal(age, Float64(1))
    assert_equal(admitted.optimizer.update_count(), UInt64(0))


def test_should_preserve_parameter_bytes_when_transaction_generation_and_configuration_are_bound() raises:
    # Given: An immutable snapshot of actual initialized parameter bytes.
    var configuration = _configuration("adamw32")
    var admitted = _admitted(configuration)
    var first = _engine_snapshot(configuration, admitted)
    var first_identity: String
    try:
        first_identity = first.snapshot_identity_sha256()
    except error:
        raise Error(
            "unexpected_diagnostic_identity_refusal:" + error.identifier()
        )
    var fingerprint = admitted.parameters._engine.parameter_fingerprint_sha256()
    # When: A private fixture changes only transaction identity, not numerical storage.
    admitted.parameters._engine._parameter_registry._parameter_generation_id = (
        String("d") * 64
    )
    var next = _engine_snapshot(configuration, admitted)
    var next_identity: String
    try:
        next_identity = next.snapshot_identity_sha256()
    except error:
        raise Error(
            "unexpected_diagnostic_identity_refusal:" + error.identifier()
        )
    # Then: New generation cannot alias old diagnostic authority/content remains read-only.
    assert_equal(next_identity != first_identity, True)
    assert_equal(
        admitted.parameters._engine.parameter_fingerprint_sha256(), fingerprint
    )
    var refused = String("")
    try:
        _ = inspect_authenticated_training(configuration, admitted)
    except error:
        refused = error.identifier()
    assert_equal(refused, "invalid_optimizer_state")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

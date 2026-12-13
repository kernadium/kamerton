"""Authenticated independent-start optimizer fixture inputs and handoff."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.engine.state import capture_parameters
from kamerton_mojo.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    load_state,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.optimizer.optimizer_failure import optimizer_failure
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    adopt_parameter_generation,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import _decimal_extent
from kamerton_mojo.runner.selftest.selftest_graph import (
    _fixture_configuration,
    _fixture_payload,
)
from kamerton_mojo.runner.snapshot.snapshot_json import digest, field, text
from kamerton_mojo.runner.train.training_phase_identity import (
    derive_update_generation,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)


@fieldwise_init
struct _PreparedOptimizerFixture(Movable):
    var prefix: String
    var configuration: ConfigurationRecord
    var configuration_sha256: String
    var source: _EngineParameterSource
    var state: OptimizerStateAndLedger
    var freeze_payload: RunnerInputPayload
    var gradient_payload: RunnerInputPayload
    var gradient_records: List[TensorRecord]
    var input: RunnerInputPayload
    var target: RunnerInputPayload
    var ledger: RunnerInputPayload
    var next_generation: String


@fieldwise_init
struct _OptimizerFixtureStart(Movable):
    var prefix: String
    var configuration: Optional[ConfigurationRecord]
    var configuration_sha256: String
    var source_generation: String
    var source: Optional[_EngineParameterSource]
    var state: Optional[OptimizerStateAndLedger]
    var ledger: Optional[RunnerInputPayload]


def _capture_optimizer_fixture_parameters(
    model: ModelConfiguration,
    parameters: RunnerInputPayload,
    source_generation: String,
) raises OperationFailure -> _EngineParameterSource:
    var source: _EngineParameterSource
    try:
        source = _EngineParameterSource(
            capture_parameters(
                model,
                parameters.bytes(),
                UInt64(len(parameters.bytes())),
                parameters.reference().sha256(),
            )
        )
    except _:
        raise _io("selftest_optimizer_parameters_refused")
    adopt_parameter_generation(source._engine, parameters, source_generation)
    return source^


def _prepare_optimizer_fixture_start(
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
) raises OperationFailure -> _OptimizerFixtureStart:
    var ordinal = _decimal_extent(text(field(step, "apply_index")))
    if ordinal > 4:
        raise _io("selftest_optimizer_apply_outside_selected_plan")
    var prefix = "apply0" + String(ordinal)
    var configuration = _fixture_configuration(
        repository_root, manifest, numeric_mode
    )
    var model = configuration.model_configuration()
    if (
        not configuration._optimizer
        or configuration._optimizer.value().optimizer_variant().identifier()
        != variant
    ):
        raise _io("selftest_optimizer_variant_mismatch")
    var optimizer = configuration._optimizer.value()
    var parameters = _fixture_payload(
        repository_root, manifest, prefix + "_starting_parameters"
    )
    var descriptor = _fixture_payload(
        repository_root, manifest, prefix + "_starting_optimizer_state"
    )
    var tensorpack = _fixture_payload(
        repository_root,
        manifest,
        prefix + "_starting_optimizer_state_tensorpack",
    )
    var ledger = _fixture_payload(
        repository_root, manifest, prefix + "_starting_neuron_reset_ledger"
    )
    var descriptor_value = _json_value(descriptor.bytes())
    var source_generation = digest(
        field(descriptor_value, "parameter_generation_id")
    )
    var source = _capture_optimizer_fixture_parameters(
        model, parameters, source_generation
    )
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise _io("selftest_optimizer_configuration_encoding_failed")
    var configuration_sha256 = _digest(configuration_bytes)
    var state: OptimizerStateAndLedger
    try:
        state = load_state(
            optimizer,
            model,
            configuration._execution,
            configuration_sha256,
            source,
            OptimizerStateArtifactPayloads(
                descriptor.bytes(), tensorpack.bytes(), ledger.bytes()
            ),
            UInt64(len(descriptor.bytes())),
            descriptor.reference().sha256(),
        )
    except error:
        raise optimizer_failure(error)
    return _OptimizerFixtureStart(
        prefix,
        Optional[ConfigurationRecord](configuration^),
        configuration_sha256,
        source_generation,
        Optional[_EngineParameterSource](source^),
        Optional[OptimizerStateAndLedger](state^),
        Optional[RunnerInputPayload](ledger^),
    )


def _prepare_optimizer_fixture(
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    numeric_mode: String,
) raises OperationFailure -> _PreparedOptimizerFixture:
    var admitted = _prepare_optimizer_fixture_start(
        repository_root, manifest, step, variant, numeric_mode
    )
    var prefix = admitted.prefix
    var freeze_payload = _fixture_payload(
        repository_root,
        manifest,
        prefix + "_freeze_selection",
        "freeze_selection",
    )
    var gradient_payload = _fixture_payload(
        repository_root, manifest, prefix + "_expected_gradient_snapshot"
    )
    var gradient_records: List[TensorRecord]
    try:
        gradient_records = read_tensor_pack(
            gradient_payload.bytes(),
            gradient_payload.reference().sha256(),
            ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX),
        ).records()
    except _:
        raise _io("selftest_optimizer_gradient_pack_refused")
    var input = _fixture_payload(repository_root, manifest, "logical_input")
    var target = _fixture_payload(repository_root, manifest, "logical_target")
    var next_generation = derive_update_generation(
        admitted.configuration_sha256,
        admitted.source_generation,
        admitted.state.value().update_count(),
        input.reference(),
        target.reference(),
        freeze_payload.reference(),
        admitted.state.value().initialization_event_identity_sha256(),
    )
    return _PreparedOptimizerFixture(
        prefix,
        admitted.configuration.take(),
        admitted.configuration_sha256,
        admitted.source.take(),
        admitted.state.take(),
        freeze_payload^,
        gradient_payload^,
        gradient_records^,
        input^,
        target^,
        admitted.ledger.take(),
        next_generation,
    )

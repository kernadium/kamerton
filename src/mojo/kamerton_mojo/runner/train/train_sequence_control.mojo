"""Cyclic train-sequence control admission and once-per-session pre-decoded step context."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.optimizer import OptimizerFreezeSelection
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_sequence_request import (
    MAXIMUM_SEQUENCE_SESSION_COUNT,
    parse_sequence_control_count,
)
from kamerton_mojo.runner.freeze_selection import admit_freeze_selection
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.optimizer.model_trainer import (
    loss_input_from_authority,
    model_trainer_failure,
)
from kamerton_mojo.runner.optimizer.optimizer_failure import optimizer_failure
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    admit_prepared_device_update_authority,
    hash_configuration_record,
    prepare_update_step_inputs,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _InputRoleIndex,
    _payload_bytes,
)
from kamerton_mojo.runner.train.train_request import ordinal_text
from kamerton_mojo.runner.train.training_phase_identity import (
    _phase_content_identity,
)
from kamerton_mojo.runner.types import ArtifactReference


def verify_train_session_allowance(
    *, step_count: Int, work_limit: Int
) raises OperationFailure:
    """Require exact equality between declared train step_count and OPEN work_limit."""
    if step_count != work_limit:
        raise _usage("session_train_allowance_differs")


def train_sequence_step_count(
    *,
    inputs: List[RunnerInputPayload],
    pair_count: Int,
) raises OperationFailure -> Int:
    """Decode and bound canonical train_sequence_control.step_count."""
    var bytes = _payload_bytes(inputs, "train_sequence_control")
    return parse_sequence_control_count(
        bytes,
        expected_schema="kamerton.train-sequence-control/v1",
        count_field="step_count",
        minimum=pair_count,
        maximum=MAXIMUM_SEQUENCE_SESSION_COUNT,
        refusal_prefix="train_sequence_control",
    )


@fieldwise_init
struct _PreparedTrainPair(Movable):
    """Pre-built pair authority, loss input, and provenance identities owned before READY."""

    var ordinal_spelling: String
    var input_ref: ArtifactReference
    var target_ref: ArtifactReference
    var authority: _OptimizerDeviceUpdateAuthority
    var loss_input: ModelLossInput


struct _PreparedTrainContext(Movable):
    """Pre-validated config, freeze reference, and K pair authorities owned before READY."""

    var configuration: ConfigurationRecord
    var freeze_reference: ArtifactReference
    var pairs: List[_PreparedTrainPair]

    def __init__(
        out self,
        var configuration: ConfigurationRecord,
        freeze_reference: ArtifactReference,
        var pairs: List[_PreparedTrainPair],
    ):
        self.configuration = configuration^
        self.freeze_reference = freeze_reference
        self.pairs = pairs^


@fieldwise_init
struct _TrainAuthorityTemplate(Movable):
    var configuration: ConfigurationRecord
    var workload: WorkloadConfiguration
    var configuration_sha256: String
    var source_generation: String
    var source_update_count: UInt64
    var initialization_sha256: String
    var initialization: AuthenticatedInitializationInput
    var freeze_selection: OptimizerFreezeSelection
    var freeze_identity: List[UInt8]


def _decode_train_pair(
    template: _TrainAuthorityTemplate,
    inputs: List[RunnerInputPayload],
    roles: _InputRoleIndex,
    pair_index: Int,
) raises OperationFailure -> _PreparedTrainPair:
    var spelling = ordinal_text(pair_index)
    ref input_payload = inputs[
        roles.position(inputs, "step_" + spelling + "_input")
    ]
    ref target_payload = inputs[
        roles.position(inputs, "step_" + spelling + "_target")
    ]
    var prepared = prepare_update_step_inputs(
        template.configuration,
        input_payload=input_payload,
        target_payload=target_payload,
    )
    var authority = admit_prepared_device_update_authority(
        configuration=template.configuration,
        configuration_sha256=template.configuration_sha256,
        source_generation=template.source_generation,
        source_update_count=template.source_update_count,
        initialization_sha256=template.initialization_sha256,
        initialization=template.initialization,
        prepared=prepared,
        freeze_selection=template.freeze_selection,
        freeze_identity=template.freeze_identity,
    )
    var loss_input: ModelLossInput
    try:
        loss_input = loss_input_from_authority(template.workload, authority)
    except error:
        raise model_trainer_failure(error)
    return _PreparedTrainPair(
        ordinal_spelling=spelling,
        input_ref=input_payload.reference(),
        target_ref=target_payload.reference(),
        authority=authority^,
        loss_input=loss_input^,
    )


def prepare_train_step_context(
    *,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    inputs: List[RunnerInputPayload],
    pair_count: Int,
    freeze_payload: RunnerInputPayload,
    source_generation: String,
    source_update_count: UInt64,
    initialization_sha256: String,
    initialization: AuthenticatedInitializationInput,
) raises OperationFailure -> _PreparedTrainContext:
    """Hash config, admit freeze, and build all K pair authorities and loss inputs before READY."""
    var model = configuration.model_configuration()
    var configuration_sha = hash_configuration_record(configuration)
    var freeze = admit_freeze_selection(freeze_payload, model)
    var freeze_identity = _phase_content_identity(
        freeze_payload.reference(), "freeze_selection"
    )
    var template = _TrainAuthorityTemplate(
        configuration=configuration.copy(),
        workload=workload,
        configuration_sha256=configuration_sha,
        source_generation=source_generation,
        source_update_count=source_update_count,
        initialization_sha256=initialization_sha256,
        initialization=initialization,
        freeze_selection=freeze^,
        freeze_identity=freeze_identity^,
    )
    var roles = _InputRoleIndex(inputs)
    var pairs = List[_PreparedTrainPair](capacity=pair_count)
    for pair_index in range(pair_count):
        pairs.append(_decode_train_pair(template, inputs, roles, pair_index))
    return _PreparedTrainContext(
        configuration.copy(),
        freeze_payload.reference(),
        pairs^,
    )


def rebind_train_pair_authority(
    mut pair: _PreparedTrainPair,
    *,
    source_generation: String,
    source_update_count: UInt64,
) raises OperationFailure:
    """Advance one pre-built pair authority to the next generation/count in O(1)."""
    try:
        pair.authority.rebind_source(
            source_generation=source_generation,
            source_update_count=source_update_count,
        )
    except error:
        raise optimizer_failure(error)

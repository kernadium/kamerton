"""Current closed train-step roles and exact state/selection/diagnostic configuration joins."""

from std.collections import List
from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.types import (
    ArtifactReference,
    OutputDeclaration,
    EngineRequest,
)


@fieldwise_init
struct TrainingAdmission(Movable):
    var configuration: ConfigurationRecord
    var has_diagnostic: Bool


def training_configuration(
    request: EngineRequest,
) raises OperationFailure -> ConfigurationRecord:
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_training_configuration")
    if (
        not configuration.has_optimizer_configuration()
        or not configuration.has_workload_configuration()
    ):
        raise _usage("training_requires_optimizer_and_workload")
    var loss: Bool
    try:
        loss = configuration.workload_configuration().has_loss_identity()
    except _:
        raise _usage("training_workload_required")
    if not loss:
        raise _usage("training_loss_required")
    return configuration^


def require_training_input(
    role: String, contract: String, media: String
) raises OperationFailure:
    var tensor = (
        role == "parameters"
        or role == "input"
        or role == "target"
        or role == "optimizer_state_tensorpack"
    )
    var state = role == "optimizer_state" or role == "neuron_reset_ledger"
    var lineage = role == "initialization_record"
    var leaf = (
        role == "freeze_selection"
        or role == "parameter_state_report"
        or role == "last_reset_event"
        or role == "diagnostic_capture_selection"
    )
    if not tensor and not state and not lineage and not leaf:
        raise _usage("unknown_training_input_role")
    var expected = "kamerton:tensorpack:1.0" if tensor else (
        "kamerton:optimizer_state:1.0" if state else (
            "kamerton:initialization:1.0" if lineage else "kamerton:engine_protocol:1.0"
        )
    )
    if contract != expected or media != (
        "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
    ):
        raise _usage("training_input_contract_or_media_mismatch")


def require_training_output(
    role: String, contract: String, media: String
) raises OperationFailure:
    var state = (
        role == "next_optimizer_state" or role == "next_neuron_reset_ledger"
    )
    var tensor = (
        role == "output"
        or role == "backward_output"
        or role == "gradient_snapshot"
        or role == "next_parameters"
        or role == "next_optimizer_state_tensorpack"
        or role == "diagnostic_capture"
    )
    if not state and not tensor:
        raise _usage("unknown_training_output_role")
    if contract != (
        "kamerton:optimizer_state:1.0" if state else "kamerton:tensorpack:1.0"
    ) or media != (
        "application/json" if state else "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _usage("training_output_contract_or_media_mismatch")


def _require_named_roles[
    ItemType: Movable & Deinitable,
    item_name: def(ItemType) thin -> String,
](
    items: List[ItemType],
    required_roles: List[String],
    missing_prefix: String,
) raises OperationFailure:
    for required in required_roles:
        var present = False
        for index in range(len(items)):
            present = present or item_name(items[index]) == required
        if not present:
            raise _usage(missing_prefix + required)


def _input_role_name(reference: ArtifactReference) -> String:
    return reference.name()


def _output_role_name(declaration: OutputDeclaration) -> String:
    return declaration.name()


def require_named_inputs(
    inputs: List[ArtifactReference],
    required_roles: List[String],
    missing_prefix: String,
) raises OperationFailure:
    _require_named_roles[ArtifactReference, _input_role_name](
        inputs, required_roles, missing_prefix
    )


def require_named_outputs(
    outputs: List[OutputDeclaration],
    required_roles: List[String],
    missing_prefix: String,
) raises OperationFailure:
    _require_named_roles[OutputDeclaration, _output_role_name](
        outputs, required_roles, missing_prefix
    )


def _validate_checkpoint_output_contracts(
    outputs: List[OutputDeclaration], include_reset_event: Bool
) raises OperationFailure:
    for declaration in outputs:
        if include_reset_event and declaration.name() == "neuron_reset_event":
            if (
                declaration.contract_id() != "kamerton:engine_protocol:1.0"
                or declaration.media_type() != "application/json"
            ):
                raise _usage("invalid_neuron_reset_event_output_contract")
        else:
            require_training_output(
                declaration.name(),
                declaration.contract_id(),
                declaration.media_type(),
            )


def require_training_checkpoint_outputs(
    request: EngineRequest,
    count_refusal: String,
    missing_prefix: String,
    include_reset_event: Bool = False,
) raises OperationFailure:
    """Require canonical training checkpoint outputs and contracts."""
    var outputs = request.expected_outputs()
    var expected_count = 5 if include_reset_event else 4
    if len(outputs) != expected_count:
        raise _usage(count_refusal)
    var required_roles: List[String] = [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
    ]
    if include_reset_event:
        required_roles.append("neuron_reset_event")
        require_named_outputs(outputs, required_roles, missing_prefix)
        _validate_checkpoint_output_contracts(outputs, True)
        return
    _validate_checkpoint_output_contracts(outputs, False)
    require_named_outputs(outputs, required_roles, missing_prefix)


def _require_training_input_closure(
    inputs: List[ArtifactReference],
) raises OperationFailure:
    require_named_inputs(
        inputs,
        [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
            "input",
            "target",
            "freeze_selection",
        ],
        "missing_training_input:",
    )


def _require_training_output_closure(
    outputs: List[OutputDeclaration],
) raises OperationFailure:
    require_named_outputs(
        outputs,
        [
            "output",
            "backward_output",
            "gradient_snapshot",
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
        "missing_training_output:",
    )


def admit_training_step(
    request: EngineRequest,
) raises OperationFailure -> TrainingAdmission:
    if request.verb() != "train-step":
        raise _usage("train_step_verb_required")
    var configuration = training_configuration(request)
    var inputs = request.inputs()
    var outputs = request.expected_outputs()
    _require_training_input_closure(inputs)
    _require_training_output_closure(outputs)
    var selection = False
    var capture = False
    for reference in inputs:
        require_training_input(
            reference.name(), reference.contract_id(), reference.media_type()
        )
        selection = (
            selection or reference.name() == "diagnostic_capture_selection"
        )
    for declaration in outputs:
        require_training_output(
            declaration.name(),
            declaration.contract_id(),
            declaration.media_type(),
        )
        capture = capture or declaration.name() == "diagnostic_capture"
    if selection != capture:
        raise _usage("training_diagnostic_selection_output_must_be_paired")
    return TrainingAdmission(configuration^, capture)

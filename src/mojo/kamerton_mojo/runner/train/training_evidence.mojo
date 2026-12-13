"""Closed current train-step gradient and before/after complete-state evidence."""

from std.collections import List
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.tensor_artifacts import _payload_reference
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


def training_state_input_members(
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> List[ArtifactReference]:
    """References of the four training-state inputs, in provenance order."""
    var members = List[ArtifactReference]()
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ]:
        members.append(_payload_reference(inputs, role))
    return members^


def _side(
    mut bytes: List[UInt8],
    references: List[ArtifactReference],
    generation: String,
    count: UInt64,
    next: Bool,
) raises OperationFailure:
    _append_ascii(bytes, "{")
    for role in [
        "optimizer_state",
        "optimizer_state_tensorpack",
        "parameter_generation_id",
        "parameters",
        "neuron_reset_ledger",
        "update_count",
    ]:
        if role != "optimizer_state":
            _append_ascii(bytes, ",")
        _append_json_string(bytes, role)
        _append_ascii(bytes, ":")
        if role == "parameter_generation_id":
            _append_json_string(bytes, generation)
        elif role == "update_count":
            _append_json_string(bytes, String(count))
        else:
            var found = False
            for reference in references:
                if reference.name() == ("next_" + role if next else role):
                    if found:
                        raise _usage("duplicate_training_state_evidence_member")
                    found = True
                    _append_content_identity(bytes, reference)
            if not found:
                raise _usage("missing_training_state_evidence_member")
    _append_ascii(bytes, "}")


def training_provenance(
    snapshot: Optional[RunnerJsonValue],
    source_configuration: String,
    before: List[ArtifactReference],
    after: List[ArtifactReference],
    source_generation: String,
    next_generation: String,
    source_count: UInt64,
    next_count: UInt64,
    freeze: ArtifactReference,
    steps: Optional[RunnerJsonValue] = Optional[RunnerJsonValue](),
) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"selftest":null,"snapshots":[')
    if snapshot:
        for byte in canonical(snapshot.value()):
            bytes.append(byte)
    _append_ascii(bytes, '],"source_state_configuration_sha256":')
    _append_json_string(bytes, source_configuration)
    _append_ascii(bytes, ',"train_steps":')
    if steps:
        for byte in canonical(steps.value()):
            bytes.append(byte)
    else:
        _append_ascii(bytes, "[]")
    _append_ascii(bytes, ',"update_evidence":{"after":')
    _side(bytes, after, next_generation, next_count, True)
    _append_ascii(bytes, ',"before":')
    _side(bytes, before, source_generation, source_count, False)
    _append_ascii(bytes, ',"freeze_selection_artifact_identity":')
    _append_content_identity(bytes, freeze)
    _append_ascii(bytes, "}}")
    return _json_value(bytes)

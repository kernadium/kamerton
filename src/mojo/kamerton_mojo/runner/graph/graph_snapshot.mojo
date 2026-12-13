"""Current inline graph snapshot production from explicit retained source/build and native facts."""

from std.collections import List

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _canonicalize_json_value,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_identity import _append_execution
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
    parameter_inventory,
    payload_inventory,
    require_gradient_inventory,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import ResourceBudget
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)


def _require_content(
    reference: ArtifactReference, role: String
) raises OperationFailure:
    if (
        reference.name() != role
        or reference.contract_id() != "kamerton:tensorpack:1.0"
        or reference.media_type() != "application/vnd.kamerton.tensorpack.v1"
        or not _is_lowercase_sha256(reference.sha256())
    ):
        raise _usage("graph_snapshot_content_identity_mismatch")


def _json_value(bytes: List[UInt8]) raises OperationFailure -> RunnerJsonValue:
    try:
        var parser = _JsonParser(bytes)
        return RunnerJsonValue(parser.parse())
    except _:
        raise _io("graph_snapshot_json_materialization_failed")


def _require_graph_snapshot_sources(
    request: EngineRequest,
    cache: Bool,
    original_input: ArtifactReference,
    target: Optional[ArtifactReference],
    artifact: ArtifactReference,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> Tuple[String, String]:
    var verb = request.verb()
    if (
        cache
        and verb != "forward"
        or not cache
        and verb != "backward"
        and verb != "backward-from-cache"
        and verb != "train-step"
    ):
        raise _usage("graph_snapshot_producer_verb_mismatch")
    var role = "activation_cache" if cache else "gradient_snapshot"
    _require_content(original_input, "input")
    _require_content(artifact, role)
    var declared = False
    var outputs = request.expected_outputs()
    for output in outputs:
        if output.name() == role:
            declared = (
                output.contract_id() == artifact.contract_id()
                and output.media_type() == artifact.media_type()
                and output.path() == artifact.path()
            )
    if not declared:
        raise _usage("graph_snapshot_payload_not_declared_output")
    if cache and target or not cache and not target:
        raise _usage("graph_snapshot_target_identity_mismatch")
    if target:
        _require_content(target.value(), "target")
    decisions.validate()
    return (role, verb)


@fieldwise_init
struct _GraphSnapshotConfiguration(Movable):
    var configuration: ConfigurationRecord
    var sha256: String


def _graph_snapshot_configuration(
    request: EngineRequest,
    engine: InitializedEngine,
) raises OperationFailure -> _GraphSnapshotConfiguration:
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("graph_snapshot_configuration_invalid")
    var same_model: Bool
    try:
        same_model = _model_identity(
            configuration.model_configuration()
        ) == _model_identity(engine.model_configuration())
    except _:
        raise _usage("graph_snapshot_model_identity_invalid")
    if not same_model:
        raise _usage("graph_snapshot_native_model_mismatch")
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = _canonicalize_json_value(request.configuration())
    except _:
        raise _usage("graph_snapshot_configuration_invalid")
    var configuration_sha: String
    try:
        configuration_sha = _sha256_hex(configuration_bytes)
    except _:
        raise _io("graph_snapshot_configuration_digest_failed")
    return _GraphSnapshotConfiguration(configuration^, configuration_sha)


def encode_graph_snapshot(
    request: EngineRequest,
    engine: InitializedEngine,
    cache: Bool,
    original_input: ArtifactReference,
    target: Optional[ArtifactReference],
    artifact: ArtifactReference,
    payload: List[UInt8],
    budget: ResourceBudget,
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> RunnerJsonValue:
    """Produce the exact fifteen-field activation/gradient identity, never a standalone manifest.

    Caller owns authenticated original input/target snapshots, complete actual producer/build facts,
    and consumed semantic compatibility. For cached backward the original input comes from its authenticated
    forward producer, not an invented path or regenerated graph. Native parameters are the source
    generation before any optimizer/reset transaction. This codec claims no registration or gate.
    """
    var roles = _require_graph_snapshot_sources(
        request, cache, original_input, target, artifact, decisions
    )
    var admitted = _graph_snapshot_configuration(request, engine)
    var parameters = parameter_inventory(
        admitted.configuration.model_configuration()
    )
    var records = payload_inventory(payload, artifact, budget)
    if not cache:
        require_gradient_inventory(
            admitted.configuration.model_configuration(),
            payload,
            artifact,
            budget,
        )
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"configuration_sha256":')
    _append_json_string(bytes, admitted.sha256)
    _append_ascii(bytes, ',"execution_identities":{"requested_execution":')
    _append_execution(bytes, request.requested_execution())
    _append_ascii(bytes, ',"resolved_execution":')
    _append_execution(bytes, request.requested_execution())
    _append_ascii(bytes, '},"file_format_versions":')
    _append_ascii(bytes, decisions.file_format_versions)
    _append_ascii(bytes, ',"input_artifact_identities":[')
    _append_content_identity(bytes, original_input)
    _append_ascii(
        bytes,
        '],"optimizer_state_identity":null,"parameter_fingerprint_sha256":',
    )
    _append_json_string(bytes, engine.parameter_fingerprint_sha256())
    _append_ascii(bytes, ',"parameter_generation_id":')
    _append_json_string(bytes, engine.parameter_generation_id())
    _append_ascii(bytes, ',"parameter_inventory_sha256":')
    _append_json_string(bytes, parameters.sha256())
    _append_ascii(bytes, ',"payload_inventory_identity":{"artifact":')
    _append_content_identity(bytes, artifact)
    _append_ascii(bytes, ',"records":')
    for byte in records.bytes():
        bytes.append(byte)
    _append_ascii(bytes, ',"records_sha256":')
    _append_json_string(bytes, records.sha256())
    _append_ascii(bytes, '},"prng_identity":null,"producer_identity":')
    for byte in producer.bytes():
        bytes.append(byte)
    _append_ascii(bytes, ',"protocol_versions":')
    _append_ascii(bytes, decisions.protocol_versions)
    _append_ascii(bytes, ',"snapshot_identity":{"payload_artifact_name":')
    _append_json_string(bytes, roles[0])
    _append_ascii(bytes, ',"phase":')
    _append_json_string(bytes, "forward" if cache else "backward")
    _append_ascii(bytes, ',"producer_verb":')
    _append_json_string(bytes, roles[1])
    _append_ascii(bytes, ',"type":')
    _append_json_string(
        bytes, "activation_cache_v1" if cache else "gradient_snapshot_v1"
    )
    _append_ascii(bytes, '},"spec_versions":')
    _append_ascii(bytes, decisions.spec_versions)
    _append_ascii(bytes, ',"target_artifact_identity":')
    if target:
        _append_content_identity(bytes, target.value())
    else:
        _append_ascii(bytes, "null")
    _append_ascii(bytes, "}")
    return _json_value(bytes)


def graph_snapshot_provenance(
    snapshot: RunnerJsonValue,
) raises OperationFailure -> RunnerJsonValue:
    """One graph-only snapshot with the current five-field provenance; no training/reset claims."""
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"selftest":null,"snapshots":[')
    var snapshot_bytes: List[UInt8]
    try:
        snapshot_bytes = _canonicalize_json_value(snapshot)
    except _:
        raise _io("invalid_graph_snapshot_provenance")
    for byte in snapshot_bytes:
        bytes.append(byte)
    _append_ascii(
        bytes,
        '],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null}',
    )
    return _json_value(bytes)

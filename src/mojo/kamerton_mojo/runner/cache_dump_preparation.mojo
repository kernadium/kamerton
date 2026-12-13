"""Authenticate and republish original cache bytes without graph execution or storage conversion."""

from std.collections import List
from kamerton_mojo.runner.activation_cache.activation_cache_producer_admission import (
    admit_forward_cache_producer,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.graph.graph_snapshot import graph_snapshot_provenance
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _authenticate_inputs,
    _validate_generic_request,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import _payload_bytes
from kamerton_mojo.runner.types import EngineRequest


def prepare_cache_dump_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> PreparedGraphArtifacts:
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage("invalid_cache_dump_request")
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io("invalid_cache_dump_input_snapshot")
    if request.verb() != "dump-activations":
        raise _usage("cache_dump_verb_required")
    var references = request.inputs()
    if len(references) != 2:
        raise _usage("cache_dump_requires_exact_cache_and_original_report")
    for reference in references:
        var cache = reference.name() == "activation_cache"
        if not cache and reference.name() != "activation_cache_report":
            raise _usage("unknown_cache_dump_input_role")
        if reference.contract_id() != (
            "kamerton:tensorpack:1.0" if cache else "kamerton:engine_protocol:1.0"
        ) or reference.media_type() != (
            "application/vnd.kamerton.tensorpack.v1" if cache else "application/json"
        ):
            raise _usage("cache_dump_input_contract_or_media_mismatch")
    var declarations = request.expected_outputs()
    if (
        len(declarations) != 1
        or declarations[0].name() != "activation_cache"
        or declarations[0].contract_id() != "kamerton:tensorpack:1.0"
        or declarations[0].media_type()
        != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _usage("cache_dump_requires_exact_cache_output")
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_cache_dump_configuration")
    var evidence = admit_forward_cache_producer(
        request, configuration, inputs, producer, decisions
    )
    var outputs = List[RunnerOutputPayload]()
    outputs.append(
        RunnerOutputPayload(
            declarations[0], _payload_bytes(inputs, "activation_cache")
        )
    )
    # Preserve the original numerical producer tuple and complete producer facts. The inputs link its report.
    return PreparedGraphArtifacts(
        outputs^, Optional(graph_snapshot_provenance(evidence.snapshot))
    )

"""Generic PROTOCOL-001 admission before a verb-specific engine adapter."""

from std.collections import Dict, List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.request.request_scalar_validation import (
    _is_artifact_name,
    _is_contract_id,
    _is_media_type,
    _is_nonempty_path,
    _is_request_id,
    _positive_byte_count,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
    RunnerJsonTokenKind,
)


comptime _PROTOCOL_CONTRACT_ID = "kamerton:engine_protocol:1.0"


def _route_group_one(verb: String) -> Optional[DispatchRoute]:
    if verb == "capabilities":
        return Optional[DispatchRoute](DispatchRoute.capabilities)
    if verb == "init":
        return Optional[DispatchRoute](DispatchRoute.initialize)
    if verb == "forward":
        return Optional[DispatchRoute](DispatchRoute.forward)
    if verb == "backward":
        return Optional[DispatchRoute](DispatchRoute.backward)
    if verb == "backward-from-cache":
        return Optional[DispatchRoute](DispatchRoute.backward_from_cache)
    return Optional[DispatchRoute]()


def _route_group_two(verb: String) -> Optional[DispatchRoute]:
    if verb == "apply-optimizer":
        return Optional[DispatchRoute](DispatchRoute.apply_optimizer)
    if verb == "train-step":
        return Optional[DispatchRoute](DispatchRoute.train_step)
    if verb == "train":
        return Optional[DispatchRoute](DispatchRoute.train)
    if verb == "inspect":
        return Optional[DispatchRoute](DispatchRoute.inspect)
    return Optional[DispatchRoute]()


def _route_group_three(verb: String) -> Optional[DispatchRoute]:
    if verb == "reset-neurons":
        return Optional[DispatchRoute](DispatchRoute.reset_neurons)
    if verb == "dump-activations":
        return Optional[DispatchRoute](DispatchRoute.dump_activations)
    if verb == "selftest":
        return Optional[DispatchRoute](DispatchRoute.selftest)
    return Optional[DispatchRoute]()


def _route_for_verb(verb: String) raises RunnerDispatchError -> DispatchRoute:
    var route = _route_group_one(verb)
    if not route:
        route = _route_group_two(verb)
    if not route:
        route = _route_group_three(verb)
    if route:
        return route.value()
    raise RunnerDispatchError.invalid_request


def _same_reference(left: ArtifactReference, right: ArtifactReference) -> Bool:
    return (
        left.name() == right.name()
        and left.contract_id() == right.contract_id()
        and left.media_type() == right.media_type()
        and left.path() == right.path()
        and left.byte_count() == right.byte_count()
        and left.sha256() == right.sha256()
    )


def _same_output(left: OutputDeclaration, right: OutputDeclaration) -> Bool:
    return (
        left.name() == right.name()
        and left.contract_id() == right.contract_id()
        and left.media_type() == right.media_type()
        and left.path() == right.path()
    )


def _same_execution(
    left: RequestedExecution, right: RequestedExecution
) -> Bool:
    return (
        left.route() == right.route()
        and left.master_dtype() == right.master_dtype()
        and left.compute_dtype() == right.compute_dtype()
        and left.accumulation_dtype() == right.accumulation_dtype()
        and left.storage_dtype() == right.storage_dtype()
        and left.materialization_permission()
        == right.materialization_permission()
    )


def _validate_reference(value: ArtifactReference) raises RunnerDispatchError:
    if (
        not _is_artifact_name(value.name())
        or not _is_nonempty_path(value.path())
        or not _is_lowercase_sha256(value.sha256())
        or not _is_contract_id(value.contract_id())
        or not _is_media_type(value.media_type())
    ):
        raise RunnerDispatchError.invalid_request
    _ = _positive_byte_count(value.byte_count())


def _validate_output(value: OutputDeclaration) raises RunnerDispatchError:
    if (
        not _is_artifact_name(value.name())
        or not _is_nonempty_path(value.path())
        or not _is_contract_id(value.contract_id())
        or not _is_media_type(value.media_type())
    ):
        raise RunnerDispatchError.invalid_request


def _require_unseen(
    mut names: Dict[String, Bool],
    mut paths: Dict[String, Bool],
    name: String,
    path: String,
) raises RunnerDispatchError:
    """Refuse a name or path already declared earlier in the same list."""
    if name in names or path in paths:
        raise RunnerDispatchError.invalid_request
    names[name] = True
    paths[path] = True


def _validate_unique_artifacts(
    request: EngineRequest,
) raises RunnerDispatchError:
    var input_names = Dict[String, Bool]()
    var input_paths = Dict[String, Bool]()
    for reference in request.inputs():
        _validate_reference(reference)
        _require_unseen(
            input_names, input_paths, reference.name(), reference.path()
        )
    var output_names = Dict[String, Bool]()
    var output_paths = Dict[String, Bool]()
    for declaration in request.expected_outputs():
        _validate_output(declaration)
        _require_unseen(
            output_names, output_paths, declaration.name(), declaration.path()
        )


def _is_empty_object(request: EngineRequest) -> Bool:
    var tokens = request.configuration().tokens()
    return (
        len(tokens) == 2
        and tokens[0].kind() == RunnerJsonTokenKind.object_start
        and tokens[1].kind() == RunnerJsonTokenKind.object_end
    )


def _is_configuration_object(request: EngineRequest) -> Bool:
    var tokens = request.configuration().tokens()
    return (
        len(tokens) >= 2
        and tokens[0].kind() == RunnerJsonTokenKind.object_start
    )


def _validate_generic_request(
    request: EngineRequest,
) raises RunnerDispatchError:
    if (
        request.contract_id() != _PROTOCOL_CONTRACT_ID
        or not _is_request_id(request.request_id())
        or not _is_nonempty_path(request.output_directory())
        or not _is_configuration_object(request)
        or request.allow_substitution()
    ):
        raise RunnerDispatchError.invalid_request
    var execution = request.requested_execution()
    var route = execution.route()
    if (
        route.engine_id() == ""
        or route.backend_id() == ""
        or route.provider_id() == ""
        or route.configuration_id() == ""
        or route.target_id() == ""
        or route.device_id() == ""
        or execution.master_dtype() == ""
        or execution.compute_dtype() == ""
        or execution.accumulation_dtype() == ""
        or execution.storage_dtype() == ""
        or execution.materialization_permission() != "forbid"
    ):
        raise RunnerDispatchError.invalid_request
    _validate_unique_artifacts(request)


def _validate_route_shape(
    route: DispatchRoute, request: EngineRequest
) raises RunnerDispatchError:
    var inputs = request.inputs()
    var outputs = request.expected_outputs()
    if route == DispatchRoute.selftest:
        if (
            not _is_empty_object(request)
            or len(inputs) != 0
            or len(outputs) != 0
        ):
            raise RunnerDispatchError.invalid_request
    elif route == DispatchRoute.initialize:
        if not _is_initialize_shape(request):
            raise RunnerDispatchError.invalid_request
    elif route == DispatchRoute.capabilities:
        if (
            not _is_empty_object(request)
            or len(inputs) != 0
            or len(outputs) != 1
            or outputs[0].name() != "capability_evidence"
            or outputs[0].contract_id() != _PROTOCOL_CONTRACT_ID
            or outputs[0].media_type() != "application/json"
        ):
            raise RunnerDispatchError.invalid_request


def _matches_input(
    value: ArtifactReference, name: String, contract_id: String
) -> Bool:
    return (
        value.name() == name
        and value.contract_id() == contract_id
        and value.media_type() == "application/json"
    )


def _matches_output(
    value: OutputDeclaration,
    name: String,
    contract_id: String,
    media_type: String,
) -> Bool:
    return (
        value.name() == name
        and value.contract_id() == contract_id
        and value.media_type() == media_type
    )


def _is_initialize_shape(request: EngineRequest) -> Bool:
    var inputs = request.inputs()
    var outputs = request.expected_outputs()
    if (
        _is_empty_object(request)
        or len(inputs) != 1
        or not _matches_input(
            inputs[0], "initialization_input", _PROTOCOL_CONTRACT_ID
        )
    ):
        return False
    var training: Bool
    try:
        var configuration = _admit_configuration(request)
        if configuration.has_workload_configuration():
            return False
        training = configuration.has_optimizer_configuration()
    except _:
        return False
    if len(outputs) != (5 if training else 2):
        return False
    var required: List[String] = ["initial_parameters", "initialization_record"]
    if training:
        required.append("initial_optimizer_state_tensorpack")
        required.append("initial_neuron_reset_ledger")
        required.append("initial_optimizer_state")
    for name in required:
        var found = False
        var tensor = (
            name == "initial_parameters"
            or name == "initial_optimizer_state_tensorpack"
        )
        var contract = "kamerton:tensorpack:1.0" if tensor else (
            "kamerton:initialization:1.0" if name
            == "initialization_record" else "kamerton:optimizer_state:1.0"
        )
        var media = (
            "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
        )
        for output in outputs:
            found = found or _matches_output(output, name, contract, media)
        if not found:
            return False
    return True


def _authenticate_inputs(
    request: EngineRequest, payloads: List[RunnerInputPayload]
) raises RunnerDispatchError:
    var expected = request.inputs()
    if len(payloads) != len(expected):
        raise RunnerDispatchError.input_digest_mismatch
    for index in range(len(payloads)):
        var reference = payloads[index].reference()
        if not _same_reference(reference, expected[index]):
            raise RunnerDispatchError.input_digest_mismatch
        var bytes = payloads[index].bytes()
        var count: UInt64
        try:
            count = _positive_byte_count(reference.byte_count())
        except _:
            raise RunnerDispatchError.input_digest_mismatch
        var digest: String
        try:
            digest = _sha256_hex(bytes)
        except _:
            raise RunnerDispatchError.input_digest_mismatch
        if UInt64(len(bytes)) != count or digest != reference.sha256():
            raise RunnerDispatchError.input_digest_mismatch


def _admit_dispatch_semantics(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
) raises RunnerDispatchError -> DispatchRoute:
    """Authenticate every generic input before selecting one ordinary route."""
    _validate_generic_request(request)
    var route = _route_for_verb(request.verb())
    _validate_route_shape(route, request)
    _authenticate_inputs(request, inputs)
    return route

"""Current ordinary non-golden initialization lineage, encoded in the composing runner."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
)
from kamerton_mojo.configuration.initialization_input import (
    _parameter_seed_text,
)
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.request.request_identity import _append_input
from kamerton_mojo.runner.request.request_semantics import (
    _validate_reference,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.runner.snapshot.record_version_context import (
    initialization_record_versions,
)


def _initial_versions(
    supplied: Optional[RecordConsumedVersions],
) raises RunnerDispatchError -> RecordConsumedVersions:
    var current: RecordConsumedVersions
    if supplied:
        current = supplied.value()
    else:
        try:
            current = initialization_record_versions()
        except _:
            raise RunnerDispatchError.invalid_result
    try:
        current.require_exact(current.initialization())
    except _:
        raise RunnerDispatchError.invalid_request
    return current


def _validate_initial_reference(
    value: ArtifactReference, name: String
) raises RunnerDispatchError:
    _validate_reference(value)
    if (
        value.name() != name
        or value.contract_id() != "kamerton:tensorpack:1.0"
        or value.media_type() != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise RunnerDispatchError.invalid_request
    var path = value.path()
    if path.startswith("/"):
        raise RunnerDispatchError.invalid_request
    for component in path.split("/"):
        if component == "" or component == "." or component == "..":
            raise RunnerDispatchError.invalid_request


def encode_initialization_record(
    model: ModelConfiguration,
    initialization: AuthenticatedInitializationInput,
    generation: String,
    parameters: ArtifactReference,
    initial_state: Optional[ArtifactReference],
    versions: Optional[RecordConsumedVersions] = None,
) raises RunnerDispatchError -> List[UInt8]:
    """Bind actual initialized artifacts; no generator event, ambient seed, or fallback reader."""
    var meanings = _initial_versions(versions)
    var initializer: String
    try:
        initializer = meanings.spec_identity("initialization")
    except _:
        raise RunnerDispatchError.invalid_request
    _validate_initial_reference(parameters, "initial_parameters")
    if initial_state:
        _validate_initial_reference(
            initial_state.value(), "initial_optimizer_state_tensorpack"
        )
    if not _is_lowercase_sha256(generation):
        raise RunnerDispatchError.invalid_request
    var model_sha256: String
    try:
        model_sha256 = _model_identity(model)
    except _:
        raise RunnerDispatchError.invalid_request
    var output = List[UInt8]()
    _append_ascii(
        output,
        '{"contract_id":"kamerton:initialization:1.0","file_format_versions":',
    )
    _append_ascii(output, meanings.file_format_versions)
    _append_ascii(output, ',"initial_state_tensorpack_or_null":')
    if initial_state:
        _append_input(output, initial_state.value())
    else:
        _append_ascii(output, "null")
    _append_ascii(output, ',"initializer_algorithm_id":')
    _append_json_string(output, initializer)
    _append_ascii(output, ',"model_sha256":')
    _append_json_string(output, model_sha256)
    _append_ascii(output, ',"parameter_generation_id":')
    _append_json_string(output, generation)
    _append_ascii(output, ',"parameter_seed":')
    _append_json_string(
        output, _parameter_seed_text(initialization.parameter_seed())
    )
    _append_ascii(output, ',"parameter_tensorpack":')
    _append_input(output, parameters)
    _append_ascii(output, ',"protocol_versions":')
    _append_ascii(output, meanings.protocol_versions)
    _append_ascii(output, ',"spec_versions":')
    _append_ascii(output, meanings.spec_versions)
    _append_ascii(output, "}")
    return output^

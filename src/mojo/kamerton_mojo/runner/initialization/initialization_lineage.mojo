"""Authentication-first ordinary initialization lineage, without fallback readers."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
)
from kamerton_mojo.configuration.admission import (
    _authenticate_configuration,
)
from kamerton_mojo.cryptography import _digest_matches
from kamerton_mojo.configuration.canonical_json import _CanonicalJsonCursor
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.initialization_input import (
    _parse_parameter_seed,
)
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.runner.initialization.initialization_record import (
    _initial_versions,
    _validate_initial_reference,
    encode_initialization_record,
)
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
    require_version_map,
)


struct AuthenticatedInitializationRecord(Movable):
    """Owned historical root; never substitutes initial bytes for a trained generation."""

    var _parameter_seed: UInt64
    var _parameter_tensorpack: ArtifactReference
    var _parameter_generation_id: String
    var _initial_state_tensorpack: Optional[ArtifactReference]
    var _sha256: String

    def __init__(
        out self,
        parameter_seed: UInt64,
        parameter_tensorpack: ArtifactReference,
        parameter_generation_id: String,
        initial_state_tensorpack: Optional[ArtifactReference],
        sha256: String,
    ):
        self._parameter_seed = parameter_seed
        self._parameter_tensorpack = parameter_tensorpack
        self._parameter_generation_id = parameter_generation_id
        self._initial_state_tensorpack = initial_state_tensorpack
        self._sha256 = sha256

    def parameter_seed(self) -> UInt64:
        return self._parameter_seed

    def parameter_tensorpack(self) -> ArtifactReference:
        return self._parameter_tensorpack

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def initial_state_tensorpack(self) -> Optional[ArtifactReference]:
        return self._initial_state_tensorpack

    def sha256(self) -> String:
        return self._sha256

    def require_training_lineage(self, root: String) raises ConfigurationError:
        # Model identity was authenticated at admission; current trained bytes are independent.
        if not self._initial_state_tensorpack or not _digest_matches(
            self._sha256, root
        ):
            raise ConfigurationError.authentication


def _require_string(
    mut cursor: _CanonicalJsonCursor, expected: String
) raises ConfigurationError:
    if cursor.string_value() != expected:
        raise ConfigurationError.semantic


def _reference(
    mut cursor: _CanonicalJsonCursor, role: String
) raises ConfigurationError -> ArtifactReference:
    cursor.expect('{"byte_count":')
    var count = cursor.string_value()
    cursor.expect(',"contract_id":')
    var contract = cursor.string_value()
    cursor.expect(',"media_type":')
    var media = cursor.string_value()
    cursor.expect(',"name":')
    var name = cursor.string_value()
    cursor.expect(',"path":')
    var path = cursor.string_value()
    cursor.expect(',"sha256":')
    var digest = cursor.string_value()
    cursor.expect("}")
    var result = ArtifactReference(name, contract, media, path, count, digest)
    try:
        _validate_initial_reference(result, role)
    except _:
        raise ConfigurationError.semantic
    return result


def decode_initialization_record(
    bytes: List[UInt8],
    expected_byte_count: UInt64,
    expected_sha256: String,
    model: ModelConfiguration,
    versions: Optional[RecordConsumedVersions] = None,
) raises ConfigurationError -> AuthenticatedInitializationRecord:
    """Authenticate before decoding the sole current ten-field semantic contract."""
    var snapshot = bytes.copy()
    var digest = _authenticate_configuration(
        snapshot, expected_byte_count, expected_sha256
    )
    var meanings: RecordConsumedVersions
    try:
        meanings = _initial_versions(versions)
    except _:
        raise ConfigurationError.semantic
    var cursor = _CanonicalJsonCursor(snapshot)
    cursor.expect('{"contract_id":')
    _require_string(cursor, "kamerton:initialization:1.0")
    cursor.expect(',"file_format_versions":')
    require_version_map(cursor, meanings.file_format_versions)
    cursor.expect(',"initial_state_tensorpack_or_null":')
    var state = Optional[ArtifactReference]()
    if cursor.starts_with("null"):
        cursor.expect("null")
    else:
        state = Optional[ArtifactReference](
            _reference(cursor, "initial_optimizer_state_tensorpack")
        )
    cursor.expect(',"initializer_algorithm_id":')
    _require_string(cursor, meanings.spec_identity("initialization"))
    cursor.expect(',"model_sha256":')
    var model_sha256 = cursor.string_value()
    if not _digest_matches(model_sha256, _model_identity(model)):
        raise ConfigurationError.semantic
    cursor.expect(',"parameter_generation_id":')
    var generation = cursor.string_value()
    cursor.expect(',"parameter_seed":')
    var seed = _parse_parameter_seed(cursor.string_value())
    cursor.expect(',"parameter_tensorpack":')
    var parameters = _reference(cursor, "initial_parameters")
    cursor.expect(',"protocol_versions":')
    require_version_map(cursor, meanings.protocol_versions)
    cursor.expect(',"spec_versions":')
    require_version_map(cursor, meanings.spec_versions)
    cursor.expect("}")
    if not cursor.finished():
        raise ConfigurationError.syntax
    var canonical: List[UInt8]
    try:
        canonical = encode_initialization_record(
            model,
            AuthenticatedInitializationInput(seed),
            generation,
            parameters,
            state,
            Optional(meanings),
        )
    except _:
        raise ConfigurationError.semantic
    # Re-encoding independently supplies the admitted model digest and rejects noncanonical bytes.
    if snapshot != canonical:
        raise ConfigurationError.semantic
    return AuthenticatedInitializationRecord(
        seed, parameters, generation, state, digest
    )

"""Authentication-first admission for the Mojo configuration codec."""

from std.collections import List

from kamerton_mojo.configuration.canonical_json import (
    _validate_document_contract,
)
from kamerton_mojo.configuration.configuration_parser import (
    _parse_configuration_values,
)
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.cryptography import (
    _digest_matches,
    _is_lowercase_sha256,
    _sha256_hex,
)


comptime _CONFIGURATION_CONTRACT_ID = "kamerton:configuration:1.0"


struct ParsedConfiguration(Movable):
    """Caller-independent authenticated bytes awaiting closed validation."""

    var _canonical_bytes: List[UInt8]
    var _expected_byte_count: UInt64
    var _configuration_sha256: String

    def __init__(
        out self,
        bytes: List[UInt8],
        expected_byte_count: UInt64,
        configuration_sha256: String,
    ):
        self._canonical_bytes = bytes.copy()
        self._expected_byte_count = expected_byte_count
        self._configuration_sha256 = configuration_sha256


def _configuration_sha256(
    bytes: List[UInt8],
) raises ConfigurationError -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise ConfigurationError.authentication


def _authenticate_configuration(
    bytes: List[UInt8], expected_byte_count: UInt64, expected_sha256: String
) raises ConfigurationError -> String:
    if not _is_lowercase_sha256(expected_sha256):
        raise ConfigurationError.authentication
    if UInt64(len(bytes)) != expected_byte_count:
        raise ConfigurationError.authentication
    var observed = _configuration_sha256(bytes)
    if not _digest_matches(observed, expected_sha256):
        raise ConfigurationError.authentication
    return observed^


def parse_configuration(
    bytes: List[UInt8], expected_byte_count: UInt64, expected_sha256: String
) raises ConfigurationError -> ParsedConfiguration:
    """Authenticate and parse canonical syntax before semantic materialization."""
    var snapshot = bytes.copy()
    var observed = _authenticate_configuration(
        snapshot, expected_byte_count, expected_sha256
    )
    _validate_document_contract(snapshot, _CONFIGURATION_CONTRACT_ID)
    return ParsedConfiguration(snapshot, expected_byte_count, observed)


def validate_configuration(
    parsed: ParsedConfiguration,
) raises ConfigurationError -> ConfigurationRecord:
    """Reauthenticate an opaque snapshot and materialize its closed values."""
    var bytes = parsed._canonical_bytes.copy()
    _ = _authenticate_configuration(
        bytes, parsed._expected_byte_count, parsed._configuration_sha256
    )
    _validate_document_contract(bytes, _CONFIGURATION_CONTRACT_ID)
    var configuration = _parse_configuration_values(bytes)
    var serialized = serialize_configuration(configuration)
    if serialized != bytes:
        raise ConfigurationError.syntax
    return configuration^

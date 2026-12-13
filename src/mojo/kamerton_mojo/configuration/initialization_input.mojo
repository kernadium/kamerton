"""Authentication-first decoder for the sole current ordinary initialization input."""

from std.collections import List

from kamerton_mojo.configuration.admission import _authenticate_configuration
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.records import (
    AuthenticatedInitializationInput,
)


def _parameter_seed_text(seed: UInt64) -> String:
    # PRNG-001: uint64 seed is exactly sixteen lowercase hex digits, never JSON numeric.
    var alphabet = String("0123456789abcdef")
    var result = String("0x")
    for index in range(16):
        var shift = UInt64((15 - index) * 4)
        result += alphabet[codepoint=Int((seed >> shift) & UInt64(15))]
    return result


def _parse_lowercase_hex_word(
    value: String, offset: Int, digits: Int
) raises ConfigurationError -> UInt64:
    var bytes = value.as_bytes()
    if digits < 0 or digits > 16 or len(bytes) != offset + digits:
        raise ConfigurationError.syntax
    var word = UInt64(0)
    for index in range(offset, offset + digits):
        var byte = bytes[index]
        var nibble: UInt64
        if UInt8(ord("0")) <= byte <= UInt8(ord("9")):
            nibble = UInt64(byte - UInt8(ord("0")))
        elif UInt8(ord("a")) <= byte <= UInt8(ord("f")):
            nibble = UInt64(byte - UInt8(ord("a"))) + UInt64(10)
        else:
            raise ConfigurationError.syntax
        word = (word << UInt64(4)) | nibble
    return word


def _parse_parameter_seed(value: String) raises ConfigurationError -> UInt64:
    var bytes = value.as_bytes()
    if (
        len(bytes) != 18
        or bytes[0] != UInt8(ord("0"))
        or bytes[1] != UInt8(ord("x"))
    ):
        raise ConfigurationError.syntax
    return _parse_lowercase_hex_word(value, 2, 16)


def serialize_initialization_input(
    value: AuthenticatedInitializationInput,
) -> List[UInt8]:
    var text = (
        '{"parameter_seed":"'
        + _parameter_seed_text(value.parameter_seed())
        + '"}'
    )
    var bytes = List[UInt8](capacity=text.byte_length())
    for byte in text.as_bytes():
        bytes.append(byte)
    return bytes^


def decode_initialization_input(
    bytes: List[UInt8], expected_byte_count: UInt64, expected_sha256: String
) raises ConfigurationError -> AuthenticatedInitializationInput:
    """Authenticate exact immutable bytes before parsing the closed one-field value."""
    var snapshot = bytes.copy()
    _ = _authenticate_configuration(
        snapshot, expected_byte_count, expected_sha256
    )
    # Derived: the canonical prefix + sixteen seed digits + two-byte suffix.
    var prefix = String('{"parameter_seed":"0x')
    var prefix_bytes = prefix.as_bytes()
    if len(snapshot) != len(prefix_bytes) + 18:
        raise ConfigurationError.syntax
    for index in range(len(prefix_bytes)):
        if snapshot[index] != prefix_bytes[index]:
            raise ConfigurationError.syntax
    if snapshot[len(snapshot) - 2] != UInt8(ord('"')) or snapshot[
        len(snapshot) - 1
    ] != UInt8(ord("}")):
        raise ConfigurationError.syntax
    var seed_bytes = List[UInt8]()
    seed_bytes.append(UInt8(ord("0")))
    seed_bytes.append(UInt8(ord("x")))
    for index in range(len(prefix_bytes), len(prefix_bytes) + 16):
        seed_bytes.append(snapshot[index])
    var text: String
    try:
        text = String(from_utf8=seed_bytes)
    except _:
        raise ConfigurationError.syntax
    var seed = _parse_parameter_seed(text)
    return AuthenticatedInitializationInput(seed)

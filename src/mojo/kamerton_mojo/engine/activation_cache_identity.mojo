"""Bounded activation-cache identities, independent of tensor storage."""

from kamerton_mojo.cryptography import _is_lowercase_sha256


comptime _MAXIMUM_IDENTITY_BYTES = 128


def _is_ascii_alphanumeric(character: UInt8) -> Bool:
    return (
        (character >= 48 and character <= 57)
        or (character >= 65 and character <= 90)
        or (character >= 97 and character <= 122)
    )


def _is_bounded_identity(value: String) -> Bool:
    """Apply the PROTOCOL-001 128-byte bounded ASCII identity grammar."""
    var bytes = value.as_bytes()
    if (
        len(bytes) == 0
        or len(bytes) > _MAXIMUM_IDENTITY_BYTES
        or not _is_ascii_alphanumeric(bytes[0])
    ):
        return False
    for index in range(1, len(bytes)):
        var character = bytes[index]
        if not (
            _is_ascii_alphanumeric(character)
            or character == 46
            or character == 95
            or character == 58
            or character == 45
        ):
            return False
    return True


def _is_parameter_generation_id(value: String) -> Bool:
    """Require one exact lowercase SHA-256 parameter-generation identity."""
    return _is_lowercase_sha256(value)

"""Authenticated PROTOCOL-001 ordinary-initialization input representation."""

import hashlib
import json
import re
from typing import Any, Final, Never, cast, final

import rfc8785

from .errors import InitializationInputError
from .json_fields import (
    CanonicalPayloadAuthSpec,
    authenticate_canonical_payload,
    reject_duplicate_json_keys,
)

_FIELDS: Final = frozenset({"parameter_seed"})
_PARAMETER_SEED: Final = re.compile(r"0x[0-9a-f]{16}\Z", flags=re.ASCII)
_CONSTRUCTION_TOKEN: Final = object()
_MAXIMUM_PARAMETER_SEED: Final = 0xFFFF_FFFF_FFFF_FFFF
_INITIALIZATION_INPUT_AUTH_SPEC: Final = CanonicalPayloadAuthSpec(
    role="initialization input",
    error_type=InitializationInputError,
)


def _require_seed(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAXIMUM_PARAMETER_SEED:
        raise InitializationInputError("parameter_seed must be an unsigned 64-bit integer")
    return value


def initialization_input_bytes(parameter_seed: int) -> bytes:
    """Encode one typed seed as the exact one-field canonical JSON input."""

    checked_seed = _require_seed(parameter_seed)
    return rfc8785.dumps({"parameter_seed": f"0x{checked_seed:016x}"})


def initialization_input_sha256(payload: bytes) -> str:
    """Return the byte identity of one exact initialization-input payload."""

    if type(payload) is not bytes:
        raise InitializationInputError("initialization input payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()


def _authenticate(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> None:
    authenticate_canonical_payload(
        payload,
        expected_byte_count,
        expected_sha256,
        _INITIALIZATION_INPUT_AUTH_SPEC,
    )


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    return reject_duplicate_json_keys(
        pairs,
        message_prefix="duplicate initialization input field",
        error_factory=InitializationInputError,
    )


def _decode_seed(payload: bytes) -> int:
    try:
        value = cast(
            object,
            json.loads(
                payload.decode("utf-8", errors="strict"),
                object_pairs_hook=_object_without_duplicates,
            ),
        )
    except InitializationInputError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as error:
        raise InitializationInputError("initialization input must be strict UTF-8 JSON") from error
    if type(value) is not dict or frozenset(value) != _FIELDS:
        raise InitializationInputError("initialization input fields are incomplete or unknown")
    document = cast(dict[str, object], value)
    seed_text = document["parameter_seed"]
    if type(seed_text) is not str or _PARAMETER_SEED.fullmatch(seed_text) is None:
        raise InitializationInputError(
            "parameter_seed must be 0x plus 16 lowercase hexadecimal digits"
        )
    if rfc8785.dumps(cast(Any, document)) != payload:
        raise InitializationInputError("initialization input must be canonical RFC 8785 JSON")
    return int(seed_text[2:], 16)


@final
class AuthenticatedInitializationInput:
    """Retain reauthenticated exact input bytes behind an opaque typed seed."""

    __slots__ = ("_canonical_bytes", "_expected_byte_count", "_expected_sha256")

    def __init__(
        self,
        *,
        construction_token: object,
        canonical_bytes: bytes,
        expected_byte_count: int,
        expected_sha256: str,
    ) -> None:
        if construction_token is not _CONSTRUCTION_TOKEN:
            raise InitializationInputError(
                "authenticated initialization input is constructed only by its decoder"
            )
        _authenticate(
            canonical_bytes,
            expected_byte_count=expected_byte_count,
            expected_sha256=expected_sha256,
        )
        _decode_seed(canonical_bytes)
        object.__setattr__(self, "_canonical_bytes", canonical_bytes)
        object.__setattr__(self, "_expected_byte_count", expected_byte_count)
        object.__setattr__(self, "_expected_sha256", expected_sha256)

    @property
    def parameter_seed(self) -> int:
        """Return the seed only after reauthenticating the retained input bytes."""

        try:
            payload = object.__getattribute__(self, "_canonical_bytes")
            byte_count = object.__getattribute__(self, "_expected_byte_count")
            digest = object.__getattribute__(self, "_expected_sha256")
        except AttributeError as error:
            raise InitializationInputError(
                "authenticated initialization input has incomplete forged state"
            ) from error
        _authenticate(payload, expected_byte_count=byte_count, expected_sha256=digest)
        return _decode_seed(payload)

    def __setattr__(self, _name: str, _value: object) -> Never:
        raise AttributeError("authenticated initialization input is immutable")


def decode_initialization_input(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> AuthenticatedInitializationInput:
    """Authenticate and decode one exact current initialization input."""

    _authenticate(
        payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )
    _decode_seed(payload)
    return AuthenticatedInitializationInput(
        construction_token=_CONSTRUCTION_TOKEN,
        canonical_bytes=payload,
        expected_byte_count=expected_byte_count,
        expected_sha256=expected_sha256,
    )


def _revalidate_initialization_input(value: object) -> AuthenticatedInitializationInput:
    """Return one exact input after replaying its retained authentication."""

    if type(value) is not AuthenticatedInitializationInput:
        raise InitializationInputError(
            "initialization_input must be an exact AuthenticatedInitializationInput"
        )
    _ = value.parameter_seed
    return value


__all__ = [
    "AuthenticatedInitializationInput",
    "decode_initialization_input",
    "initialization_input_bytes",
    "initialization_input_sha256",
]

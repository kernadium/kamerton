"""Independent full-output digest oracle, extended to BF16 output stores."""

import hashlib
import math
import struct

from ..errors import ConfigurationError
from ..schemas import JsonObject
from ..semantic_types import MAXIMUM_UNSIGNED_64

# derived: bounded digest streaming chunk, unrelated to measured cache capacity.
_HASH_CHUNK_BYTES = 1 << 20


def uniform_output_sha256(
    value: float, element_count: int, output_format: str, byte_order: str
) -> str:
    """Hash every independently expected output byte without allocating a full matrix."""
    if byte_order not in {"little", "big"} or output_format not in {"fp32", "bf16"}:
        raise ConfigurationError("full-output witness has an unsupported format/byte order")
    if type(element_count) is not int or not 1 <= element_count <= MAXIMUM_UNSIGNED_64:
        raise ConfigurationError("full-output witness element count is outside uint64")
    if not math.isfinite(value):
        raise ConfigurationError("full-output witness expected value must be finite")
    prefix = "<" if byte_order == "little" else ">"
    try:
        word = struct.pack(prefix + "f", value)
    except (OverflowError, struct.error) as error:
        raise ConfigurationError("expected full-output value is outside binary32") from error
    if output_format == "bf16":
        bits = struct.unpack(prefix + "I", word)[0]
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        word = struct.pack(prefix + "H", rounded)
    return _repeat_sha256(word, element_count)


def uniform_copy_sha256(byte_count: int) -> str:
    return _repeat_sha256(b"\x5a", byte_count)


def _repeat_sha256(word: bytes, count: int) -> str:
    if type(count) is not int or not 1 <= count <= MAXIMUM_UNSIGNED_64 // len(word):
        raise ConfigurationError("full-output witness byte extent is outside uint64")
    digest = hashlib.sha256()
    per_chunk = _HASH_CHUNK_BYTES // len(word)
    chunk = word * min(count, per_chunk)
    while count >= per_chunk:
        digest.update(chunk)
        count -= per_chunk
    digest.update(word * count)
    return digest.hexdigest()


def require_full_witness(document: JsonObject, expected: str, sample_count: int) -> None:
    """A sentinel/count declaration cannot replace every sample's complete output hash."""
    observed = document["observed_output_sha256"]
    if (
        not isinstance(observed, list)
        or len(observed) != sample_count
        or any(digest != expected for digest in observed)
        or document["expected_output_sha256"] != expected
        or document["validated_sample_count"] != sample_count
    ):
        raise ConfigurationError("every measured sample requires its exact full-output SHA-256")

"""Backend-free construction and upload integrity of the exact dynamic8 words.

The unsigned map has a positive code zero, unlike the bitsandbytes map.
Host codecs and MAX device upload consume this one family representation.
"""

from std.collections import Array, List
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)


comptime _Q8_CODEBOOK_ENTRY_COUNT = 256


def _q8_payload[bits: Array[UInt32, _Q8_CODEBOOK_ENTRY_COUNT]]() -> List[UInt8]:
    # contract: OPT-STATE-001 requires a positive finite unsigned table.
    comptime for code in range(_Q8_CODEBOOK_ENTRY_COUNT):
        comptime assert _UNSIGNED_Q8_CODEBOOK_BITS[code] > UInt32(
            0
        ) and _UNSIGNED_Q8_CODEBOOK_BITS[code] < UInt32(
            0x7F800000
        ), "unsigned_q8_table_entry_must_be_positive_finite"
    var words: Array[UInt32, _Q8_CODEBOOK_ENTRY_COUNT] = materialize[bits]()
    var payload = List[UInt8](capacity=4 * _Q8_CODEBOOK_ENTRY_COUNT)
    for word in words:
        payload.append(UInt8(word))
        payload.append(UInt8(word >> UInt32(8)))
        payload.append(UInt8(word >> UInt32(16)))
        payload.append(UInt8(word >> UInt32(24)))
    return payload^


@fieldwise_init
struct _Q8CodebookUploadRequest(Movable):
    """Exact raw upload bytes/digests; no optimizer policy or runtime object."""

    var signed: List[UInt8]
    var unsigned: List[UInt8]
    var signed_sha256: String
    var unsigned_sha256: String


def _q8_codebook_upload_request() raises -> _Q8CodebookUploadRequest:
    # Hash this invocation's actual upload, not another repository file.
    var signed = _q8_payload[_SIGNED_Q8_CODEBOOK_BITS]()
    var unsigned = _q8_payload[_UNSIGNED_Q8_CODEBOOK_BITS]()
    var signed_sha256 = _sha256_hex(signed)
    var unsigned_sha256 = _sha256_hex(unsigned)
    return _Q8CodebookUploadRequest(
        signed^,
        unsigned^,
        signed_sha256,
        unsigned_sha256,
    )

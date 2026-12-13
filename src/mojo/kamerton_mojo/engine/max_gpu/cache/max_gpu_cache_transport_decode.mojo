"""Pure decoding of owned native cache handles; no device initialization.

The same decoder serves actual capture and host-only transport fixtures. It
retains partial API observations without completing missing cache metadata.
"""

from std.ffi import external_call
from std.memory import Pointer
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
    MaxGpuCacheRecord,
)


# Process-local opaque C allocation; never dereferenced or serialized by Mojo.
comptime MaxCacheTransportHandle = Pointer[UInt8, MutAnyOrigin]


def _cache_word(
    handle: MaxCacheTransportHandle, field: UInt32, index: UInt32
) raises -> UInt32:
    var value = external_call["kamerton_mojo_max_cache_word", Int64](
        handle, field, index
    )
    if value < 0 or UInt64(value) > UInt64(UInt32.MAX):
        raise Error(
            "max_cache_word_invalid:" + String(field) + ":" + String(value)
        )
    return UInt32(value)


def _cache_bytes(
    handle: MaxCacheTransportHandle, field: UInt32, index: UInt32
) raises -> List[UInt8]:
    var bytes = List[UInt8]()
    bytes.resize(4096, UInt8(0))
    var count = external_call["kamerton_mojo_max_cache_bytes", Int64](
        field, handle, index, bytes.unsafe_ptr(), UInt64(len(bytes))
    )
    if (
        count < 0
        or (count == 0 and field != 3 and field != 4)
        or UInt64(count) > UInt64(len(bytes))
    ):
        raise Error(
            "max_cache_text_invalid:" + String(field) + ":" + String(count)
        )
    bytes.resize(Int(count), UInt8(0))
    return bytes^


def _cache_text(
    handle: MaxCacheTransportHandle, field: UInt32, index: UInt32
) raises -> String:
    var bytes = _cache_bytes(handle, field, index)
    try:
        return String(from_utf8=bytes)
    except error:
        raise Error(
            "max_cache_text_encoding:"
            + String(field)
            + ":"
            + String(index)
            + ":"
            + String(error)
        )


def _cache_optional_word(
    handle: MaxCacheTransportHandle, field: UInt32, index: UInt32
) raises -> Optional[UInt32]:
    var value = external_call["kamerton_mojo_max_cache_word", Int64](
        handle, field, index
    )
    if value == -1:
        return Optional[UInt32]()
    if value < 0 or UInt64(value) > UInt64(UInt32.MAX):
        raise Error(
            "max_cache_optional_word_invalid:"
            + String(field)
            + ":"
            + String(value)
        )
    return Optional(UInt32(value))


def _cache_present_text(
    handle: MaxCacheTransportHandle, field: UInt32, flags: UInt32, mask: UInt32
) raises -> Optional[String]:
    if (flags & mask) == 0:
        return Optional[String]()
    return Optional(_cache_text(handle, field, 0))


def capture_max_cache_records(
    handle: MaxCacheTransportHandle, ordinal: Int64
) raises -> MaxGpuCacheQueryFacts:
    var flags = _cache_word(handle, 10, 0)
    var stage = _cache_text(handle, 4, 0)
    var failure = Optional[String]()
    if stage.byte_length() != 0:
        failure = Optional(stage)
    elif _cache_word(handle, 2, 0) != 1:
        raise Error("max_cache_query_owner_ambiguous")
    var records = List[MaxGpuCacheRecord]()
    var count = _cache_word(handle, 3, 0)
    var budget = _cache_word(handle, 14, 0)
    var record_size = _cache_word(handle, 15, 0)
    if record_size == 0 or count > budget // record_size:
        raise Error("max_cache_transport_storage_budget_invalid")
    for index in range(Int(count)):
        records.append(
            MaxGpuCacheRecord(
                _cache_bytes(handle, 3, UInt32(index)),
                _cache_word(handle, 4, UInt32(index)),
                _cache_word(handle, 5, UInt32(index)),
                _cache_word(handle, 6, UInt32(index)),
                _cache_word(handle, 7, UInt32(index)),
                _cache_word(handle, 12, UInt32(index)),
                _cache_optional_word(handle, 13, UInt32(index)),
            )
        )
    var selected_ordinal = Optional[Int64]()
    var domain = Optional[UInt32]()
    var bdf = Optional[UInt32]()
    var line = Optional[UInt32]()
    var line_status = Optional[UInt32]()
    if (flags & 16) != 0:
        selected_ordinal = Optional(ordinal)
    if (flags & 8) != 0:
        domain = Optional(_cache_word(handle, 0, 0))
        bdf = Optional(_cache_word(handle, 1, 0))
    if (flags & 64) != 0:
        line_status = Optional(_cache_word(handle, 9, 0))
        if line_status.value() == 0:
            line = Optional(_cache_word(handle, 8, 0))
    return MaxGpuCacheQueryFacts(
        selected_ordinal,
        _cache_present_text(handle, 0, flags, 4),
        domain,
        bdf,
        _cache_present_text(handle, 1, flags, 1),
        _cache_present_text(handle, 2, flags, 2),
        line,
        line_status,
        records^,
        failure,
        _cache_optional_word(handle, 11, 0),
    )

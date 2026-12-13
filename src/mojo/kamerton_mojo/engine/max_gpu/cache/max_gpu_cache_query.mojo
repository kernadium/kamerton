"""Retained MAX owner to unique full-PCI HIP/HSA cache query transport.

Only raw cache metadata is returned. No per-level line size, physical instance
count or sharing scope is inferred from the aggregate or agent's cacheline.
"""

from max.gpu.host import DeviceContext
from std.ffi import external_call
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
    unavailable_max_cache_query,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_transport_decode import (
    MaxCacheTransportHandle,
    capture_max_cache_records,
)


def query_max_cache_metadata(context: DeviceContext) -> MaxGpuCacheQueryFacts:
    var unknown = unavailable_max_cache_query()
    var handle = Optional[MaxCacheTransportHandle]()
    try:
        if context.api() != "hip" or context.id() != 0:
            return unknown^
        var ordinal = context.id()
        handle = external_call[
            "kamerton_mojo_max_cache_capture",
            Optional[MaxCacheTransportHandle],
        ](Int32(ordinal))
        if not handle:
            return unknown^
        var facts = capture_max_cache_records(handle.value(), ordinal)
        external_call["kamerton_mojo_max_cache_release", NoneType](
            handle.value()
        )
        handle = None
        if not facts.valid():
            raise Error("max_cache_decoded_facts_invalid")
        if context.api() != "hip" or context.id() != ordinal:
            raise Error("max_cache_max_owner_changed")
        return facts^
    except error:
        if handle:
            external_call["kamerton_mojo_max_cache_release", NoneType](
                handle.value()
            )
        unknown.failure_stage = Optional("mojo_cache_query:" + String(error))
        return unknown^

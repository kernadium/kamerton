"""Actual retained MAX owner queries without new numerical kernels.

Typed buffer round trips observe BF16/FP32 storage presence. Library route
observations execute the existing same-owner projection. FP16 remains outside
the required answers; negatives still need actual compiled closure proof.
Native matrix is route-relative non-use, never a hardware absence assertion.
"""

from max.gpu.host import DeviceAttribute, DeviceContext
from std.ffi import external_call
from std.memory import bitcast
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
    MaxGpuCapabilityQueryError,
    MaxGpuPredicateObservation,
    classify_max_storage_roundtrip,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    MaxGpuTopologyObservation,
    unavailable_max_gpu_topology,
    validate_max_gpu_topology,
)
from kamerton_mojo.engine.max_gpu.max_gpu_library_query import (
    query_max_library_route,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_query import (
    query_max_cache_metadata,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_topology import (
    bind_max_cache_topology_non_exposure,
)


@fieldwise_init
struct MaxGpuSelectedCapabilityQuery(Movable):
    var facts: MaxGpuCapabilityAssessment
    var topology: List[MaxGpuTopologyObservation]


def apply_default_max_gpu_memory_manager_policy() raises:
    """Disable MAX AsyncRT upfront GTT reservation unless caller overrides it."""
    if (
        external_call[
            "kamerton_mojo_max_gpu_apply_default_memory_policy", Int32
        ]()
        != 0
    ):
        raise Error("max_gpu_memory_policy_unavailable")


def open_max_gpu_device_context() raises -> DeviceContext:
    """Open the default MAX GPU DeviceContext with the user-overridable cap."""
    apply_default_max_gpu_memory_manager_policy()
    return DeviceContext()


def open_max_gpu_device_context(
    *, device_id: Int, api: String
) raises -> DeviceContext:
    """Open one selected MAX GPU DeviceContext with the user-overridable cap."""
    apply_default_max_gpu_memory_manager_policy()
    return DeviceContext(device_id=device_id, api=api)


def _query_max_topology(
    context: DeviceContext,
    cache_query: MaxGpuCacheQueryFacts,
) raises MaxGpuCapabilityQueryError -> List[MaxGpuTopologyObservation]:
    var facts = unavailable_max_gpu_topology()
    var attributes: List[DeviceAttribute] = [
        DeviceAttribute.MULTIPROCESSOR_COUNT,
        DeviceAttribute.WARP_SIZE,
        DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK,
    ]
    var queries: List[String] = [
        "max_device_attribute_multiprocessor_count_v1",
        "max_device_attribute_warp_size_v1",
        "max_device_attribute_max_shared_memory_per_block_v1",
    ]
    var scopes: List[String] = [
        "selected_device",
        "hardware_wave",
        "per_thread_block_maximum",
    ]
    for index in range(3):
        facts[index].query_identifier = queries[index]
        facts[index].observation_scope = scopes[index]
        try:
            var value = context.get_attribute(attributes[index])
            if value > 0:
                facts[index].scalar = Optional(UInt64(value))
        except _:
            # Failure/zero is unknown, not an executed non-exposure verdict.
            pass
    bind_max_cache_topology_non_exposure(cache_query, facts)
    validate_max_gpu_topology(facts, False)
    return facts^


def _query_max_storage_presence[
    dtype: DType, one_bits: UInt32
](
    context: DeviceContext,
    identifier: String,
) raises MaxGpuCapabilityQueryError -> MaxGpuPredicateObservation:
    var observed_words: List[UInt32]
    try:
        var source = context.enqueue_create_host_buffer[dtype](3)
        var device = context.enqueue_create_buffer[dtype](3)
        var observed = context.enqueue_create_host_buffer[dtype](3)
        context.synchronize()
        comptime if dtype == DType.float32:
            source[0] = bitcast[dtype](UInt32(0))
            source[1] = bitcast[dtype](one_bits)
            source[2] = bitcast[dtype](UInt32(0x80000000))
        else:
            source[0] = bitcast[dtype](UInt16(0))
            source[1] = bitcast[dtype](UInt16(one_bits))
            source[2] = bitcast[dtype](UInt16(0x8000))
        context.enqueue_copy(dst_buf=device, src_buf=source)
        context.enqueue_copy(dst_buf=observed, src_buf=device)
        context.synchronize()
        observed_words = List[UInt32]()
        for index in range(3):
            comptime if dtype == DType.float32:
                observed_words.append(
                    UInt32(bitcast[DType.uint32](observed[index]))
                )
            else:
                observed_words.append(
                    UInt32(bitcast[DType.uint16](observed[index]))
                )
    except _:
        # Allocation/runtime failures do not prove the dtype is absent.
        return MaxGpuPredicateObservation(
            identifier,
            "type_present",
            MaxGpuCapabilityDisposition.unknown,
            "max_device_buffer_raw_roundtrip_v1",
            "max_typed_storage_query_unavailable",
        )
    # Only runtime Error belongs to the catch above. The completed-copy
    # classifier's typed invalid-observation error propagates to the query owner.
    # Mismatch is still evidenced false with exact expected/observed raw words.
    return classify_max_storage_roundtrip(identifier, observed_words)


def _query_max_native_matrix(dtype: String) -> MaxGpuPredicateObservation:
    # is_compatible(), default_device_info, architecture and context existence
    # do not report native matrix capability for this selected device/dtype.
    return MaxGpuPredicateObservation(
        dtype,
        "native_matrix_core_on_this_device",
        MaxGpuCapabilityDisposition.unknown,
        "max_native_matrix_query_v1",
        "max_runtime_native_matrix_query_unavailable",
    )


def _require_max_capability_owner(
    context: DeviceContext,
    ordinal: Int,
    api: String,
) raises MaxGpuCapabilityQueryError -> String:
    var observed_api: String
    var observed_ordinal: Int64
    var name: String
    try:
        observed_api = context.api()
        observed_ordinal = context.id()
        name = context.name()
    except _:
        raise MaxGpuCapabilityQueryError.selected_owner_unavailable
    if (
        ordinal < 0
        or api != "hip"
        or observed_api != api
        or observed_ordinal != Int64(ordinal)
        or name.byte_length() == 0
    ):
        raise MaxGpuCapabilityQueryError.selected_owner_unavailable
    return name


@fieldwise_init
struct MaxGpuCapabilityProvider(ImplicitlyCopyable):
    """Engine-owned selected-owner binding; caller authenticates process mapping."""

    var native_ordinal: Int
    var native_api: String

    def query_selected_device(
        self,
    ) raises MaxGpuCapabilityQueryError -> MaxGpuSelectedCapabilityQuery:
        # Capabilities requests have no graph/parameter input. Open this exact
        # selected owner independently, not a dummy numerical graph or label.
        if self.native_ordinal < 0 or self.native_api != "hip":
            raise MaxGpuCapabilityQueryError.selected_owner_unavailable
        var context: DeviceContext
        try:
            context = open_max_gpu_device_context(
                device_id=self.native_ordinal, api=self.native_api
            )
        except _:
            raise MaxGpuCapabilityQueryError.selected_owner_unavailable
        var facts = self.query(context)
        var topology = _query_max_topology(context, facts.cache_query)
        if (
            _require_max_capability_owner(
                context, self.native_ordinal, self.native_api
            )
            != facts.name
        ):
            raise MaxGpuCapabilityQueryError.selected_owner_unavailable
        return MaxGpuSelectedCapabilityQuery(facts^, topology^)

    def query(
        self, context: DeviceContext
    ) raises MaxGpuCapabilityQueryError -> MaxGpuCapabilityAssessment:
        var name = _require_max_capability_owner(
            context, self.native_ordinal, self.native_api
        )
        var version = Optional[Int]()
        try:
            var observed = context.get_api_version()
            if observed > 0:
                version = Optional(observed)
        except _:
            pass
        var predicates = List[MaxGpuPredicateObservation]()
        predicates.append(
            _query_max_storage_presence[DType.bfloat16, UInt32(0x3F80)](
                context, "bf16"
            )
        )
        predicates.append(query_max_library_route(context, "bf16"))
        predicates.append(_query_max_native_matrix("bf16"))
        # Preserve private typed slots without executing any required
        # FP16 probe. Public answers/evidence project only BF16 and FP32.
        for kind in [
            "type_present",
            "library_accelerated",
            "native_matrix_core_on_this_device",
        ]:
            predicates.append(
                MaxGpuPredicateObservation(
                    "fp16",
                    kind,
                    MaxGpuCapabilityDisposition.unknown,
                    "fp16_outside_required_capability_denominator",
                    "fp16_outside_required_capability_denominator",
                )
            )
        predicates.append(
            _query_max_storage_presence[DType.float32, UInt32(0x3F800000)](
                context, "fp32"
            )
        )
        predicates.append(query_max_library_route(context, "fp32"))
        predicates.append(_query_max_native_matrix("fp32"))
        var cache_query = query_max_cache_metadata(context)
        if (
            _require_max_capability_owner(
                context, self.native_ordinal, self.native_api
            )
            != name
        ):
            raise MaxGpuCapabilityQueryError.selected_owner_unavailable
        var assessment = MaxGpuCapabilityAssessment(
            self.native_api,
            Int64(self.native_ordinal),
            name,
            version,
            predicates^,
            cache_query^,
        )
        assessment.validate()
        return assessment^

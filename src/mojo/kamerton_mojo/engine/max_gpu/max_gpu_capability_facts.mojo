"""Engine-owned independent MAX query outcomes; unknown is never false.

These private facts have no protocol/catalog identity and advertise no route.
Storage presence does not establish arithmetic, library or matrix support.
"""

from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
)


@fieldwise_init
struct MaxGpuCapabilityQueryError(Equatable, ImplicitlyCopyable):
    var _variant: UInt8

    comptime selected_owner_unavailable = Self(_variant=1)
    comptime invalid_observation = Self(_variant=2)
    comptime observation_unavailable = Self(_variant=3)

    def identifier(self) -> String:
        if self == Self.selected_owner_unavailable:
            return "max_capability_selected_owner_unavailable"
        if self == Self.invalid_observation:
            return "max_capability_invalid_observation"
        return "max_capability_observation_unavailable"


@fieldwise_init
struct MaxGpuCapabilityDisposition(Equatable, ImplicitlyCopyable):
    """Supported/unsupported are observed values; unknown has no boolean."""

    var _variant: UInt8

    comptime supported = Self(_variant=1)
    comptime unsupported = Self(_variant=2)
    comptime unknown = Self(_variant=3)

    def value(self) raises MaxGpuCapabilityQueryError -> Bool:
        if self == Self.supported:
            return True
        if self == Self.unsupported:
            return False
        if self == Self.unknown:
            raise MaxGpuCapabilityQueryError.observation_unavailable
        raise MaxGpuCapabilityQueryError.invalid_observation


@fieldwise_init
struct MaxGpuPredicateObservation(ImplicitlyCopyable):
    """One exact dtype/kind query, without an inferred aggregate verdict."""

    var dtype: String
    var predicate_kind: String
    var disposition: MaxGpuCapabilityDisposition
    var query_identifier: String
    var detail_identifier: String

    def validate(self) raises MaxGpuCapabilityQueryError:
        if (
            self.dtype != "bf16"
            and self.dtype != "fp16"
            and self.dtype != "fp32"
            or self.predicate_kind != "type_present"
            and self.predicate_kind != "library_accelerated"
            and self.predicate_kind != "native_matrix_core_on_this_device"
            or self.query_identifier.byte_length() == 0
            or self.detail_identifier.byte_length() == 0
            or self.disposition != MaxGpuCapabilityDisposition.supported
            and self.disposition != MaxGpuCapabilityDisposition.unsupported
            and self.disposition != MaxGpuCapabilityDisposition.unknown
        ):
            raise MaxGpuCapabilityQueryError.invalid_observation


def classify_max_storage_roundtrip(
    dtype: String, observed: List[UInt32]
) raises MaxGpuCapabilityQueryError -> MaxGpuPredicateObservation:
    """Classify completed raw copies; callers still owe actual owner/evidence binding."""
    if dtype != "bf16" and dtype != "fp32" or len(observed) != 3:
        raise MaxGpuCapabilityQueryError.invalid_observation
    # Raw +0, +1 and -0 words: no floating comparison can erase a sign bit.
    var expected: List[UInt32] = [0, 0x3F800000, 0x80000000]
    if dtype == "bf16":
        expected = [0, 0x3F80, 0x8000]
        for word in observed:
            if word > 0xFFFF:
                raise MaxGpuCapabilityQueryError.invalid_observation
    var exact = True
    var expected_words = String("")
    var observed_words = String("")
    for index in range(3):
        exact = exact and expected[index] == observed[index]
        if index != 0:
            expected_words += ","
            observed_words += ","
        expected_words += String(expected[index])
        observed_words += String(observed[index])
    var disposition = (
        MaxGpuCapabilityDisposition.supported if exact else MaxGpuCapabilityDisposition.unsupported
    )
    var outcome = String("verified") if exact else String("mismatch")
    return MaxGpuPredicateObservation(
        dtype,
        "type_present",
        disposition,
        "max_device_buffer_raw_roundtrip_v1",
        "max_typed_storage_raw_roundtrip_"
        + outcome
        + ":expected="
        + expected_words
        + ":observed="
        + observed_words,
    )


@fieldwise_init
struct MaxGpuCapabilityAssessment(Movable):
    """Facts observed on the retained owner, not a complete wire snapshot."""

    var api: String
    var ordinal: Int64
    var name: String
    var api_version: Optional[Int]
    var predicates: List[MaxGpuPredicateObservation]
    var cache_query: MaxGpuCacheQueryFacts

    def copy(self) -> Self:
        return Self(
            self.api,
            self.ordinal,
            self.name,
            self.api_version,
            self.predicates.copy(),
            self.cache_query.copy(),
        )

    def validate(self) raises MaxGpuCapabilityQueryError:
        if (
            self.api != "hip"
            or self.ordinal < 0
            or self.name.byte_length() == 0
        ):
            raise MaxGpuCapabilityQueryError.selected_owner_unavailable
        if self.api_version and self.api_version.value() <= 0:
            raise MaxGpuCapabilityQueryError.invalid_observation
        if not self.cache_query.valid() or (
            self.cache_query.observed()
            and self.cache_query.native_ordinal.value() != self.ordinal
        ):
            raise MaxGpuCapabilityQueryError.invalid_observation
        if len(self.predicates) != 9:
            raise MaxGpuCapabilityQueryError.invalid_observation
        var dtypes: List[String] = ["bf16", "fp16", "fp32"]
        var kinds: List[String] = [
            "type_present",
            "library_accelerated",
            "native_matrix_core_on_this_device",
        ]
        for dtype_index in range(3):
            for kind_index in range(3):
                ref observation = self.predicates[dtype_index * 3 + kind_index]
                observation.validate()
                if (
                    observation.dtype != dtypes[dtype_index]
                    or observation.predicate_kind != kinds[kind_index]
                ):
                    raise MaxGpuCapabilityQueryError.invalid_observation

    def require_complete(self) raises MaxGpuCapabilityQueryError:
        """No public boolean projection may silently fill unknown entries."""
        self.validate()
        for index in range(len(self.predicates)):
            _ = self.predicates[index].disposition.value()

"""Selected-owner topology observations; unavailable never means not_exposed.

These engine facts carry no protocol evidence reference or registration. The
six cache values need independent complete observations, including capacity
instance count and sharing scope; a model table cannot fill them.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityQueryError,
)


@fieldwise_init
struct MaxGpuTopologyObservation(ImplicitlyCopyable):
    var slot_identifier: String
    var query_identifier: String
    var scalar: Optional[UInt64]
    var bytes_per_instance: Optional[UInt64]
    var instance_count: Optional[UInt64]
    var sharing_scope_id: Optional[String]
    var non_exposure_reason: Optional[String]
    var observation_scope: String

    def validate(self) raises MaxGpuCapabilityQueryError:
        if (
            self.query_identifier.byte_length() == 0
            or self.observation_scope.byte_length() == 0
        ):
            raise MaxGpuCapabilityQueryError.invalid_observation
        var capacity = self.slot_identifier.endswith(".capacity")
        var component_count = (
            Int(Bool(self.bytes_per_instance))
            + Int(Bool(self.instance_count))
            + Int(Bool(self.sharing_scope_id))
        )
        if component_count != 0 and (not capacity or component_count != 3):
            raise MaxGpuCapabilityQueryError.invalid_observation
        if self.scalar and (capacity or self.scalar.value() == 0):
            raise MaxGpuCapabilityQueryError.invalid_observation
        if component_count == 3 and (
            self.bytes_per_instance.value() == 0
            or self.instance_count.value() == 0
            or self.sharing_scope_id.value().byte_length() == 0
        ):
            raise MaxGpuCapabilityQueryError.invalid_observation
        if self.non_exposure_reason and (
            self.non_exposure_reason.value().byte_length() == 0
            or self.scalar
            or component_count != 0
        ):
            raise MaxGpuCapabilityQueryError.invalid_observation

    def require_complete(self) raises MaxGpuCapabilityQueryError:
        self.validate()
        if (
            not self.scalar
            and not self.bytes_per_instance
            and not self.non_exposure_reason
        ):
            raise MaxGpuCapabilityQueryError.observation_unavailable


def max_gpu_topology_slot_ids() -> List[String]:
    return [
        "compute_unit_count",
        "wave_width",
        "shared_memory_size",
        "cache_hierarchy.l1.capacity",
        "cache_hierarchy.l1.line_size",
        "cache_hierarchy.l2.capacity",
        "cache_hierarchy.l2.line_size",
        "cache_hierarchy.llc.capacity",
        "cache_hierarchy.llc.line_size",
    ]


def unavailable_max_gpu_topology() -> List[MaxGpuTopologyObservation]:
    var observations = List[MaxGpuTopologyObservation]()
    for identifier in max_gpu_topology_slot_ids():
        observations.append(
            MaxGpuTopologyObservation(
                identifier,
                "max_topology_observation_unavailable_v1",
                Optional[UInt64](),
                Optional[UInt64](),
                Optional[UInt64](),
                Optional[String](),
                Optional[String](),
                "unobserved",
            )
        )
    return observations^


def validate_max_gpu_topology(
    observations: List[MaxGpuTopologyObservation], complete: Bool
) raises MaxGpuCapabilityQueryError:
    var identifiers = max_gpu_topology_slot_ids()
    if len(observations) != len(identifiers):
        raise MaxGpuCapabilityQueryError.invalid_observation
    for index in range(len(identifiers)):
        if observations[index].slot_identifier != identifiers[index]:
            raise MaxGpuCapabilityQueryError.invalid_observation
        observations[index].validate()
        if complete:
            observations[index].require_complete()

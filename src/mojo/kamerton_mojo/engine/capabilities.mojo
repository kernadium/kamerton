"""Engine-owned capability facts without runner or protocol representation."""

from std.collections import List

from kamerton_mojo.data_type import DataTypeError, ElementDataType
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)


struct DataTypeCapability(ImplicitlyCopyable):
    """One independently evaluated numerical storage capability."""

    var _data_type: ElementDataType
    var _type_present: Bool
    var _library_accelerated: Bool
    var _native_matrix_core_on_this_device: Bool

    def __init__(
        out self,
        data_type: ElementDataType,
        type_present: Bool,
        library_accelerated: Bool,
        native_matrix_core_on_this_device: Bool,
    ):
        self._data_type = data_type
        self._type_present = type_present
        self._library_accelerated = library_accelerated
        self._native_matrix_core_on_this_device = (
            native_matrix_core_on_this_device
        )

    def data_type(self) -> ElementDataType:
        return self._data_type

    def type_present(self) -> Bool:
        return self._type_present

    def library_accelerated(self) -> Bool:
        return self._library_accelerated

    def native_matrix_core_on_this_device(self) -> Bool:
        return self._native_matrix_core_on_this_device


struct CapabilitySnapshot(Movable):
    """Immutable facts proved by the current Mojo CPU mechanism."""

    var _strict_scalar_semantics_supported: Bool
    var _strict_scalar_provider_identity: String
    var _data_type_capabilities: List[DataTypeCapability]
    var _runtime_topology_exposed: Bool
    var _vector_instruction_route_present: Bool
    var _software_managed_shared_memory_route_present: Bool

    def __init__(
        out self,
        strict_scalar_semantics_supported: Bool,
        strict_scalar_provider_identity: String,
        var data_type_capabilities: List[DataTypeCapability],
    ):
        self._strict_scalar_semantics_supported = (
            strict_scalar_semantics_supported
        )
        self._strict_scalar_provider_identity = strict_scalar_provider_identity
        self._data_type_capabilities = data_type_capabilities^
        self._runtime_topology_exposed = False
        self._vector_instruction_route_present = False
        self._software_managed_shared_memory_route_present = False

    def strict_scalar_semantics_supported(self) -> Bool:
        return self._strict_scalar_semantics_supported

    def strict_scalar_provider_identity(self) -> String:
        return self._strict_scalar_provider_identity

    def data_type_capabilities(self) -> List[DataTypeCapability]:
        return self._data_type_capabilities.copy()

    def runtime_topology_exposed(self) -> Bool:
        return self._runtime_topology_exposed

    def vector_instruction_route_present(self) -> Bool:
        return self._vector_instruction_route_present

    def software_managed_shared_memory_route_present(self) -> Bool:
        return self._software_managed_shared_memory_route_present

    def cpu_training_state_residency_implemented(self) -> Bool:
        """The CPU AdamW32/hybrid train owner adopts live typed state between steps.

        This is a source implementation property, not route registration or a public
        capabilities row. The runner still refuses capabilities without a governed roster.
        FP32/BF16 storage share that owner; no GPU residency or registered route
        is inferred from this CPU source property.
        """
        return True

    def cpu_resident_forward_sequence_implemented(self) -> Bool:
        """Ordinary prediction owns resident weights across successive RUNs.

        This is an implementation property, not a performance, selftest or
        registered hardware-capability assessment.
        """
        return True


def query_capabilities() raises DataTypeError -> CapabilitySnapshot:
    """Report only predicates proved by the current Mojo CPU mechanism."""

    var strict_supported: Bool
    var provider_identity = ""
    try:
        var provider = _StrictNormalMath()
        strict_supported = True
        provider_identity = provider.identity()
    except _:
        strict_supported = False
    var data_type_capabilities: List[DataTypeCapability] = [
        DataTypeCapability(
            ElementDataType.from_identifier("bf16"), True, False, False
        ),
        DataTypeCapability(
            ElementDataType.from_identifier("fp16"), True, False, False
        ),
        DataTypeCapability(
            ElementDataType.from_identifier("fp32"), True, False, False
        ),
    ]
    return CapabilitySnapshot(
        strict_supported, provider_identity, data_type_capabilities^
    )

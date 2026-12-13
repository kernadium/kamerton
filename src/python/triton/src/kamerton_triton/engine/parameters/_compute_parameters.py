"""Graph-owned compute views bound to one authenticated fp32 master registry."""

from dataclasses import dataclass, field
from types import MappingProxyType

from kamerton_triton import kernels
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.kernels._nonfinite import NonfinitePhase

from .._owned_tensor import EngineDeviceOperations
from .parameter_registry import ParameterRegistry


@dataclass(frozen=True, slots=True)
class ComputeParameterBinding:
    """Expose one named compute operand without treating it as a master parameter."""

    tensor_view: TensorView


@dataclass(frozen=True, slots=True)
class ComputeParameterRegistry:
    """Retain canonical-order compute views and their exact master-registry owner."""

    master: ParameterRegistry
    views: tuple[TensorView, ...]
    dtype: ElementDataType
    _entry_indices: MappingProxyType[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        mapping: dict[str, int] = {}
        if type(self.master) is ParameterRegistry:
            entries = object.__getattribute__(self.master, "_entries")
            if type(entries) is tuple:
                mapping = {
                    entry.descriptor.name.canonical_name: index
                    for index, entry in enumerate(entries)
                }
        object.__setattr__(self, "_entry_indices", MappingProxyType(mapping))

    @property
    def device_operations(self) -> EngineDeviceOperations:
        """The operations of the backend adapter that admitted the master's storage."""

        return self.master.device_operations

    def __getitem__(self, name: str) -> ComputeParameterBinding:
        if type(self.master) is ParameterRegistry:
            index = self._entry_indices.get(name)
            if index is not None:
                return ComputeParameterBinding(self.views[index])
        selected = self.master[name]
        for index, entry in enumerate(self.master):
            if entry is selected:
                return ComputeParameterBinding(self.views[index])
        raise ValueError("compute parameter name is outside its master owner")

    def authenticate(self) -> tuple[TensorView, ...]:
        if (
            type(self.master) is not ParameterRegistry
            or type(self.views) is not tuple
            or len(self.views) != len(self.master)
            or self.dtype not in (ElementDataType.FP32, ElementDataType.BF16)
        ):
            raise ValueError("compute registry differs from its master plan")
        expected_indices = {
            entry.descriptor.name.canonical_name: index for index, entry in enumerate(self.master)
        }
        if (
            type(self._entry_indices) is not MappingProxyType
            or dict(self._entry_indices) != expected_indices
        ):
            raise ValueError("compute registry differs from its master plan")
        master_ids = {entry.tensor_view.descriptor.storage_identity for entry in self.master}
        operations = self.device_operations
        identities: set[object] = set()
        for entry, view in zip(self.master, self.views, strict=True):
            operations.reauthenticate_view(view)
            descriptor = view.descriptor
            if (
                descriptor.shape_dimensions != entry.descriptor.shape.dimensions
                or descriptor.storage_extent_elements != descriptor.element_count
                or descriptor.element_dtype is not self.dtype
                or descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
                or not operations.same_device(entry.tensor_view, view)
                or operations.requires_grad(view)
                or descriptor.storage_identity in identities
            ):
                raise ValueError("compute parameter view differs from its declared operand")
            if self.dtype is ElementDataType.FP32:
                if view is not entry.tensor_view:
                    raise ValueError("fp32 compute must retain its exact master view")
            elif descriptor.storage_identity in master_ids:
                raise ValueError("bf16 compute parameter aliases master storage")
            identities.add(descriptor.storage_identity)
        return self.views


def create_compute_parameters(
    master: ParameterRegistry,
    dtype: ElementDataType,
    phase: NonfinitePhase,
) -> ComputeParameterRegistry:
    """Materialize each required BF16 round-in exactly once, never mutate masters."""

    views = tuple(
        entry.tensor_view
        if dtype is ElementDataType.FP32
        else kernels.dtype_conversion(entry.tensor_view, dtype, _finite_phase=phase).result
        for entry in master
    )
    result = ComputeParameterRegistry(master, views, dtype)
    result.authenticate()
    return result

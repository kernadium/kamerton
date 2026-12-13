"""Consumer-owned read-only parameter-registry port for optimizer operations."""

from std.collections import List

from kamerton_mojo.optimizer.errors import OptimizerStateError


trait OptimizerParameterSource:
    """Bounded immutable observations over one complete parameter generation."""

    def parameter_count(self) raises OptimizerStateError -> UInt64:
        ...

    def parameter_generation_id(self) raises OptimizerStateError -> String:
        ...

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        ...

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        ...

    def parameter_logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises OptimizerStateError -> UInt64:
        ...

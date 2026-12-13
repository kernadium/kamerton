"""Runner-owned adaptation between engine parameters and the optimizer's read-only port."""

from std.collections import List

from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.parameter_source import OptimizerParameterSource


struct _EngineParameterSource(Movable, OptimizerParameterSource):
    """Composition owner; neither sibling concern imports the other's implementation."""

    var _engine: InitializedEngine

    def __init__(out self, var engine: InitializedEngine):
        self._engine = engine^

    def parameter_count(self) raises OptimizerStateError -> UInt64:
        return self._engine.parameter_count()

    def parameter_generation_id(self) raises OptimizerStateError -> String:
        return self._engine.parameter_generation_id()

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        try:
            return self._engine.parameter_name_at(parameter_index)
        except _:
            raise OptimizerStateError.parameter_source_unavailable

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        try:
            return self._engine.parameter_shape_at(parameter_index)
        except _:
            raise OptimizerStateError.parameter_source_unavailable

    def parameter_logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises OptimizerStateError -> UInt64:
        try:
            return self._engine.parameter_logical_bits_at(
                parameter_index, logical_index
            )
        except _:
            raise OptimizerStateError.parameter_source_unavailable

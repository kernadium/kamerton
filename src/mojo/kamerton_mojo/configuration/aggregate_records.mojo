"""Validated aggregate configuration over owned model, optimizer and execution records."""

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.records import (
    ModelConfiguration,
    WorkloadConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.configuration.execution_records import (
    ExecutionConfiguration,
)


struct ConfigurationRecord(Copyable, Movable):
    var _contract_id: String
    var _model: ModelConfiguration
    var _workload: Optional[WorkloadConfiguration]
    var _optimizer: Optional[OptimizerConfiguration]
    var _execution: ExecutionConfiguration

    def __init__(
        out self,
        contract_id: String,
        model: ModelConfiguration,
        workload: Optional[WorkloadConfiguration],
        optimizer: Optional[OptimizerConfiguration],
        var execution: ExecutionConfiguration,
    ) raises ConfigurationError:
        if contract_id != "kamerton:configuration:1.0":
            raise ConfigurationError.semantic
        self._contract_id = contract_id
        self._model = model
        self._workload = workload
        self._optimizer = optimizer
        self._execution = execution^

    def contract_id(self) -> String:
        return self._contract_id

    def model_configuration(self) -> ModelConfiguration:
        return self._model

    def has_workload_configuration(self) -> Bool:
        return Bool(self._workload)

    def workload_configuration(
        self,
    ) raises ConfigurationError -> WorkloadConfiguration:
        if not self._workload:
            raise ConfigurationError.semantic
        return self._workload.value()

    def has_optimizer_configuration(self) -> Bool:
        return Bool(self._optimizer)

    def optimizer_configuration(
        self,
    ) raises ConfigurationError -> OptimizerConfiguration:
        if not self._optimizer:
            raise ConfigurationError.semantic
        return self._optimizer.value()

    def execution_configuration(
        self,
    ) raises ConfigurationError -> ExecutionConfiguration:
        return self._execution.copy()


trait CohortSlicePayload(Deinitable, Movable):
    """Movable slice payload copied cleanly into shared cohort materials."""

    def copy(self) -> Self:
        ...


struct CohortSliceMaterials[
    SelectionType: Deinitable & ImplicitlyCopyable,
    PayloadType: CohortSlicePayload,
](Movable):
    """Shared selected-cohort triple for reset and replay slice views."""

    var _selection: Self.SelectionType
    var _up_projection_row: Self.PayloadType
    var _gate_projection_row: Self.PayloadType
    var _down_projection_column: Self.PayloadType

    def __init__(
        out self,
        selection: Self.SelectionType,
        var up_projection_row: Self.PayloadType,
        var gate_projection_row: Self.PayloadType,
        var down_projection_column: Self.PayloadType,
    ):
        self._selection = selection
        self._up_projection_row = up_projection_row^
        self._gate_projection_row = gate_projection_row^
        self._down_projection_column = down_projection_column^

    def copy(self) -> Self:
        var up_projection_row = self._up_projection_row.copy()
        var gate_projection_row = self._gate_projection_row.copy()
        var down_projection_column = self._down_projection_column.copy()
        return Self(
            self._selection,
            up_projection_row^,
            gate_projection_row^,
            down_projection_column^,
        )

    def selection(self) -> Self.SelectionType:
        return self._selection

    def up_projection_row(self) -> Self.PayloadType:
        return self._up_projection_row.copy()

    def gate_projection_row(self) -> Self.PayloadType:
        return self._gate_projection_row.copy()

    def down_projection_column(self) -> Self.PayloadType:
        return self._down_projection_column.copy()

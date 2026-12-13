"""Owned authenticated reset intermediates shared by the private transition."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetSelection,
)
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetAuthorityValues,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEventSlice,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialRequest,
)


@fieldwise_init
struct _AdvancedLedger(Movable):
    var ledger: NeuronResetGenerationLedger
    var selections: List[OptimizerResetSelection]


@fieldwise_init
struct _AuthenticatedResetSlice(Movable):
    var selection: OptimizerResetSelection
    var up_projection_row: List[UInt32]
    var gate_projection_row: List[UInt32]
    var down_projection_column: List[UInt32]


struct _PreparedOptimizerResetEvidence(Movable):
    """Authenticated host authority awaiting one device generation receipt."""

    var _material_request: OptimizerResetMaterialRequest
    var _advanced_ledger: NeuronResetGenerationLedger
    var _event_slices: List[OptimizerResetEventSlice]
    var _authorities: OptimizerResetAuthorityValues
    var _optimizer_configuration: OptimizerConfiguration
    var _model_configuration: ModelConfiguration
    var _pre_parameter_generation_id: String

    def __init__(
        out self,
        var material_request: OptimizerResetMaterialRequest,
        var advanced_ledger: NeuronResetGenerationLedger,
        var event_slices: List[OptimizerResetEventSlice],
        var authorities: OptimizerResetAuthorityValues,
        optimizer_configuration: OptimizerConfiguration,
        model_configuration: ModelConfiguration,
        pre_parameter_generation_id: String,
    ):
        self._material_request = material_request^
        self._advanced_ledger = advanced_ledger^
        self._event_slices = event_slices^
        self._authorities = authorities^
        self._optimizer_configuration = optimizer_configuration
        self._model_configuration = model_configuration
        self._pre_parameter_generation_id = pre_parameter_generation_id

    def material_request(self) -> OptimizerResetMaterialRequest:
        return self._material_request.copy()

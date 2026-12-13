"""Layout-bound sorted selection of complete frozen update cohorts."""

from std.collections import List

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.optimizer.errors import OptimizerStateError


struct OptimizerFreezeSelection(Copyable, Movable):
    """One layout-bound sorted selection of complete frozen cohorts."""

    var _input_width: Int32
    var _model_width: Int32
    var _intermediate_width: Int32
    var _block_count: Int32
    var _output_width: Int32
    var _cohort_count: UInt64
    var _frozen_cohort_ordinals: List[UInt64]

    def __init__(
        out self,
        model_configuration: ModelConfiguration,
        frozen_cohort_ordinals: List[UInt64],
    ) raises OptimizerStateError:
        var model_width = UInt64(model_configuration.model_width())
        var intermediate_width = UInt64(
            model_configuration.intermediate_width()
        )
        var block_count = UInt64(model_configuration.block_count())
        if model_width > (UInt64.MAX - intermediate_width):
            raise OptimizerStateError.extent_unrepresentable
        var block_width = model_width + intermediate_width
        if block_count != 0 and block_width > UInt64.MAX // block_count:
            raise OptimizerStateError.extent_unrepresentable
        var block_cohorts = block_count * block_width
        if model_width > UInt64.MAX // 2:
            raise OptimizerStateError.extent_unrepresentable
        var terminal_cohorts = model_width * 2
        var output_width = UInt64(model_configuration.output_width())
        if (
            terminal_cohorts > UInt64.MAX - block_cohorts
            or terminal_cohorts + block_cohorts > UInt64.MAX - output_width
        ):
            raise OptimizerStateError.extent_unrepresentable
        var cohort_count = terminal_cohorts + block_cohorts + output_width
        var previous = UInt64(0)
        for index in range(len(frozen_cohort_ordinals)):
            var ordinal = frozen_cohort_ordinals[index]
            if ordinal >= cohort_count or index != 0 and ordinal <= previous:
                raise OptimizerStateError.invalid_freeze_selection
            previous = ordinal
        self._input_width = model_configuration.input_width()
        self._model_width = model_configuration.model_width()
        self._intermediate_width = model_configuration.intermediate_width()
        self._block_count = model_configuration.block_count()
        self._output_width = model_configuration.output_width()
        self._cohort_count = cohort_count
        self._frozen_cohort_ordinals = frozen_cohort_ordinals.copy()

    def frozen_cohort_count(self) -> UInt64:
        return UInt64(len(self._frozen_cohort_ordinals))

    def frozen_cohort_ordinal_at(
        self, index: UInt64
    ) raises OptimizerStateError -> UInt64:
        if index >= self.frozen_cohort_count():
            raise OptimizerStateError.index_out_of_range
        return self._frozen_cohort_ordinals[Int(index)]

    def _require_layout(
        self, model_configuration: ModelConfiguration
    ) raises OptimizerStateError:
        if (
            self._input_width != model_configuration.input_width()
            or self._model_width != model_configuration.model_width()
            or self._intermediate_width
            != model_configuration.intermediate_width()
            or self._block_count != model_configuration.block_count()
            or self._output_width != model_configuration.output_width()
        ):
            raise OptimizerStateError.invalid_freeze_selection

    def _is_frozen(
        self, cohort_ordinal: UInt64
    ) raises OptimizerStateError -> Bool:
        if cohort_ordinal >= self._cohort_count:
            raise OptimizerStateError.invalid_freeze_selection
        for ordinal in self._frozen_cohort_ordinals:
            if ordinal == cohort_ordinal:
                return True
            if ordinal > cohort_ordinal:
                return False
        return False

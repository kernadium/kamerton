"""Constant-memory parameter-shape plan derivation."""

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.parameter_shapes import (
    GraphParameterRole,
    ParameterKind,
    ParameterShapeDescriptor,
    _block_name,
    _descriptor,
)
from kamerton_mojo.configuration.records import (
    ModelConfiguration,
)


comptime _DESCRIPTORS_PER_BLOCK = Int64(4)


def _copy_model_configuration(
    value: ModelConfiguration,
) raises ConfigurationError -> ModelConfiguration:
    return ModelConfiguration(
        Int64(value.input_width()),
        Int64(value.model_width()),
        Int64(value.intermediate_width()),
        Int64(value.block_count()),
        Int64(value.output_width()),
        value.output_bias(),
        value.rms_epsilon(),
    )


struct ParameterShapePlan(ImplicitlyCopyable):
    """A complete GRAPH-001 inventory retaining only its model configuration."""

    var _model_configuration: ModelConfiguration

    def __init__(
        out self, model_configuration: ModelConfiguration
    ) raises ConfigurationError:
        self._model_configuration = _copy_model_configuration(
            model_configuration
        )

    def descriptor_count(self) -> Int64:
        return (
            _DESCRIPTORS_PER_BLOCK
            * Int64(self._model_configuration.block_count())
            + 3
            + (
                Int64(1) if self._model_configuration.output_bias() else Int64(
                    0
                )
            )
        )

    def descriptor_at(
        self, logical_index: Int64
    ) raises ConfigurationError -> ParameterShapeDescriptor:
        if logical_index < 0 or logical_index >= self.descriptor_count():
            raise ConfigurationError.semantic
        if logical_index == 0:
            var dimensions: List[UInt64] = [
                UInt64(self._model_configuration.model_width()),
                UInt64(self._model_configuration.input_width()),
            ]
            return _descriptor(
                "input_projection.weight",
                dimensions,
                ParameterKind.matrix_weight,
                GraphParameterRole.input_projection_weight,
                Optional[Int32](),
            )
        var block_region_end = 1 + _DESCRIPTORS_PER_BLOCK * Int64(
            self._model_configuration.block_count()
        )
        if logical_index < block_region_end:
            var block_ordinal = Int32(
                (logical_index - 1) // _DESCRIPTORS_PER_BLOCK
            )
            var within_block = Int32(
                (logical_index - 1) % _DESCRIPTORS_PER_BLOCK
            )
            return self._block_descriptor(block_ordinal, within_block)
        if logical_index == block_region_end:
            var dimensions: List[UInt64] = [
                UInt64(self._model_configuration.model_width())
            ]
            return _descriptor(
                "final_normalization.normalization_scale",
                dimensions,
                ParameterKind.normalization_scale,
                GraphParameterRole.final_normalization_scale,
                Optional[Int32](),
            )
        if logical_index == block_region_end + 1:
            var dimensions: List[UInt64] = [
                UInt64(self._model_configuration.output_width()),
                UInt64(self._model_configuration.model_width()),
            ]
            return _descriptor(
                "output_projection.weight",
                dimensions,
                ParameterKind.matrix_weight,
                GraphParameterRole.output_projection_weight,
                Optional[Int32](),
            )
        var dimensions: List[UInt64] = [
            UInt64(self._model_configuration.output_width())
        ]
        return _descriptor(
            "output_projection.bias",
            dimensions,
            ParameterKind.bias,
            GraphParameterRole.output_projection_bias,
            Optional[Int32](),
        )

    def _block_descriptor(
        self, block_ordinal: Int32, within_block: Int32
    ) raises ConfigurationError -> ParameterShapeDescriptor:
        if within_block == 0:
            var dimensions: List[UInt64] = [
                UInt64(self._model_configuration.model_width())
            ]
            return _descriptor(
                _block_name(block_ordinal, "normalization_scale"),
                dimensions,
                ParameterKind.normalization_scale,
                GraphParameterRole.block_normalization_scale,
                block_ordinal,
            )
        if within_block == 1 or within_block == 2:
            var dimensions: List[UInt64] = [
                UInt64(self._model_configuration.intermediate_width()),
                UInt64(self._model_configuration.model_width()),
            ]
            if within_block == 1:
                return _descriptor(
                    _block_name(block_ordinal, "up_projection.weight"),
                    dimensions,
                    ParameterKind.matrix_weight,
                    GraphParameterRole.block_up_projection_weight,
                    block_ordinal,
                )
            return _descriptor(
                _block_name(block_ordinal, "gate_projection.weight"),
                dimensions,
                ParameterKind.matrix_weight,
                GraphParameterRole.block_gate_projection_weight,
                block_ordinal,
            )
        var dimensions: List[UInt64] = [
            UInt64(self._model_configuration.model_width()),
            UInt64(self._model_configuration.intermediate_width()),
        ]
        return _descriptor(
            _block_name(block_ordinal, "down_projection.weight"),
            dimensions,
            ParameterKind.matrix_weight,
            GraphParameterRole.block_down_projection_weight,
            block_ordinal,
        )


def plan_parameter_shapes(
    model_configuration: ModelConfiguration,
) raises ConfigurationError -> ParameterShapePlan:
    """Derive the complete ordered inventory in constant retained memory."""

    return ParameterShapePlan(model_configuration)

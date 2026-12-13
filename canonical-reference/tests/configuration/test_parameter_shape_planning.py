"""GWT controls for parameter names, descriptors, and the lazy complete plan."""

import sys
from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from kamerton_canonical.configuration import (
    ConfigurationError,
    GraphParameterRole,
    ModelConfiguration,
    ModelConfigurationError,
    ParameterKind,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)

_FULLWIDTH_ZERO = chr(0xFF10)
_MAXIMUM_PLAN_LENGTH_WITH_BIAS = 400_000_004
_ONE_BLOCK_PLAN_LENGTH_WITH_BIAS = 8
_TINY_SLICE_LENGTH = 5
_NAME_BLOCK_NORM = "blocks.00000000.normalization_scale"
_NAME_BLOCK_UP_MAX = "blocks.99999999.up_projection.weight"
_NAME_BLOCK_GATE_ZERO = "blocks.00000000.gate_projection.weight"
_NAME_BLOCK_GATE = "blocks.00000017.gate_projection.weight"
_NAME_BLOCK_DOWN = "blocks.12345678.down_projection.weight"
_NAME_FINAL_NORM = "final_normalization.normalization_scale"
_NAME_BLOCK_UP_SHORT = "blocks.0000000.up_projection.weight"
_NAME_BLOCK_UP_LONG = "blocks.000000000.up_projection.weight"
_NAME_BLOCK_UP_FULLWIDTH = f"blocks.000000{_FULLWIDTH_ZERO}0.up_projection.weight"
_NAME_BLOCK_OUTPUT_WEIGHT = "blocks.00000000.output_projection.weight"
_NAME_BLOCK_UP_BIAS = "blocks.00000000.up_projection.bias"
_NAME_BLOCK_UP_EXTRA = "blocks.00000000.up_projection.weight.extra"


class _ForeignString(str):
    pass


class _ForeignInteger(int):
    pass


def _model(*, block_count: int = 2, output_bias: bool = True) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=3,
        model_width=5,
        intermediate_width=7,
        block_count=block_count,
        output_width=11,
        output_bias=output_bias,
        rms_epsilon=2.0**-20,
    )


def _descriptor(
    *,
    name: object = ParameterName("blocks.00000000.up_projection.weight"),
    shape: object = TensorShape((7, 5)),
    kind: object = "matrix_weight",
    graph_role: object = "block_up_projection_weight",
    block_ordinal: object = 0,
) -> ParameterShapeDescriptor:
    return ParameterShapeDescriptor(
        name=cast(ParameterName, name),
        shape=cast(TensorShape, shape),
        kind=cast(ParameterKind, kind),
        graph_role=cast(GraphParameterRole, graph_role),
        block_ordinal=cast(int | None, block_ordinal),
    )


def _attempt_attribute_mutation(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


def _require_complete_root_plan(value: object) -> None:
    if type(value) is not ParameterShapePlan:
        raise ModelConfigurationError("consumer requires one complete root ParameterShapePlan")


class WhenAParameterNameIsConstructed:
    @pytest.mark.parametrize(
        "canonical_name",
        (
            pytest.param("input_projection.weight", id="input_projection.weight"),
            pytest.param(_NAME_BLOCK_NORM, id="blocks.00000000.normalization_scale"),
            pytest.param(_NAME_BLOCK_UP_MAX, id="blocks.99999999.up_projection.weight"),
            pytest.param(_NAME_BLOCK_GATE, id="blocks.00000017.gate_projection.weight"),
            pytest.param(_NAME_BLOCK_DOWN, id="blocks.12345678.down_projection.weight"),
            pytest.param(_NAME_FINAL_NORM, id="final_normalization.normalization_scale"),
            pytest.param("output_projection.weight", id="output_projection.weight"),
            pytest.param("output_projection.bias", id="output_projection.bias"),
        ),
    )
    def should_retain_each_exact_graph_name(self, canonical_name: str) -> None:
        # Given: one exact fixed or eight-ASCII-digit block parameter name
        # When: the protected value is constructed
        name = ParameterName(canonical_name)
        # Then: one immutable canonical_name field retains the exact string
        assert tuple(field.name for field in fields(ParameterName)) == ("canonical_name",)
        assert name.canonical_name == canonical_name
        with pytest.raises(FrozenInstanceError):
            _attempt_attribute_mutation(name, "canonical_name", "output_projection.weight")

    @pytest.mark.parametrize(
        "candidate",
        (
            pytest.param(["input_projection.weight"], id="candidate0"),
            pytest.param(b"input_projection.weight", id="input_projection.weight0"),
            pytest.param(_ForeignString("input_projection.weight"), id="input_projection.weight1"),
            pytest.param(_NAME_BLOCK_UP_SHORT, id="blocks.0000000.up_projection.weight"),
            pytest.param(_NAME_BLOCK_UP_LONG, id="blocks.000000000.up_projection.weight"),
            pytest.param(_NAME_BLOCK_UP_FULLWIDTH, id="blocks.000000\uff100.up_projection.weight"),
            pytest.param(_NAME_BLOCK_OUTPUT_WEIGHT, id="blocks.00000000.output_projection.weight"),
            pytest.param(_NAME_BLOCK_UP_BIAS, id="blocks.00000000.up_projection.bias"),
            pytest.param(_NAME_BLOCK_UP_EXTRA, id="blocks.00000000.up_projection.weight.extra"),
            pytest.param("input_projection.bias", id="input_projection.bias"),
        ),
    )
    def should_refuse_mutable_foreign_or_noncanonical_values(self, candidate: object) -> None:
        # Given: a mutable, foreign, Unicode-digit, or grammar-adjacent value
        # When: the exact name boundary validates it
        # Then: no ParameterName is published
        with pytest.raises(ModelConfigurationError):
            ParameterName(cast(str, candidate))


class WhenAParameterShapeDescriptorIsConstructed:
    def should_retain_exact_keyword_only_immutable_values(self) -> None:
        # Given: five mutually coherent GRAPH-owned fields
        name = ParameterName("blocks.00000000.up_projection.weight")
        shape = TensorShape((7, 5))
        # When: the descriptor is constructed
        descriptor = _descriptor(name=name, shape=shape)
        # Then: exact field order, identities, keyword-only construction, and freezing hold
        assert tuple(field.name for field in fields(ParameterShapeDescriptor)) == (
            "name",
            "shape",
            "kind",
            "graph_role",
            "block_ordinal",
        )
        assert descriptor.name is name
        assert descriptor.shape is shape
        with pytest.raises(FrozenInstanceError):
            _attempt_attribute_mutation(descriptor, "block_ordinal", 1)
        positional_constructor = cast(Callable[..., object], ParameterShapeDescriptor)
        with pytest.raises(TypeError):
            positional_constructor(name, shape, "matrix_weight", "block_up_projection_weight", 0)

    @pytest.mark.parametrize(
        "overrides",
        (
            pytest.param({"name": "blocks.00000000.up_projection.weight"}, id="overrides0"),
            pytest.param({"name": ParameterName(_NAME_BLOCK_GATE_ZERO)}, id="overrides1"),
            pytest.param({"shape": (7, 5)}, id="overrides2"),
            pytest.param({"kind": ["matrix_weight"]}, id="overrides3"),
            pytest.param({"kind": _ForeignString("matrix_weight")}, id="overrides4"),
            pytest.param({"kind": "bias"}, id="overrides5"),
            pytest.param({"graph_role": ["block_up_projection_weight"]}, id="overrides6"),
            pytest.param({"graph_role": "block_gate_projection_weight"}, id="overrides7"),
            pytest.param({"block_ordinal": True}, id="overrides8"),
            pytest.param({"block_ordinal": _ForeignInteger(0)}, id="overrides9"),
            pytest.param({"block_ordinal": 1}, id="overrides10"),
            pytest.param({"shape": TensorShape((7,))}, id="overrides11"),
        ),
    )
    def should_refuse_each_adjacent_field_mutation(self, overrides: dict[str, object]) -> None:
        # Given: one field is mutable, foreign, or inconsistent with its neighbors
        # When: the closed descriptor validates all five fields
        # Then: the mutation cannot become configuration truth
        with pytest.raises(ModelConfigurationError):
            _descriptor(**overrides)

    def should_refuse_a_block_ordinal_on_a_fixed_name(self) -> None:
        # Given: a fixed output parameter is incorrectly assigned a block ordinal

        # When: the descriptor validates name/role/kind/ordinal coherence
        # Then: the fixed-name descriptor is refused
        with pytest.raises(ModelConfigurationError, match="must be absent"):
            _descriptor(
                name=ParameterName("output_projection.weight"),
                shape=TensorShape((11, 5)),
                graph_role="output_projection_weight",
                block_ordinal=0,
            )


class WhenParameterShapesArePlanned:
    def should_emit_the_exact_graph_inventory_as_value_types(self) -> None:
        # Given: a one-block model with its optional output bias enabled
        model = _model(block_count=1, output_bias=True)

        # When: configuration derives the lazy plan
        plan = plan_parameter_shapes(model)

        # Then: names, shapes, kinds, roles, ordinals, and order remain exact
        assert type(plan) is ParameterShapePlan
        assert isinstance(plan, Sequence)
        assert tuple(
            (
                descriptor.name.canonical_name,
                descriptor.shape.dimensions,
                descriptor.kind,
                descriptor.graph_role,
                descriptor.block_ordinal,
            )
            for descriptor in plan
        ) == (
            ("input_projection.weight", (5, 3), "matrix_weight", "input_projection_weight", None),
            (
                "blocks.00000000.normalization_scale",
                (5,),
                "normalization_scale",
                "block_normalization_scale",
                0,
            ),
            (
                "blocks.00000000.up_projection.weight",
                (7, 5),
                "matrix_weight",
                "block_up_projection_weight",
                0,
            ),
            (
                "blocks.00000000.gate_projection.weight",
                (7, 5),
                "matrix_weight",
                "block_gate_projection_weight",
                0,
            ),
            (
                "blocks.00000000.down_projection.weight",
                (5, 7),
                "matrix_weight",
                "block_down_projection_weight",
                0,
            ),
            (
                "final_normalization.normalization_scale",
                (5,),
                "normalization_scale",
                "final_normalization_scale",
                None,
            ),
            (
                "output_projection.weight",
                (11, 5),
                "matrix_weight",
                "output_projection_weight",
                None,
            ),
            ("output_projection.bias", (11,), "bias", "output_projection_bias", None),
        )

    def should_omit_only_the_optional_output_bias_descriptor(self) -> None:
        # Given: otherwise identical models select the two output-bias branches
        with_bias = plan_parameter_shapes(_model(output_bias=True))
        without_bias = plan_parameter_shapes(_model(output_bias=False))

        # When: their small ordered values are materialized for comparison
        with_bias_values = tuple(with_bias)
        without_bias_values = tuple(without_bias)

        # Then: disabling bias removes only the exact final descriptor
        assert with_bias_values[:-1] == without_bias_values
        assert with_bias_values[-1].name.canonical_name == "output_projection.bias"

    def should_make_repeated_index_reads_deterministic_and_stable(self) -> None:
        # Given: one two-block exact plan
        plan = plan_parameter_shapes(_model())
        interior_index = 6

        # When: first, interior, last, negative, and repeated indices are read
        first = plan[0]
        repeated = plan[0]
        interior = plan[interior_index]
        last = plan[len(plan) - 1]

        # Then: derived immutable values are stable at every logical coordinate
        assert first == repeated
        assert interior.name.canonical_name == "blocks.00000001.up_projection.weight"
        assert last.name.canonical_name == "output_projection.bias"
        assert plan[-1] == last
        assert first in plan
        assert plan.count(first) == 1
        assert plan.index(interior) == interior_index
        assert next(iter(reversed(plan))) == last
        assert plan == plan_parameter_shapes(_model())
        assert plan != tuple(plan)
        with pytest.raises(IndexError):
            _ = plan[len(plan)]

    def should_retain_constant_space_at_the_protected_block_maximum(self) -> None:
        # Given: minimum dimensions and the protected maximum of 100 million blocks
        small = plan_parameter_shapes(_model(block_count=1))
        maximum = plan_parameter_shapes(_model(block_count=100_000_000))

        # When: construction, length, and sparse random access occur without iteration
        middle = maximum[200_000_001]
        last = maximum[-1]

        # Then: retained root storage is size-invariant and exact count/index arithmetic holds
        assert len(maximum) == _MAXIMUM_PLAN_LENGTH_WITH_BIAS
        assert sys.getsizeof(maximum) == sys.getsizeof(small)
        assert middle.name.canonical_name == "blocks.50000000.normalization_scale"
        assert last.name.canonical_name == "output_projection.bias"

    def should_return_constant_space_lazy_slices_that_cannot_pose_as_complete_plans(self) -> None:
        # Given: one maximum-size root plan
        plan = plan_parameter_shapes(_model(block_count=100_000_000, output_bias=False))

        # When: a tiny and a near-complete truncating slice are taken
        tiny = plan[1:10:2]
        truncated = plan[:-1]

        # Then: both remain bounded lazy sequences and neither authenticates as a root plan
        assert len(tiny) == _TINY_SLICE_LENGTH
        assert tiny[1] == plan[3]
        assert len(truncated) == len(plan) - 1
        with pytest.raises(ModelConfigurationError, match="complete root"):
            _require_complete_root_plan(tiny)
        with pytest.raises(ModelConfigurationError, match="complete root"):
            _require_complete_root_plan(truncated)
        assert sys.getsizeof(tiny) == sys.getsizeof(truncated)

    @pytest.mark.parametrize(
        "index",
        (
            pytest.param(True, id="boolean-index"),
            pytest.param(_ForeignInteger(0), id="integer-subclass"),
            pytest.param("0", id="string-index"),
        ),
    )
    def should_refuse_foreign_index_values(self, index: object) -> None:
        # Given: a Python value that can otherwise act like an integer index
        plan = plan_parameter_shapes(_model())

        # When: the exact index boundary receives it
        # Then: it cannot select a descriptor
        with pytest.raises(ModelConfigurationError, match="exact integer"):
            _ = plan[cast(int, index)]

    def should_refuse_direct_or_mutating_plan_construction(self) -> None:
        # Given: callers possess all visible graph facts but not configuration authority

        # When: they attempt direct construction or mutation
        # Then: ordinary construction stays factory-routed and current state remains checked
        with pytest.raises(ModelConfigurationError, match="plan_parameter_shapes"):
            ParameterShapePlan(
                construction_token=object(),
                model_configuration=_model(),
            )
        plan = plan_parameter_shapes(_model())
        with pytest.raises(AttributeError):
            object.__setattr__(plan, "_length", 1)
        with pytest.raises(AttributeError):
            object.__setattr__(plan, "_block_count", 1)


class WhenPlanningInputsCrossTheirExactBoundaries:
    def should_refuse_a_foreign_integer_dimension_at_the_shape_boundary(self) -> None:
        # Given: one integer subclass presented as a tensor dimension
        with pytest.raises(ConfigurationError, match="unsigned 64-bit integers"):  # When: checked
            TensorShape((_ForeignInteger(5), 3))  # Then: the foreign integer is refused

    def should_refuse_parameter_memory_arithmetic_that_overflows_u64(self) -> None:
        # Given: individually valid dimensions whose parameter-byte product exceeds uint64
        # When: model construction checks aggregate parameter memory
        # Then: checked aggregate memory arithmetic refuses the overflow
        with pytest.raises(ModelConfigurationError, match="overflows unsigned 64-bit"):
            ModelConfiguration(
                input_width=2_147_483_647,
                model_width=2_147_483_647,
                intermediate_width=2_147_483_647,
                block_count=100_000_000,
                output_width=2_147_483_647,
                output_bias=True,
                rms_epsilon=1e-6,
            )

    def should_refuse_an_inexact_model_before_plan_construction(self) -> None:
        # Given: a foreign object cast as a model configuration
        with pytest.raises(
            ModelConfigurationError, match="exact ModelConfiguration"
        ):  # When: plan construction is requested
            plan_parameter_shapes(cast(ModelConfiguration, object()))  # Then: no plan is published

    def should_refuse_a_hostilely_mutated_exact_model(self) -> None:
        model = _model()  # Given: an initially valid exact model
        object.__setattr__(model, "block_count", 100_000_001)
        with pytest.raises(ModelConfigurationError, match="block_count"):  # When: replanned
            plan_parameter_shapes(model)  # Then: the invalid block count is refused

    def should_refuse_an_incomplete_forged_exact_model(self) -> None:
        forged = object.__new__(ModelConfiguration)  # Given: an incomplete exact instance
        with pytest.raises(ModelConfigurationError, match="incomplete forged"):  # When: planned
            plan_parameter_shapes(forged)  # Then: the incomplete instance is refused

    def should_detach_a_plan_from_later_hostile_mutation(self) -> None:
        model = _model(block_count=1)  # Given: a valid one-block exact model
        plan = plan_parameter_shapes(model)
        object.__setattr__(model, "block_count", 2)  # When: the source model mutates later
        assert len(plan) == _ONE_BLOCK_PLAN_LENGTH_WITH_BIAS  # Then: the plan stays detached
        assert plan[-1].name.canonical_name == "output_projection.bias"

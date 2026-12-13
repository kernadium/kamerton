"""Given/When/Then controls for lazy GRAPH-001 parameter-shape planning."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import cast

import pytest
from kamerton_canonical.configuration import ModelConfiguration as SharedModelConfiguration
from kamerton_canonical.configuration import ParameterShapePlan as SharedParameterShapePlan
from kamerton_canonical.configuration import (
    plan_parameter_shapes as shared_plan_parameter_shapes,
)

from kamerton_triton.configuration import (
    ConfigurationError,
    ModelConfiguration,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_triton.configuration import parameter_shapes as shape_module

_MAXIMUM_PLAN_LENGTH_WITH_BIAS = 400_000_004


class WhenParameterInventoryUsesTheDesignatedSharedContract:
    def should_delegate_inventory_while_preserving_local_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the actual shared planner and a recorder at its existing adapter boundary
        original = shared_plan_parameter_shapes
        observed: list[SharedModelConfiguration] = []

        def recording_plan(model: SharedModelConfiguration) -> SharedParameterShapePlan:
            observed.append(model)
            return original(model)

        monkeypatch.setattr(shape_module, "shared_plan_parameter_shapes", recording_plan)

        # When: the local plan derives its length and one interior descriptor
        plan = plan_parameter_shapes(_model())
        length = len(plan)
        descriptor = plan[6]

        # Then: one shared inventory supplies the values without replacing local semantic types
        assert length == 12
        assert observed
        assert all(
            (
                model.input_width,
                model.model_width,
                model.intermediate_width,
                model.block_count,
                model.output_width,
                model.output_bias,
                model.rms_epsilon,
            )
            == (3, 5, 7, 2, 11, True, 2.0**-20)
            for model in observed
        )
        assert type(plan) is ParameterShapePlan
        assert type(descriptor) is ParameterShapeDescriptor
        assert type(descriptor.name) is ParameterName
        assert type(descriptor.shape) is TensorShape
        assert descriptor.name.canonical_name == "blocks.00000001.up_projection.weight"
        assert descriptor.shape.dimensions == (7, 5)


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


class WhenParameterShapesArePlanned:
    def should_emit_the_exact_one_block_graph_inventory(self) -> None:
        # Given: a one-block graph with the optional output bias
        model = _model(block_count=1, output_bias=True)

        # When: configuration derives its parameter plan
        plan = plan_parameter_shapes(model)

        # Then: all five descriptor fields follow exact GRAPH-001 order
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
        # Given: otherwise identical graphs choose both output-bias branches
        with_bias = plan_parameter_shapes(_model(output_bias=True))
        without_bias = plan_parameter_shapes(_model(output_bias=False))

        # When: their bounded values are compared
        with_bias_values = tuple(with_bias)
        without_bias_values = tuple(without_bias)

        # Then: disabling bias removes exactly the last descriptor
        assert with_bias_values[:-1] == without_bias_values
        assert with_bias_values[-1].name.canonical_name == "output_projection.bias"

    def should_make_index_iteration_and_reverse_reads_stable(self) -> None:
        # Given: one two-block plan
        plan = plan_parameter_shapes(_model())

        # When: its boundary and interior coordinates are repeatedly derived
        first = plan[0]
        interior = plan[6]
        last = plan[-1]

        # Then: length, values, and sequence operations remain deterministic
        assert len(plan) == 12
        assert first == plan[0]
        assert interior.name.canonical_name == "blocks.00000001.up_projection.weight"
        assert last.name.canonical_name == "output_projection.bias"
        assert plan.index(interior) == 6
        assert plan.count(first) == 1
        assert next(reversed(plan)) == last
        assert plan == plan_parameter_shapes(_model())
        assert plan != tuple(plan)


class WhenTheMaximumPlanCrossesResourceBoundaries:
    def should_retain_constant_space_and_checked_sparse_access(self) -> None:
        # Given: minimum and protected-maximum block counts
        small = plan_parameter_shapes(_model(block_count=1))
        maximum = plan_parameter_shapes(_model(block_count=100_000_000))

        # When: only length and sparse coordinates are requested
        middle = maximum[200_000_001]
        last = maximum[-1]

        # Then: retained size is invariant and no descriptor-sized allocation occurs
        assert len(maximum) == _MAXIMUM_PLAN_LENGTH_WITH_BIAS
        assert sys.getsizeof(maximum) == sys.getsizeof(small)
        assert middle.name.canonical_name == "blocks.50000000.normalization_scale"
        assert last.name.canonical_name == "output_projection.bias"

    def should_keep_slices_lazy_and_distinct_from_complete_root_plans(self) -> None:
        # Given: a maximum-size plan whose full descriptor sequence cannot be retained
        plan = plan_parameter_shapes(_model(block_count=100_000_000, output_bias=False))

        # When: tiny and near-complete slices are formed
        tiny = plan[1:10:2]
        truncated = plan[:-1]

        # Then: both slices retain constant space and cannot pose as root plans
        assert len(tiny) == 5
        assert tiny[1] == plan[3]
        assert len(truncated) == len(plan) - 1
        assert type(tiny) is type(truncated)
        assert not isinstance(cast(object, tiny), ParameterShapePlan)
        assert sys.getsizeof(tiny) == sys.getsizeof(truncated)


class WhenPlanningInputsAreHostile:
    def should_revalidate_and_detach_the_model_at_every_boundary(self) -> None:
        # Given: a valid source, a detached plan, and later hostile source mutation
        model = _model(block_count=1)
        plan = plan_parameter_shapes(model)
        object.__setattr__(model, "block_count", 100_000_001)

        # When: the invalid source is replanned
        # Then: it is refused while the already-derived snapshot remains unchanged
        with pytest.raises(ConfigurationError, match="block_count"):
            plan_parameter_shapes(model)
        assert len(plan) == 8
        assert plan[-1].name.canonical_name == "output_projection.bias"

    def should_refuse_inexact_or_incomplete_models_at_the_planner_boundary(self) -> None:
        # Given: an inexact value and an incomplete exact value
        forged = object.__new__(ModelConfiguration)

        # When: each value attempts to cross the planner boundary
        # Then: Triton refuses it before any shared plan is derived
        with pytest.raises(ConfigurationError, match="exact ModelConfiguration"):
            plan_parameter_shapes(cast(ModelConfiguration, object()))
        with pytest.raises(ConfigurationError, match="incomplete forged"):
            plan_parameter_shapes(forged)

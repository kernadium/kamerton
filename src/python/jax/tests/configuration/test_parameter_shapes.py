"""Given/When/Then coverage for python_jax's shared parameter-shape planner."""

from __future__ import annotations

from typing import cast

import pytest
from kamerton_canonical.configuration import (
    ModelConfiguration as SharedModelConfiguration,
)
from kamerton_canonical.configuration import (
    ModelConfigurationError as SharedModelConfigurationError,
)
from kamerton_canonical.configuration import (
    ParameterShapeDescriptor as SharedParameterShapeDescriptor,
)
from kamerton_canonical.configuration import (
    ParameterShapePlan as SharedParameterShapePlan,
)
from kamerton_canonical.configuration import (
    plan_parameter_shapes as shared_plan_parameter_shapes,
)

from kamerton_jax.configuration import (
    ModelConfiguration,
    ModelConfigurationError,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)


def _model(*, output_bias: bool = False) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=8,
        model_width=8,
        intermediate_width=11,
        block_count=2,
        output_width=7,
        output_bias=output_bias,
        rms_epsilon=2.0**-20,
    )


def _attempt_attribute_mutation(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


_EXPECTED_WITHOUT_BIAS = (
    (
        "input_projection.weight",
        (8, 8),
        "matrix_weight",
        "input_projection_weight",
        None,
    ),
    (
        "blocks.00000000.normalization_scale",
        (8,),
        "normalization_scale",
        "block_normalization_scale",
        0,
    ),
    (
        "blocks.00000000.up_projection.weight",
        (11, 8),
        "matrix_weight",
        "block_up_projection_weight",
        0,
    ),
    (
        "blocks.00000000.gate_projection.weight",
        (11, 8),
        "matrix_weight",
        "block_gate_projection_weight",
        0,
    ),
    (
        "blocks.00000000.down_projection.weight",
        (8, 11),
        "matrix_weight",
        "block_down_projection_weight",
        0,
    ),
    (
        "blocks.00000001.normalization_scale",
        (8,),
        "normalization_scale",
        "block_normalization_scale",
        1,
    ),
    (
        "blocks.00000001.up_projection.weight",
        (11, 8),
        "matrix_weight",
        "block_up_projection_weight",
        1,
    ),
    (
        "blocks.00000001.gate_projection.weight",
        (11, 8),
        "matrix_weight",
        "block_gate_projection_weight",
        1,
    ),
    (
        "blocks.00000001.down_projection.weight",
        (8, 11),
        "matrix_weight",
        "block_down_projection_weight",
        1,
    ),
    (
        "final_normalization.normalization_scale",
        (8,),
        "normalization_scale",
        "final_normalization_scale",
        None,
    ),
    (
        "output_projection.weight",
        (7, 8),
        "matrix_weight",
        "output_projection_weight",
        None,
    ),
)


class WhenTheParameterShapePlannerIsObserved:
    def should_alias_every_shared_boundary_type_when_the_operation_is_imported(self) -> None:
        # Given: the final config operation and its exact input, output, and refusal types

        # When: python_jax's public planner boundary is compared with the Python-family leaf
        # Then: no engine-local planner or lookalike value type exists
        assert plan_parameter_shapes is shared_plan_parameter_shapes
        assert ModelConfiguration is SharedModelConfiguration
        assert ModelConfigurationError is SharedModelConfigurationError
        assert ParameterShapeDescriptor is SharedParameterShapeDescriptor
        assert ParameterShapePlan is SharedParameterShapePlan


class WhenParameterShapesArePlanned:
    def should_publish_the_complete_ordered_inventory_when_a_model_is_valid(self) -> None:
        # Given: a two-block graph without the optional output bias
        model = _model()

        # When: python_jax delegates shape planning to the shared Python-family leaf
        plan = plan_parameter_shapes(model)

        # Then: the fresh lazy plan contains every descriptor in canonical ascending order
        assert type(plan) is SharedParameterShapePlan
        assert (
            tuple(
                (
                    descriptor.name.canonical_name,
                    descriptor.shape.dimensions,
                    descriptor.kind,
                    descriptor.graph_role,
                    descriptor.block_ordinal,
                )
                for descriptor in plan
            )
            == _EXPECTED_WITHOUT_BIAS
        )

    @pytest.mark.parametrize(
        ("output_bias", "expected_length", "expected_final_name"),
        (
            pytest.param(False, 11, "output_projection.weight", id="without_bias"),
            pytest.param(True, 12, "output_projection.bias", id="with_bias"),
        ),
    )
    def should_include_exactly_the_selected_bias_branch_when_output_bias_is_configured(
        self,
        output_bias: bool,
        expected_length: int,
        expected_final_name: str,
    ) -> None:
        # Given: one valid model with the selected output-bias branch

        # When: python_jax derives its complete lazy descriptor inventory
        plan = plan_parameter_shapes(_model(output_bias=output_bias))

        # Then: length and final descriptor exactly reflect that branch
        assert len(plan) == expected_length
        assert plan[-1].name.canonical_name == expected_final_name

    def should_publish_fresh_equal_plans_when_the_same_model_is_planned_twice(self) -> None:
        # Given: one immutable valid model configuration
        model = _model()

        # When: python_jax plans its shapes twice through the shared leaf
        first_plan = plan_parameter_shapes(model)
        second_plan = plan_parameter_shapes(model)

        # Then: two fresh immutable O(1)-memory plan values represent the same inventory
        assert first_plan == second_plan
        assert first_plan is not second_plan
        with pytest.raises(AttributeError, match="immutable"):
            _attempt_attribute_mutation(first_plan, "_model_configuration", model)

    @pytest.mark.parametrize(
        ("invalid_kind", "message"),
        (
            pytest.param("foreign", "exact ModelConfiguration", id="foreign"),
            pytest.param("forged", "incomplete forged", id="forged"),
            pytest.param("tampered", "block_count must be an integer", id="tampered"),
        ),
    )
    def should_refuse_with_the_shared_type_when_model_authority_is_invalid(
        self,
        invalid_kind: str,
        message: str,
    ) -> None:
        # Given: a foreign, forged, or hostilely mutated model configuration
        if invalid_kind == "foreign":
            model = cast(ModelConfiguration, object())
        elif invalid_kind == "forged":
            model = object.__new__(ModelConfiguration)
        else:
            model = _model()
            object.__setattr__(model, "block_count", 100_000_001)

        # When: python_jax revalidates the model before constructing any plan
        with pytest.raises(ModelConfigurationError, match=message) as captured:
            plan_parameter_shapes(model)

        # Then: no partial plan or engine-local refusal is published
        assert type(captured.value) is SharedModelConfigurationError

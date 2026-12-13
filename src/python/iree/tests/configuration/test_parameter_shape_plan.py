"""Focused GRAPH-001 tests for backend-free parameter-shape planning."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace

from kamerton_iree.configuration import (
    ConfigurationError,
    GraphParameterRole,
    ModelConfiguration,
    ParameterKind,
    ParameterName,
    ParameterShapeDescriptor,
    TensorShape,
    plan_parameter_shapes,
)


def _model_configuration(*, output_bias: bool = True) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=3,
        intermediate_width=4,
        block_count=2,
        output_width=5,
        output_bias=output_bias,
        rms_epsilon=1.0e-6,
    )


def _descriptor_tuple(
    descriptor: ParameterShapeDescriptor,
) -> tuple[str, tuple[int, ...], ParameterKind, GraphParameterRole, int | None]:
    return (
        descriptor.name.canonical_name,
        descriptor.shape.dimensions,
        descriptor.kind,
        descriptor.graph_role,
        descriptor.block_ordinal,
    )


_EXPECTED = (
    (
        "input_projection.weight",
        (3, 2),
        "matrix_weight",
        "input_projection_weight",
        None,
    ),
    (
        "blocks.00000000.normalization_scale",
        (3,),
        "normalization_scale",
        "block_normalization_scale",
        0,
    ),
    (
        "blocks.00000000.up_projection.weight",
        (4, 3),
        "matrix_weight",
        "block_up_projection_weight",
        0,
    ),
    (
        "blocks.00000000.gate_projection.weight",
        (4, 3),
        "matrix_weight",
        "block_gate_projection_weight",
        0,
    ),
    (
        "blocks.00000000.down_projection.weight",
        (3, 4),
        "matrix_weight",
        "block_down_projection_weight",
        0,
    ),
    (
        "blocks.00000001.normalization_scale",
        (3,),
        "normalization_scale",
        "block_normalization_scale",
        1,
    ),
    (
        "blocks.00000001.up_projection.weight",
        (4, 3),
        "matrix_weight",
        "block_up_projection_weight",
        1,
    ),
    (
        "blocks.00000001.gate_projection.weight",
        (4, 3),
        "matrix_weight",
        "block_gate_projection_weight",
        1,
    ),
    (
        "blocks.00000001.down_projection.weight",
        (3, 4),
        "matrix_weight",
        "block_down_projection_weight",
        1,
    ),
    (
        "final_normalization.normalization_scale",
        (3,),
        "normalization_scale",
        "final_normalization_scale",
        None,
    ),
    (
        "output_projection.weight",
        (5, 3),
        "matrix_weight",
        "output_projection_weight",
        None,
    ),
    (
        "output_projection.bias",
        (5,),
        "bias",
        "output_projection_bias",
        None,
    ),
)


class TestGraphParameterShapes(unittest.TestCase):
    def test_should_match_ordered_descriptors_when_output_bias_is_selected(self) -> None:
        # Given: the exact expected inventory for a validated two-block model.
        expected = _EXPECTED

        # When: iteration and indexed access derive the lazy plan independently.
        plan = plan_parameter_shapes(_model_configuration())
        observed = tuple(_descriptor_tuple(descriptor) for descriptor in plan)

        # Then: all fields, ordering, and repeated indexed values are exact.
        self.assertEqual(observed, expected)
        self.assertEqual(len(plan), len(expected))
        for logical_index, expected_descriptor in enumerate(expected):
            self.assertEqual(_descriptor_tuple(plan[logical_index]), expected_descriptor)
            self.assertEqual(plan[logical_index], plan[logical_index])

        without_bias = plan_parameter_shapes(_model_configuration(output_bias=False))
        self.assertEqual(len(without_bias), len(plan) - 1)
        self.assertEqual(
            tuple(_descriptor_tuple(descriptor) for descriptor in without_bias),
            expected[:-1],
        )

    def test_should_remain_constant_memory_when_maximum_depth_is_indexed(self) -> None:
        # Given: minimum-sized tensors at the protected maximum block count.
        maximum_model = ModelConfiguration(
            input_width=1,
            model_width=1,
            intermediate_width=1,
            block_count=100_000_000,
            output_width=1,
            output_bias=False,
            rms_epsilon=1.0e-6,
        )
        maximum_plan = plan_parameter_shapes(maximum_model)
        small_plan = plan_parameter_shapes(replace(maximum_model, block_count=1))

        # When: sparse boundary reads access the existing lazy maximum-depth plan.
        boundary_name = maximum_plan[400_000_000].name.canonical_name
        # Then: grammar and constant-memory storage stay exact.
        self.assertEqual(len(maximum_plan), 400_000_003)
        self.assertEqual(sys.getsizeof(maximum_plan), sys.getsizeof(small_plan))
        self.assertFalse(hasattr(maximum_plan, "__dict__"))
        self.assertEqual(
            boundary_name,
            "blocks.99999999.down_projection.weight",
        )
        self.assertEqual(
            maximum_plan[len(maximum_plan) - 1].name.canonical_name,
            "output_projection.weight",
        )

    def test_should_refuse_invalid_architecture_when_strong_model_is_constructed(self) -> None:
        # Given: adjacent model-field violations and exact overflowing dimensions.
        model = _model_configuration()
        invalid_changes = (
            {"input_width": 0},
            {"block_count": 100_000_001},
            {"output_bias": 1},
            {"rms_epsilon": float("inf")},
        )
        # When: strong model construction sees each invalid architecture field.
        # Then: exact typed refusals leave no malformed model.
        for changes in invalid_changes:
            with self.assertRaises(ConfigurationError):
                replace(model, **changes)

        with self.assertRaises(ConfigurationError):
            ModelConfiguration(
                input_width=2_147_483_647,
                model_width=2_147_483_647,
                intermediate_width=2_147_483_647,
                block_count=100_000_000,
                output_width=2_147_483_647,
                output_bias=True,
                rms_epsilon=1.0e-6,
            )

    def test_should_refuse_invalid_plan_arguments_when_plan_is_requested(self) -> None:
        # Given: a current strong architecture and foreign/absent index callers.
        model = _model_configuration()
        # When: planning or indexed lookup sees each adversarial value.
        # Then: foreign callers cannot fabricate a plan descriptor.
        with self.assertRaises(ConfigurationError):
            plan_parameter_shapes(object())  # type: ignore[arg-type]  # negative control: foreign model owner
        plan = plan_parameter_shapes(model)
        with self.assertRaises(IndexError):
            plan[len(plan)]
        with self.assertRaises(ConfigurationError):
            plan[True]
        self.assertEqual(plan[-1], plan[len(plan) - 1])
        self.assertEqual(tuple(plan[slice(0, 1)]), (plan[0],))

    def test_should_refuse_descriptor_relation_when_kind_and_role_disagree(self) -> None:
        # Given: the authentic output-weight name/shape but a contradictory bias kind.
        # When: direct descriptor construction sees the relationship mismatch.
        # Then: no contradictory inventory descriptor is admitted.
        with self.assertRaises(ConfigurationError):
            ParameterShapeDescriptor(
                name=ParameterName("output_projection.weight"),
                shape=TensorShape((5, 3)),
                kind="bias",
                graph_role="output_projection_weight",
                block_ordinal=None,
            )

    def test_should_refuse_non_model_fields_when_model_identity_is_constructed(
        self,
    ) -> None:
        # Given: the old misplaced workload/seed values, outside the architecture DTO.
        model = _model_configuration()
        cases = ({"loss_identity": "mean_squared_error"}, {"parameter_seed": -1}, {"batch_size": 7})
        # When: callers attempt to put those non-model fields back into the strong record.
        # Then: unsupported constructor fields refuse; no compatibility model dialect exists.
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(TypeError):
                replace(model, **changes)


if __name__ == "__main__":
    unittest.main()

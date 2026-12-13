"""Remaining constant-space and hostile-state controls for parameter-shape plans."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import cast

import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    ModelConfigurationError,
    ParameterName,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration import parameter_shapes as shape_plan_core


def _assign_attribute(value: object, name: str, replacement: object) -> None:
    setattr(value, name, replacement)


def _plan(*, input_width: int = 2) -> ParameterShapePlan:
    return plan_parameter_shapes(
        ModelConfiguration(
            input_width=input_width,
            model_width=2,
            intermediate_width=3,
            block_count=2,
            output_width=2,
            output_bias=True,
            rms_epsilon=1e-6,
        )
    )


class WhenParameterDescriptorRelationshipsAreClosed:
    def should_refuse_a_lexically_valid_name_outside_the_graph_registry(self) -> None:
        # Given: a valid descriptor whose name is replaced by an unregistered component
        descriptor = _plan()[0]

        # When: the complete descriptor rejoins name, role, kind, and shape
        # Then: general parameter-name syntax cannot bypass the GRAPH-001 roster
        with pytest.raises(ModelConfigurationError, match="outside the GRAPH-001 name grammar"):
            replace(descriptor, name=ParameterName("foreign.weight"))


class WhenTheLazyRootPlanReceivesGenericSequenceOperations:
    def should_refuse_mutation(self) -> None:
        # Given: one authenticated constant-space root plan
        plan = _plan()

        # When: a caller attempts mutation
        # Then: the root remains immutable
        with pytest.raises(AttributeError, match="immutable"):
            _assign_attribute(plan, "extra", object())

    @pytest.mark.parametrize(
        "hook",
        (
            pytest.param("reduce", id="reduce"),
            pytest.param("reduce-ex", id="reduce-ex"),
            pytest.param("get-state", id="get-state"),
        ),
    )
    def should_refuse_a_direct_persistence_hook(self, hook: str) -> None:
        # Given: one authenticated constant-space root plan
        plan = _plan()

        # When: one generic persistence hook is invoked
        # Then: the root remains deliberately non-persisted
        with pytest.raises(ModelConfigurationError, match="deliberately non-persisted"):
            if hook == "reduce":
                plan.__reduce__()
            elif hook == "reduce-ex":
                plan.__reduce_ex__(5)
            else:
                plan.__getstate__()

    @pytest.mark.parametrize(
        ("start", "stop"),
        (
            pytest.param(True, 3, id="boolean-start"),
            pytest.param(0, False, id="boolean-stop"),
            pytest.param(cast(int, object()), 3, id="foreign-start"),
            pytest.param(0, cast(int, object()), id="foreign-stop"),
        ),
    )
    def should_refuse_foreign_index_search_bounds(self, start: int, stop: int) -> None:
        # Given: an otherwise ordinary index search with one non-exact integer bound
        plan = _plan()

        # When: bounds are normalized for lazy iteration
        # Then: bools and foreign values cannot influence the searched range
        with pytest.raises(ModelConfigurationError, match="bounds must be exact integers"):
            plan.index(plan[0], start, stop)

    def should_raise_the_sequence_value_error_without_materializing(self) -> None:
        # Given: a descriptor that is valid but absent from a different graph plan
        plan = _plan()
        absent = _plan(input_width=3)[0]

        # When: lazy index search exhausts the complete sequence
        # Then: standard Sequence absence is reported
        with pytest.raises(ValueError, match="not in parameter shape sequence"):
            plan.index(absent)


class WhenLazyPlanSlicesAreTraversed:
    def should_iterate_in_reverse_without_materializing_the_root(self) -> None:
        # Given: one nontrivial lazy slice over an authenticated root
        selected = _plan()[1:8:2]
        forward = tuple(selected)

        # When: reverse iteration executes
        backward = tuple(reversed(selected))

        # Then: descriptor order remains exact
        assert backward == tuple(reversed(forward))

    def should_return_a_nested_lazy_slice(self) -> None:
        # Given: one nontrivial lazy slice over an authenticated root
        selected = _plan()[1:8:2]
        forward = tuple(selected)

        # When: a nested slice is selected
        nested = selected[1:]

        # Then: it traverses the selected suffix exactly
        assert tuple(nested) == forward[1:]

    @pytest.mark.parametrize(
        "deep",
        (
            pytest.param(False, id="shallow-copy"),
            pytest.param(True, id="deep-copy"),
        ),
    )
    def should_preserve_immutable_identity_when_copied(self, deep: bool) -> None:
        # Given: one immutable lazy slice
        selected = _plan()[1:8:2]

        # When: a shallow or deep generic copy is requested
        copied = copy.deepcopy(selected) if deep else copy.copy(selected)

        # Then: no duplicate representation is created
        assert copied is selected

    def should_refuse_mutation(self) -> None:
        # Given: one valid lazy slice
        selected = _plan()[1:4]

        # When: a caller attempts mutation
        # Then: the slice remains immutable
        with pytest.raises(AttributeError, match="immutable"):
            _assign_attribute(selected, "extra", object())

    @pytest.mark.parametrize(
        "hook",
        (
            pytest.param("reduce", id="reduce"),
            pytest.param("reduce-ex", id="reduce-ex"),
            pytest.param("get-state", id="get-state"),
        ),
    )
    def should_refuse_a_direct_persistence_hook(self, hook: str) -> None:
        # Given: one valid lazy slice
        selected = _plan()[1:4]

        # When: one generic persistence hook is invoked
        # Then: the slice remains deliberately non-persisted
        with pytest.raises(ModelConfigurationError, match="slices are non-persisted"):
            if hook == "reduce":
                selected.__reduce__()
            elif hook == "reduce-ex":
                selected.__reduce_ex__(5)
            else:
                selected.__getstate__()

    def should_refuse_a_foreign_index(self) -> None:
        # Given: one valid lazy slice
        selected = _plan()[1:4]

        # When: a bool is used as an index
        # Then: no foreign index can select a value
        with pytest.raises(ModelConfigurationError, match="exact integer or slice"):
            selected[True]

    @pytest.mark.parametrize(
        "index",
        (
            pytest.param(slice(True, None), id="boolean-start"),
            pytest.param(slice(None, False), id="boolean-stop"),
            pytest.param(slice(None, None, True), id="boolean-step"),
            pytest.param(slice(cast(int, object()), None), id="foreign-start"),
        ),
    )
    def should_refuse_foreign_nested_slice_bounds(self, index: slice) -> None:
        # Given: a valid lazy slice and one non-exact nested slice component
        selected = _plan()[1:4]

        # When: nested slicing validates its exact integer bounds
        # Then: the foreign component refuses
        with pytest.raises(ModelConfigurationError, match="bounds must be exact integers"):
            selected[index]


class WhenLazyPlanSliceStateIsForged:
    @pytest.mark.parametrize(
        "foreign_field",
        (
            pytest.param("plan", id="foreign-plan"),
            pytest.param("indices", id="foreign-indices"),
        ),
    )
    def should_refuse_invalid_construction(self, foreign_field: str) -> None:
        # Given: one constructor field carrying a foreign value
        slice_type = shape_plan_core._ParameterShapePlanSlice
        plan = cast(ParameterShapePlan, object()) if foreign_field == "plan" else _plan()
        indices = range(1) if foreign_field == "plan" else cast(range, object())

        # When: construction authenticates the internal state
        # Then: the invalid representation refuses
        with pytest.raises(ModelConfigurationError, match="invalid internal state"):
            slice_type(plan=plan, indices=indices)

    def should_refuse_incomplete_forged_state(self) -> None:
        # Given: an allocation lacking both required slots
        slice_type = shape_plan_core._ParameterShapePlanSlice
        incomplete = object.__new__(slice_type)

        # When: the first read authenticates internal state
        # Then: the incomplete representation refuses
        with pytest.raises(ModelConfigurationError, match="incomplete forged state"):
            len(incomplete)

    @pytest.mark.parametrize(
        ("indices", "message"),
        (
            pytest.param([1, 2], "invalid current state", id="foreign-range"),
            pytest.param(
                range(-1, 2),
                "escapes the complete root plan",
                id="escaped-range",
            ),
        ),
    )
    def should_refuse_mutated_current_state(self, indices: object, message: str) -> None:
        # Given: a valid slice mutated after construction to carry invalid indices
        selected = _plan()[1:3]
        object.__setattr__(selected, "_indices", indices)

        # When: the slice reauthenticates state before traversal
        # Then: the invalid representation refuses
        with pytest.raises(ModelConfigurationError, match=message):
            len(selected)

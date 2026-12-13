"""Hostile controls for the lazy plan's non-persisted value boundary."""

import copy
import operator
import pickle
from collections.abc import Callable
from typing import Never, cast

import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    ModelConfigurationError,
    ParameterShapePlan,
    plan_parameter_shapes,
)


def _model(*, block_count: int = 100_000_000) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=1,
        intermediate_width=1,
        block_count=block_count,
        output_width=1,
        output_bias=True,
        rms_epsilon=1e-6,
    )


def _forbid_iteration(_value: object) -> Never:
    raise AssertionError("non-persistence operation attempted descriptor enumeration")


def _assert_all_reads_refuse(plan: ParameterShapePlan) -> None:
    operations: tuple[Callable[[], object], ...] = (
        lambda: len(plan),
        lambda: plan[0],
        lambda: plan[0:1],
        lambda: next(iter(plan)),
        lambda: next(reversed(plan)),
        lambda: object() in plan,
        lambda: plan.count(object()),
        lambda: plan.index(object()),
        lambda: repr(plan),
        lambda: hash(plan),
        lambda: copy.copy(plan),
        lambda: copy.deepcopy(plan),
    )
    for operation in operations:
        with pytest.raises(ModelConfigurationError):
            operation()


class WhenAPlanCrossesGenericPythonValueOperations:
    def should_refuse_tuple_backing_and_revalidate_forged_current_state(self) -> None:
        # Given: tuple construction, an incomplete plan, and hostile retained model state
        tuple_plan_type = cast(type[tuple[object, ...]], ParameterShapePlan)

        # When: each value crosses a construction or read boundary
        # Then: tuple backing and every unauthenticated current state are refused
        with pytest.raises(TypeError):
            tuple.__new__(tuple_plan_type, (1, 1, 1, 100_000_001, 1, False))

        forged = object.__new__(ParameterShapePlan)
        with pytest.raises(ModelConfigurationError, match="incomplete forged"):
            len(forged)

        mutated = _model(block_count=1)
        object.__setattr__(mutated, "block_count", 100_000_001)
        for hostile in (object(), mutated):
            plan = plan_parameter_shapes(_model(block_count=1))
            object.__setattr__(plan, "_model_configuration", hostile)
            _assert_all_reads_refuse(plan)

    def should_keep_copy_pickle_concat_and_repeat_constant_at_the_maximum(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a root plan and lazy slice whose descriptor iteration is forbidden
        plan = plan_parameter_shapes(_model())
        lazy_slice = plan[1 : len(plan) - 1]
        monkeypatch.setattr(ParameterShapePlan, "__iter__", _forbid_iteration)
        monkeypatch.setattr(type(lazy_slice), "__iter__", _forbid_iteration)

        # When: generic copy, persistence, concatenation, and repetition operations are attempted
        # Then: identity copies stay constant-space and every persistence-like operation refuses
        for value in (plan, lazy_slice):
            assert copy.copy(value) is value
            assert copy.deepcopy(value) is value
            with pytest.raises(ModelConfigurationError, match="non-persisted"):
                pickle.dumps(value)
            with pytest.raises(ModelConfigurationError, match="non-persisted"):
                value.__getstate__()
            with pytest.raises(TypeError):
                operator.add(value, ())
            with pytest.raises(TypeError):
                operator.add((), value)
            with pytest.raises(TypeError):
                operator.mul(value, 1)
            with pytest.raises(TypeError):
                operator.mul(1, value)

"""Native reset construction, source-owner and device-port boundary controls."""

from collections.abc import Callable
from dataclasses import fields
from functools import partial
from typing import Any, cast

import pytest
from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_python_shared.optimizer.state.registry_capture import (
    RetainedParameterSourceCheck,
    parameter_snapshot_owners_match,
    parameter_snapshots_match,
    require_retained_parameter_source,
)
from kamerton_python_test_support.optimizer_inventory import capture_native_port_failure
from kamerton_python_test_support.reset_evidence import (
    reset_test_ports,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import (
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.optimizer import (
    OptimizerResetPorts,
    OptimizerStateError,
    OptimizerStateErrorCode,
    reset_state,
    reset_validation,
)
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.ports import (
    OptimizerParameterBinding,
    OptimizerParameterSnapshot,
)
from kamerton_jax.optimizer.reset_program_ports import (
    OptimizerResetProgramIdentity,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetParameterRequest,
)
from kamerton_jax.optimizer.state import (
    _OPTIMIZER_STATE_TYPES,
    Binary32MomentState,
    OptimizerParameterMomentState,
)
from optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    reset_material_provider,
    reset_request,
)
from optimizer.reset.test_optimizer_reset_contract import _current
from optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    OptimizerFixtureSettings,
    _fixture_view,
    optimizer_configuration,
)


class WhenRetainedResetSourcePoliciesAreExplicit:
    def should_distinguish_equivalent_metadata_from_exact_view_owner_retention(self) -> None:
        # Given: actual CPU admission creates a second view of the same immutable allocation.
        configuration = optimizer_configuration("adamw32")
        plan = plan_parameter_shapes(configuration.model_configuration)
        expected = FixedParameterSource().snapshot(plan)
        original = expected.bindings[0]
        readmitted = jax_backend.admit_array(
            jax_backend.logical_array(original.tensor_view),
            original.tensor_view.descriptor.transform,
        )
        observed = OptimizerParameterSnapshot(
            expected.parameter_generation_id,
            (
                OptimizerParameterBinding(original.descriptor, readmitted),
                *expected.bindings[1:],
            ),
        )
        refusal = partial(OptimizerStateError, OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED)
        assert readmitted is not original.tensor_view
        assert readmitted.descriptor == original.tensor_view.descriptor

        # When: the same captured metadata reaches each explicitly named retained-source policy.
        require_retained_parameter_source(
            expected,
            lambda: observed,
            RetainedParameterSourceCheck(parameter_snapshots_match, refusal),
        )
        with pytest.raises(OptimizerStateError) as rejected:
            require_retained_parameter_source(
                expected,
                lambda: observed,
                RetainedParameterSourceCheck(parameter_snapshot_owners_match, refusal),
            )

        # Then: metadata equivalence does not silently satisfy the exact-owner policy.
        assert rejected.value.code is OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED
        assert str(rejected.value) == "optimizer parameter source changed during reset"


class WhenResetMaterialConstructorFailureIsCaptured:
    def should_refuse_native_constructor_memory_exhaustion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the native pure DTO constructor fails after exact shape/digest capture.
        failure = MemoryError("native reset material allocation failed")

        def refuse_constructor(*_arguments: object) -> None:
            raise failure

        monkeypatch.setattr(
            reset_validation, "AuthenticatedResetTensorMaterial", refuse_constructor
        )

        # When: the existing reset capture wrapper constructs its host material.
        with pytest.raises(OptimizerStateError) as refused:
            reset_validation._snapshot_tensor_material("input_projection.weight", 0, 0, b"\0" * 4)

        # Then: allocation failure is a typed refusal, retaining the actual native cause.
        assert refused.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert (
            str(refused.value)
            == "authenticated optimizer reset material cannot form exact fp32 bytes"
        )
        assert refused.value.__cause__ is failure


class WhenNativeResetPortArgumentsFail:
    @pytest.mark.parametrize(
        "failure_type",
        (pytest.param(TypeError, id="type"), pytest.param(ValueError, id="value")),
    )
    def should_preserve_the_original_native_port_catch_scope(
        self, failure_type: type[Exception], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: fully authenticated native reset authority and a failing upload port.
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        request = reset_request(
            configuration, source.generation_id, current.neuron_reset_generation_ledger
        )
        ports = reset_test_ports(
            configuration,
            initialization_record_for,
            reset_material_provider,
            FixedResetOperations,
            OptimizerResetPorts,
        )
        failure = failure_type("injected malformed reset upload argument")
        # When: the existing public reset operation reaches that actual native port.
        refused = capture_native_port_failure(
            lambda: reset_state(configuration, source, current, request, ports),
            (FixedResetOperations, "upload_authenticated_state_view"),
            failure,
            monkeypatch,
            OptimizerStateError,
        )
        # Then: JAX preserves its typed device-operation normalization.
        assert type(refused) is OptimizerStateError
        assert refused.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert str(refused).startswith("optimizer reset material upload failed for ")
        assert refused.__cause__ is failure


class WhenResetBinary32StateProjectsReceipts:
    def should_project_receipt_outputs_and_refuse_non_binary32_moments_when_called(self) -> None:
        # Given: an adamw32 binary32 parameter state, a q8 state, and a real binary32 reset receipt.
        adamw32 = _current(optimizer_configuration("adamw32"), FixedParameterSource())
        q8_state = _current(
            optimizer_configuration(
                "hybrid_blockwise_adamw8bit",
                OptimizerFixtureSettings(model_width=64, intermediate_width=64),
            ),
            FixedParameterSource(),
        )
        previous_b32 = next(
            item
            for item in adamw32.optimizer_state.parameter_states
            if len(item.descriptor.shape.dimensions) == 2
        )
        assert isinstance(previous_b32.first_moment, Binary32MomentState)
        assert isinstance(previous_b32.second_moment, Binary32MomentState)
        request = ResetBinary32MomentsRequest(
            first_moment=previous_b32.first_moment.values.tensor_view,
            second_moment=previous_b32.second_moment.values.tensor_view,
            shape=previous_b32.descriptor.shape,
            axis=0,
            fixed_index=0,
        )
        receipt = FixedResetOperations().execute_optimizer_reset_program(request)
        updater = _OPTIMIZER_STATE_TYPES.reset_binary32_state(OptimizerParameterMomentState)
        q8_parameter = next(
            item
            for item in q8_state.optimizer_state.parameter_states
            if not isinstance(item.first_moment, Binary32MomentState)
        )

        # When: reset_binary32_state projects a binary32 pair and refuses a q8 pair.
        updated = updater(previous_b32, receipt)
        with pytest.raises(
            OptimizerStateError,
            match="optimizer reset binary32 moment pair changed representation",
        ) as refused:
            updater(q8_parameter, receipt)

        # Then: the binary32 pair reads receipt outputs 0 and 1, and q8 fails closed.
        assert updated.descriptor == previous_b32.descriptor
        assert isinstance(updated.first_moment, Binary32MomentState)
        assert isinstance(updated.second_moment, Binary32MomentState)
        assert updated.first_moment.values.tensor_view is receipt.tensor_views[0]
        assert updated.second_moment.values.tensor_view is receipt.tensor_views[1]
        assert refused.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH


class WhenResetRequestAxisIsInvalid:
    @pytest.mark.parametrize(
        "axis",
        (
            pytest.param(-1, id="negative"),
            pytest.param(2, id="out-of-range"),
            pytest.param(False, id="bool-false"),
            pytest.param(True, id="bool-true"),
            pytest.param(0.0, id="float-zero"),
            pytest.param(None, id="none"),
        ),
    )
    def should_refuse_non_exact_axis_for_all_slice_reset_requests(self, axis: object) -> None:
        # Given: valid rank-two views and shapes paired with axis=0 control and a bad axis.
        matrix = _fixture_view((2, 3), ElementDataType.FP32)
        reset_row = _fixture_view((3,), ElementDataType.FP32)
        code = _fixture_view((2, 3), ElementDataType.UINT8)
        scale = _fixture_view((1,), ElementDataType.FP32)
        codebook = _fixture_view((256,), ElementDataType.FP32)

        def _slice_builders(
            selected_axis: object,
        ) -> tuple[
            Callable[
                [],
                ResetParameterRequest
                | ResetBinary32MomentsRequest
                | ResetBlockwiseQ8MomentsRequest,
            ],
            ...,
        ]:
            axis_value = cast(Any, selected_axis)
            return (
                lambda: ResetParameterRequest(
                    parameter=matrix,
                    reset_values=reset_row,
                    shape=TensorShape((2, 3)),
                    axis=axis_value,
                    fixed_index=0,
                ),
                lambda: ResetBinary32MomentsRequest(
                    first_moment=matrix,
                    second_moment=matrix,
                    shape=TensorShape((2, 3)),
                    axis=axis_value,
                    fixed_index=0,
                ),
                lambda: ResetBlockwiseQ8MomentsRequest(
                    first_moment_code=code,
                    first_moment_scale=scale,
                    second_moment_code=code,
                    second_moment_scale=scale,
                    signed_codebook=codebook,
                    unsigned_codebook=codebook,
                    shape=TensorShape((2, 3)),
                    scale_shape=TensorShape((1,)),
                    axis=axis_value,
                    fixed_indices=(0,),
                    touched_blocks=(0,),
                ),
            )

        # When: constructing the exact same payloads with axis=0 and with the invalid axis.
        valid = tuple(build() for build in _slice_builders(0))
        refusals: list[str] = []
        for build in _slice_builders(axis):
            with pytest.raises(OptimizerDeviceOperationError) as refused:
                build()
            refusals.append(str(refused.value))

        # Then: axis=0 succeeds slot-only in written field order and every bad axis fails closed.
        assert tuple(req.program_identity for req in valid) == (
            OptimizerResetProgramIdentity.RESET_PARAMETER_ROW,
            OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW,
            OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW,
        )
        assert all(not hasattr(req, "__dict__") for req in valid)
        assert tuple(item.name for item in fields(ResetParameterRequest)) == (
            "parameter",
            "reset_values",
            "shape",
            "axis",
            "fixed_index",
        )
        assert refusals == ["optimizer reset axis must be 0 or 1"] * 3

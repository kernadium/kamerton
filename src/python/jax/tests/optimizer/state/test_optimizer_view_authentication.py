"""Native custody/refusal controls on CPU arrays; not ROCm qualification."""

from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_jax._internal import (
    jax_backend,
    optimizer_device_adapter,
    optimizer_reset_adapter,
    optimizer_step_adapter,
)
from kamerton_jax.configuration import TensorShape
from kamerton_jax.data_type import ElementDataType, TensorView, TensorViewError
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    OptimizerProgramOutputSpec,
    ParameterUpdateScalars,
)
from kamerton_jax.optimizer.reset_program_ports import (
    ResetCohortProductsRequest,
    ResetParameterRequest,
)
from optimizer.state.optimizer_state_test_support import _fixture_view

type Operation = Literal["program", "reset"]
type Mutation = Literal["none", "shape", "dtype", "input-alias", "device"]


def _request(operation: Operation) -> AdvanceCohortProductsRequest | ResetParameterRequest:
    anchor = _fixture_view((2, 2), ElementDataType.FP32)
    if operation == "program":
        return AdvanceCohortProductsRequest(
            first_beta_product=anchor,
            second_beta_product=_fixture_view((2, 2), ElementDataType.FP32),
            beta_one=0.5,
            beta_two=0.5,
        )
    return ResetParameterRequest(
        parameter=anchor,
        reset_values=_fixture_view((2,), ElementDataType.FP32),
        shape=TensorShape((2, 2)),
        axis=0,
        fixed_index=0,
    )


class WhenNativeCohortActivityIsExecuted:
    @pytest.mark.parametrize(
        "activity,expected_values",
        (
            pytest.param(CohortActivity(b""), (0.25, 0.25), id="private-default-all-active"),
            pytest.param(CohortActivity(b"\x01\x01"), (0.25, 0.25), id="explicit-all-active"),
            pytest.param(CohortActivity(b"\x01\x00"), (0.25, 0.5), id="explicit-frozen-cohort"),
        ),
    )
    def should_expand_private_default_and_preserve_explicit_frozen_products(
        self, activity: CohortActivity, expected_values: tuple[float, ...]
    ) -> None:
        # Given: actual CPU arrays with binary-exact products and native activity metadata.
        request = AdvanceCohortProductsRequest(
            first_beta_product=jax_backend.admit_host_array(np.full(2, 0.5, dtype=np.float32)),
            second_beta_product=jax_backend.admit_host_array(np.full(2, 0.5, dtype=np.float32)),
            beta_one=0.5,
            beta_two=0.5,
            cohort_activity=activity,
        )
        # When: the native adapter executes its actual JAX cohort callable on CPU.
        first_product, second_product, invalid = optimizer_step_adapter._execute_request(request)
        # Then: the retained label permits freezing; no rounding tolerance or GPU claim is used.
        expected = np.asarray(expected_values, dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(first_product), expected)
        np.testing.assert_array_equal(np.asarray(second_product), expected)
        assert not bool(invalid)
        assert request.program_identity.value == "advance_all_cohort_products"


class WhenNativeOptimizerParameterExtentsAreChecked:
    @pytest.mark.parametrize(
        "element_count,cohort_modulus,expected_refusal",
        (
            pytest.param(300, 5, False, id="complete-modulus-window"),
            pytest.param(300, 299, True, id="wrapped-maximum-not-final-offset"),
            pytest.param((1 << 31) - 1, 1, False, id="signed32-count-limit"),
            pytest.param(1 << 31, 1, True, id="above-signed32-count-limit"),
        ),
    )
    def should_check_all_selected_offsets_and_actual_native_count_limit(
        self, element_count: int, cohort_modulus: int, expected_refusal: bool
    ) -> None:
        # Given: real CPU views and native scalar/shape metadata; huge shapes allocate nothing.
        view = _fixture_view((1,), ElementDataType.FP32)
        products = _fixture_view((5,), ElementDataType.FP32)
        scalars = ParameterUpdateScalars(
            element_count=element_count,
            cohort_base=0,
            cohort_divisor=1,
            cohort_modulus=cohort_modulus,
            cohort_by_modulus=True,
            apply_weight_decay=False,
            learning_rate=0.125,
            beta_one=0.5,
            beta_two=0.5,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        )
        request = AdamW32ParameterRequest(
            parameter=view,
            gradient=view,
            first_moment=view,
            second_moment=view,
            first_beta_product=products,
            second_beta_product=products,
            shape=TensorShape((element_count,)),
            scalars=scalars,
        )
        # When: the actual native metadata seam checks the complete cohort window.
        if expected_refusal:
            with pytest.raises(OptimizerDeviceOperationError) as caught:
                optimizer_step_adapter._authenticate_parameter_extents(request)
            # Then: out-of-window/32-bit counts retain the established native refusal.
            assert str(caught.value) == (
                "optimizer program extents differ from their parameter/cohort signature"
            )
        else:
            optimizer_step_adapter._authenticate_parameter_extents(request)
            # Valid metadata at the limit is admitted without executing large arrays.
            assert request.shape.checked_element_count == element_count


class WhenNativeCohortResetOutputsAreChecked:
    def should_name_beta_products_and_preserve_the_unselected_product_on_cpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual resident product vectors and a selected cohort, not moment tensors.
        request = ResetCohortProductsRequest(
            first_beta_product=jax_backend.admit_host_array(np.full(2, 0.5, dtype=np.float32)),
            second_beta_product=jax_backend.admit_host_array(np.full(2, 0.25, dtype=np.float32)),
            shape=TensorShape((2,)),
            cohort_ordinals=(1,),
        )
        # When: the actual reset callable executes on CPU and exposes its native output roles.
        first, second, invalid = optimizer_reset_adapter._execute_request(request)
        # Then: only selected products become one, and roles describe those actual values.
        np.testing.assert_array_equal(np.asarray(first), np.asarray((0.5, 1.0), dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(second), np.asarray((0.25, 1.0), dtype=np.float32))
        assert not bool(invalid)
        assert tuple(spec.role for spec in request.output_specs) == (
            "first_beta_product",
            "second_beta_product",
        )
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            optimizer_reset_adapter._authenticate_outputs(
                request,
                request.first_beta_product,
                (jnp.zeros((2,), dtype=jnp.uint8), second),
            )
        assert str(caught.value) == (
            "optimizer reset output first_beta_product differs from its fresh signature"
        )

    @pytest.mark.parametrize(
        "role,shape,dtype,message",
        (
            pytest.param(
                "",
                TensorShape((1,)),
                ElementDataType.FP32,
                "optimizer program output role must be nonempty",
                id="empty-role",
            ),
            pytest.param(
                "parameter",
                (1,),
                ElementDataType.FP32,
                "optimizer program output shape must be exact",
                id="foreign-shape",
            ),
            pytest.param(
                "parameter",
                TensorShape((1,)),
                ElementDataType.BF16,
                "optimizer program output dtype is unsupported",
                id="unsupported-dtype",
            ),
        ),
    )
    def should_refuse_invalid_reset_output_metadata_at_native_construction(
        self, role: str, shape: object, dtype: ElementDataType, message: str
    ) -> None:
        # Given: one adjacent malformed role/shape/dtype of the actual reset output spec.
        # When: the native validated specification is constructed, not a facade stand-in.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            OptimizerProgramOutputSpec(
                role=role, shape=cast(TensorShape, shape), element_dtype=dtype
            )
        # Then: reset specifications use the same exact metadata refusal as step programs.
        assert str(caught.value) == message


class WhenNativeOptimizerOutputViewsAreAuthenticated:
    @pytest.mark.parametrize(
        "operation",
        (pytest.param("program", id="step"), pytest.param("reset", id="reset")),
    )
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("none", id="fresh-exact"),
            pytest.param("shape", id="wrong-shape"),
            pytest.param("dtype", id="wrong-dtype"),
            pytest.param("input-alias", id="input-alias"),
            pytest.param("device", id="non-rocm-device"),
        ),
    )
    def should_retain_native_signature_and_message_when_output_is_admitted(
        self, monkeypatch: pytest.MonkeyPatch, operation: Operation, mutation: Mutation
    ) -> None:
        # Given: actual CPU arrays/views; only device selection is a structural stand-in.
        request = _request(operation)
        anchor = request.input_views[0]
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: mutation != "device")
        shape = (2, 3) if mutation == "shape" else (2, 2)
        dtype = jnp.uint8 if mutation == "dtype" else jnp.float32
        outputs = tuple(jnp.zeros(shape, dtype=dtype) for _spec in request.output_specs)
        if mutation == "input-alias":
            outputs = (jax_backend.logical_array(anchor), *outputs[1:])

        # When: the actual step/reset wrapper calls the common native admission body.
        def authenticate() -> tuple[TensorView, ...]:
            if isinstance(request, AdvanceCohortProductsRequest):
                return optimizer_step_adapter._authenticate_outputs(request, anchor, outputs)
            return optimizer_reset_adapter._authenticate_outputs(request, anchor, outputs)

        # Then: successful views retain shape/dtype/custody; refusals retain exact native text.
        if mutation == "none":
            views = authenticate()
            assert len(views) == len(request.output_specs)
            assert all(view.descriptor.element_dtype is ElementDataType.FP32 for view in views)
            assert all(view.descriptor.shape_dimensions == (2, 2) for view in views)
            assert len({view.descriptor.storage_identity for view in views}) == len(views)
        else:
            with pytest.raises(OptimizerDeviceOperationError) as caught:
                authenticate()
            assert str(caught.value) == (
                f"optimizer {operation} output {request.output_specs[0].role} "
                "differs from its fresh signature"
            )

    def should_refuse_output_alias_when_two_step_roles_share_one_native_array(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an actual cohort request and one actual array reused by both output roles.
        request = cast(AdvanceCohortProductsRequest, _request("program"))
        anchor = request.input_views[0]
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        output = jnp.zeros((2, 2), dtype=jnp.float32)
        # When: the second native output is admitted after the first occupies its storage.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            optimizer_step_adapter._authenticate_outputs(request, anchor, (output, output))
        # Then: the second role refuses without changing its original message.
        assert str(caught.value) == (
            "optimizer program output second_beta_product differs from its fresh signature"
        )


class WhenNativeOptimizerInputViewsAreAuthenticated:
    def should_refuse_tampered_binding_before_device_addressing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an admitted view whose opaque native owner was replaced after admission.
        view = _fixture_view((2, 2), ElementDataType.FP32)
        replacement = _fixture_view((2, 2), ElementDataType.FP32)
        object.__setattr__(
            view, "_TensorView__backend_binding", jax_backend.logical_array(replacement)
        )

        def forbid_addressing(*_views: TensorView) -> bool:
            raise AssertionError("tampered input reached device addressing")

        monkeypatch.setattr(jax_backend, "same_device", forbid_addressing)
        monkeypatch.setattr(jax_backend, "is_rocm_device", forbid_addressing)
        # When: the actual optimizer input boundary reauthenticates the retained view.
        with pytest.raises(TensorViewError) as refused:
            optimizer_device_adapter._authenticate_program_inputs(
                ((view, TensorShape((2, 2)), ElementDataType.FP32),), "invalid optimizer input"
            )
        # Then: the original custody refusal wins before either device predicate runs.
        assert str(refused.value) == "live JAX allocation differs from its admitted descriptor"

    @pytest.mark.parametrize(
        "operation",
        (pytest.param("program", id="step"), pytest.param("reset", id="reset")),
    )
    def should_preserve_authentication_order_when_input_storage_aliases(
        self, monkeypatch: pytest.MonkeyPatch, operation: Operation
    ) -> None:
        # Given: an actual native view listed twice with an otherwise exact signature.
        view = _fixture_view((2, 2), ElementDataType.FP32)
        observed: list[TensorView] = []
        authenticate = jax_backend.reauthenticate_view

        def observe(value: TensorView) -> None:
            observed.append(value)
            authenticate(value)

        monkeypatch.setattr(jax_backend, "reauthenticate_view", observe)
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        signature = (view, TensorShape((2, 2)), ElementDataType.FP32)
        message = f"optimizer {operation} input differs from its authenticated signature"
        # When: common native input authentication reaches the second aliased view.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            optimizer_device_adapter._authenticate_program_inputs((signature, signature), message)
        # Then: both bindings are reauthenticated in order before the exact native refusal.
        assert observed == [view, view]
        assert str(caught.value) == message

    @pytest.mark.parametrize(
        "message",
        (
            pytest.param("optimizer device allocation differs from its exact request", id="fill"),
            pytest.param("optimizer state upload differs from its exact request", id="upload"),
        ),
    )
    def should_preserve_allocation_refusal_when_result_aliases_its_anchor(
        self, monkeypatch: pytest.MonkeyPatch, message: str
    ) -> None:
        # Given: actual native anchor storage, which a fresh fill/upload must not reuse.
        anchor = _fixture_view((2, 2), ElementDataType.FP32)
        array: jax.Array = jax_backend.logical_array(anchor)
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        # When: the shared native allocation body observes the original anchor's storage.
        with pytest.raises(OptimizerDeviceOperationError) as caught:
            optimizer_device_adapter._admit_fresh_state_array(
                array, anchor, TensorShape((2, 2)), ElementDataType.FP32, message
            )
        # Then: each existing operation retains its exact original native error text.
        assert str(caught.value) == message

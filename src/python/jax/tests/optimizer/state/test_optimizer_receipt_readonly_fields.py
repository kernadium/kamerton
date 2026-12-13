"""CPU receipt identity/immutability controls; native construction authority remains local."""

from collections.abc import Callable
from functools import partial
from typing import Literal

import pytest
from kamerton_python_shared.optimizer.program.receipts import (
    DownloadedPayloadReceipt,
    MaterializedViewReceipt,
)

from kamerton_jax.configuration import TensorShape
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.optimizer import ports, program_ports, reset_program_ports
from optimizer.state.optimizer_state_test_support import _fixture_view

type ReceiptKind = Literal["allocation", "download", "upload", "step", "reset"]
type NativeReceipt = (
    ports.MaterializedUniformViewReceipt
    | ports.DownloadedStateViewReceipt
    | ports.UploadedStateViewReceipt
    | program_ports.ExecutedOptimizerProgramReceipt
    | reset_program_ports.ExecutedOptimizerResetProgramReceipt
)
type NativeRequest = (
    ports.MaterializeUniformViewRequest
    | ports.DownloadStateViewRequest
    | ports.UploadStateViewRequest
    | program_ports.AdvanceCohortProductsRequest
    | reset_program_ports.ResetParameterRequest
)

_RECEIPT_KINDS = (
    pytest.param("allocation", id="allocation"),
    pytest.param("download", id="download"),
    pytest.param("upload", id="upload"),
    pytest.param("step", id="step"),
    pytest.param("reset", id="reset"),
)


def _receipt(kind: ReceiptKind) -> tuple[NativeReceipt, NativeRequest]:
    anchor = _fixture_view((2, 2), ElementDataType.FP32)
    view = _fixture_view((2, 2), ElementDataType.FP32)
    shape = TensorShape((2, 2))
    if kind == "allocation":
        allocation = ports.MaterializeUniformViewRequest(
            device_anchor=anchor,
            shape=shape,
            byte_extent=16,
            element_dtype=ElementDataType.FP32,
            fill_storage_bits=0,
        )
        return ports._complete_uniform_view(allocation, view, object()), allocation
    if kind == "download":
        download = ports.DownloadStateViewRequest(
            tensor_view=view,
            shape=shape,
            byte_extent=16,
            element_dtype=ElementDataType.FP32,
            purpose="optimizer_state_checkpoint",
        )
        return ports._complete_download(download, bytes(16)), download
    if kind == "upload":
        upload = ports.UploadStateViewRequest(
            device_anchor=anchor,
            payload=bytes(16),
            shape=shape,
            byte_extent=16,
            element_dtype=ElementDataType.FP32,
            purpose="optimizer_state_checkpoint",
        )
        return ports._complete_upload(upload, view, object()), upload
    if kind == "step":
        request = program_ports.AdvanceCohortProductsRequest(
            first_beta_product=anchor,
            second_beta_product=_fixture_view((2, 2), ElementDataType.FP32),
            beta_one=0.5,
            beta_two=0.5,
        )
        return (
            program_ports._complete_optimizer_program(
                request,
                (view, _fixture_view((2, 2), ElementDataType.FP32)),
                (object(), object()),
            ),
            request,
        )
    reset = reset_program_ports.ResetParameterRequest(
        parameter=anchor,
        reset_values=_fixture_view((2,), ElementDataType.FP32),
        shape=shape,
        axis=0,
        fixed_index=0,
    )
    return (
        reset_program_ports._complete_optimizer_reset_program(reset, (view,), (object(),)),
        reset,
    )


class WhenNativeOptimizerReceiptsInheritReadOnlyFields:
    @pytest.mark.parametrize(
        "kind", _RECEIPT_KINDS, ids=("allocation", "download", "upload", "step", "reset")
    )
    def should_retain_exact_native_refusal_when_completion_mutation_is_attempted(
        self, kind: ReceiptKind
    ) -> None:
        # Given: one actual CPU-view receipt completed by its unchanged native sealing function.
        receipt, request = _receipt(kind)

        # When: a caller tries to mutate the inherited completion field.
        with pytest.raises(AttributeError) as caught:
            receipt._completed = False

        # Then: exact native refusal text and the sealed stored field are unchanged.
        assert (
            str(caught.value)
            == {
                "allocation": "MaterializedUniformViewReceipt is immutable",
                "download": "DownloadedStateViewReceipt is immutable",
                "upload": "UploadedStateViewReceipt is immutable",
                "step": "ExecutedOptimizerProgramReceipt is immutable",
                "reset": "ExecutedOptimizerResetProgramReceipt is immutable",
            }[kind]
        )
        assert receipt.completed is True
        assert type(receipt).__module__.startswith("kamerton_jax.optimizer.")
        if isinstance(receipt, ports.UploadedStateViewReceipt):
            assert isinstance(request, ports.UploadStateViewRequest)
            assert receipt.request_identity is request.request_identity
            assert not hasattr(receipt, "_request")
            assert not hasattr(receipt, "_payload")
        else:
            assert receipt.request is request
        if isinstance(receipt, ports.DownloadedStateViewReceipt):
            assert receipt.payload == bytes(16)
        elif isinstance(
            receipt,
            (
                program_ports.ExecutedOptimizerProgramReceipt,
                reset_program_ports.ExecutedOptimizerResetProgramReceipt,
            ),
        ):
            assert len(receipt.tensor_views) == len(receipt.request.output_specs)


class WhenCommonCompletionReceivesAnUnsealedToken:
    @pytest.mark.parametrize(
        "kind", _RECEIPT_KINDS, ids=("allocation", "download", "upload", "step", "reset")
    )
    def should_refuse_valid_operands_without_the_native_construction_authority(
        self, kind: ReceiptKind
    ) -> None:
        # Given: valid native operands retained by an actual completed CPU receipt.
        receipt, request = _receipt(kind)
        foreign_token = object()
        completion: Callable[[], object]
        complete: Callable[..., object] = type(receipt)._complete
        if isinstance(receipt, ports.DownloadedStateViewReceipt):
            completion = partial(complete, receipt.request, receipt.payload, foreign_token)
        elif isinstance(
            receipt, (ports.MaterializedUniformViewReceipt, ports.UploadedStateViewReceipt)
        ):
            completion = partial(complete, request, receipt.tensor_view, object(), foreign_token)
        else:
            completion = partial(
                complete,
                receipt.request,
                receipt.tensor_views,
                tuple(object() for _ in receipt.tensor_views),
                foreign_token,
            )

        # When: the inherited completion operation receives only an unrelated token.
        with pytest.raises(TypeError) as caught:
            completion()

        # Then: shared operation bodies cannot manufacture native sealing authority.
        assert (
            str(caught.value)
            == {
                "allocation": "uniform-view receipts are completed only by the adapter",
                "download": "download receipts are completed only by the adapter",
                "upload": "upload receipts are completed only by the adapter",
                "step": "optimizer program receipts are completed only by an engine adapter",
                "reset": "optimizer reset receipts are completed only by an engine adapter",
            }[kind]
        )
        assert receipt.completed is True


class WhenASealedViewReceiptIsHeld:
    @pytest.mark.parametrize("kind", ("allocation", "upload"), ids=("allocation", "upload"))
    def should_refuse_inherited_field_rebinding_and_preserve_sealed_results(
        self, kind: ReceiptKind
    ) -> None:
        # Given: one native sealed view receipt and its retained result fields.
        receipt, _ = _receipt(kind)
        assert isinstance(
            receipt, (ports.MaterializedUniformViewReceipt, ports.UploadedStateViewReceipt)
        )
        retained_view, retained_owner = receipt.tensor_view, receipt._lifetime_owner

        # When: a caller invokes an unsealed receipt mutation attribute.
        with pytest.raises(AttributeError) as caught:
            receipt._retain_completed_view(  # type: ignore[union-attr] # negative control: absent
                object(), None
            )

        # Then: there is no unsealed receipt mutation path and all results stay exact.
        assert (
            str(caught.value)
            == {
                "allocation": "'MaterializedUniformViewReceipt' object has no attribute "
                "'_retain_completed_view'",
                "upload": "'UploadedStateViewReceipt' object has no attribute "
                "'_retain_completed_view'",
            }[kind]
        )
        assert receipt.tensor_view is retained_view
        assert receipt._lifetime_owner is retained_owner
        assert receipt.completed is True
        assert not hasattr(receipt, "_retain_view")
        assert not hasattr(receipt, "__dict__")


class WhenStorageReceiptDeclarationsAreMalformed:
    def should_refuse_missing_tokens_and_mismatched_storage_boundaries(self) -> None:
        # Given: valid native request/view types and one request lacking a completion error.
        token = object()

        class _NoErrorRequest:
            pass

        # When: malformed concrete or abstract receipt declarations are evaluated.
        # Then: class creation fails closed with TypeError on every contract violation.
        with pytest.raises(TypeError, match="accept_token"):

            class _MissingToken(
                MaterializedViewReceipt[ports.MaterializeUniformViewRequest, TensorView]
            ):
                __slots__ = ()

        with pytest.raises(TypeError, match="abstract optimizer receipt base"):

            class _AbstractWithToken[Request](
                DownloadedPayloadReceipt[Request], accept_token=lambda candidate: candidate is token
            ):
                __slots__ = ()

        with pytest.raises(TypeError, match="view type must match its request boundary"):

            class _WrongView(
                MaterializedViewReceipt[ports.MaterializeUniformViewRequest, str],
                accept_token=lambda candidate: candidate is token,
            ):
                __slots__ = ()

        with pytest.raises(TypeError, match="completion error class"):

            class _MissingError(
                DownloadedPayloadReceipt[_NoErrorRequest],
                accept_token=lambda candidate: candidate is token,
            ):
                __slots__ = ()

        with pytest.raises(TypeError, match="concrete request and view types"):

            class _UnboundRequest(
                DownloadedPayloadReceipt,  # type: ignore[type-arg] # negative control: unbound
                accept_token=lambda candidate: candidate is token,
            ):
                __slots__ = ()


class WhenStepProgramRequestsNameTheirIdentities:
    def should_pin_all_three_step_program_identities_and_output_specs(self) -> None:
        # Given: valid JAX tensor views, shapes, and scalars for all three step request classes.
        products = _fixture_view((2,), ElementDataType.FP32)
        param = _fixture_view((4,), ElementDataType.FP32)
        code = _fixture_view((4,), ElementDataType.UINT8)
        scale = _fixture_view((1,), ElementDataType.FP32)
        scalars = program_ports.ParameterUpdateScalars(
            element_count=4,
            cohort_base=0,
            cohort_divisor=1,
            cohort_modulus=1,
            cohort_by_modulus=False,
            apply_weight_decay=True,
            learning_rate=0.0009765625,
            beta_one=0.875,
            beta_two=0.9990234375,
            optimizer_epsilon=0.0009765625,
            weight_decay=0.0078125,
        )

        # When: constructing all three closed python_jax step program requests.
        advance = program_ports.AdvanceCohortProductsRequest(
            first_beta_product=products,
            second_beta_product=products,
            beta_one=0.875,
            beta_two=0.9990234375,
        )
        adamw = program_ports.AdamW32ParameterRequest(
            parameter=param,
            gradient=param,
            first_moment=param,
            second_moment=param,
            first_beta_product=products,
            second_beta_product=products,
            shape=TensorShape((4,)),
            scalars=scalars,
        )
        hybrid = program_ports.HybridBlockwiseParameterRequest(
            parameter=param,
            gradient=param,
            first_moment_code=code,
            first_moment_scale=scale,
            second_moment_code=code,
            second_moment_scale=scale,
            first_beta_product=products,
            second_beta_product=products,
            shape=TensorShape((4,)),
            scale_shape=TensorShape((1,)),
            scalars=scalars,
        )

        # Then: each request exposes its exact named OptimizerProgramIdentity and output roles.
        assert (
            advance.program_identity
            is program_ports.OptimizerProgramIdentity.ADVANCE_ALL_COHORT_PRODUCTS
        )
        assert adamw.program_identity is program_ports.OptimizerProgramIdentity.ADAMW32_PARAMETER
        assert (
            hybrid.program_identity
            is program_ports.OptimizerProgramIdentity.HYBRID_BLOCKWISE_PARAMETER
        )
        assert tuple(spec.role for spec in advance.output_specs) == (
            "first_beta_product",
            "second_beta_product",
        )
        assert tuple(spec.role for spec in adamw.output_specs) == (
            "parameter",
            "first_moment",
            "second_moment",
        )
        assert tuple(spec.role for spec in hybrid.output_specs) == (
            "parameter",
            "first_moment_code",
            "first_moment_scale",
            "second_moment_code",
            "second_moment_scale",
        )
        assert all(not hasattr(req, "__dict__") for req in (advance, adamw, hybrid))

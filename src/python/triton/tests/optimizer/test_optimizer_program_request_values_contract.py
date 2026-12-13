"""Given/When/Then contracts for the optimizer's statically named device-program requests.

The three Triton optimizer programs (cohort-product advance, AdamW32 and hybrid blockwise updates)
are requested through optimizer-owned values that authenticate every scalar, view and cohort
bit at construction and name their exact fresh outputs. These tests construct each value with
one malformed field and assert the exact refusal, then check each program's declared outputs and
the sealed completion receipt.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from kamerton_python_shared.optimizer.program.input_signatures import (
    require_optimizer_parameter_extents,
)
from kamerton_python_shared.optimizer.program.metadata import ValidatedProgramOutputSpecFields
from kamerton_python_shared.optimizer.program.receipts import (
    ExecutedUpdateProgramReceipt,
    request_union_members,
)
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    ExecutedOptimizerProgramReceipt,
    HybridBlockwiseParameterRequest,
    OptimizerProgramIdentity,
    OptimizerProgramOutputSpec,
    OptimizerProgramRequest,
    ParameterUpdateScalars,
    _complete_optimizer_program,
)

_FORGED: Any = ("forged",)
_OWNER = object()


def _view(count: int = 4, dtype: torch.dtype = torch.float32) -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros((count,), dtype=dtype))


def _scalars(**changes: object) -> ParameterUpdateScalars:
    fields: dict[str, Any] = {
        "element_count": 4,
        "cohort_base": 0,
        "cohort_divisor": 4,
        "cohort_modulus": 2,
        "cohort_by_modulus": False,
        "apply_weight_decay": True,
        "learning_rate": 0.0009765625,
        "beta_one": 0.875,
        "beta_two": 0.9990234375,
        "optimizer_epsilon": 0.0000019073486328125,
        "weight_decay": 0.0078125,
    }
    return ParameterUpdateScalars(**{**fields, **changes})


def _advance(**changes: object) -> AdvanceCohortProductsRequest:
    fields: dict[str, Any] = {
        "first_beta_product": _view(2),
        "second_beta_product": _view(2),
        "beta_one": 0.875,
        "beta_two": 0.9990234375,
        "cohort_activity": CohortActivity(b"\x01\x00"),
    }
    return AdvanceCohortProductsRequest(**{**fields, **changes})


def _adamw(**changes: object) -> AdamW32ParameterRequest:
    fields: dict[str, Any] = {
        "parameter": _view(),
        "gradient": _view(),
        "first_moment": _view(),
        "second_moment": _view(),
        "first_beta_product": _view(2),
        "second_beta_product": _view(2),
        "shape": TensorShape((4,)),
        "scalars": _scalars(),
        "cohort_activity": CohortActivity(b"\x01\x01"),
    }
    return AdamW32ParameterRequest(**{**fields, **changes})


def _hybrid(**changes: object) -> HybridBlockwiseParameterRequest:
    fields: dict[str, Any] = {
        "parameter": _view(),
        "gradient": _view(),
        "first_moment_code": _view(4, torch.uint8),
        "first_moment_scale": _view(1),
        "second_moment_code": _view(4, torch.uint8),
        "second_moment_scale": _view(1),
        "first_beta_product": _view(2),
        "second_beta_product": _view(2),
        "shape": TensorShape((4,)),
        "scale_shape": TensorShape((1,)),
        "scalars": _scalars(),
        "cohort_activity": CohortActivity(b"\x00\x01"),
    }
    return HybridBlockwiseParameterRequest(**{**fields, **changes})


class WhenAProgramRequestIsConstructed:
    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                lambda: OptimizerProgramOutputSpec(
                    role="", shape=TensorShape((4,)), element_dtype=ElementDataType.FP32
                ),
                "optimizer program output role must be nonempty",
                id="output-empty-role",
            ),
            pytest.param(
                lambda: OptimizerProgramOutputSpec(
                    role="parameter", shape=_FORGED, element_dtype=ElementDataType.FP32
                ),
                "optimizer program output shape must be exact",
                id="output-forged-shape",
            ),
            pytest.param(
                lambda: OptimizerProgramOutputSpec(
                    role="parameter", shape=TensorShape((4,)), element_dtype=ElementDataType.BF16
                ),
                "optimizer program output dtype is unsupported",
                id="output-bf16",
            ),
            pytest.param(
                lambda: _scalars(element_count=0),
                "optimizer program scalar extents are invalid",
                id="scalars-zero-elements",
            ),
            pytest.param(
                lambda: _scalars(cohort_by_modulus=1),
                "optimizer program predicates must be booleans",
                id="scalars-integer-predicate",
            ),
            pytest.param(
                lambda: _scalars(learning_rate=float("nan")),
                "optimizer program values must be finite floats",
                id="scalars-nan-rate",
            ),
            pytest.param(
                lambda: _scalars(beta_one=1),
                "optimizer program values must be finite floats",
                id="scalars-integer-beta",
            ),
            pytest.param(
                lambda: _scalars(learning_rate=0.1),
                "optimizer program values must be exact binary32",
                id="scalars-inexact-rate",
            ),
            pytest.param(
                lambda: _scalars(learning_rate=1e39),
                "optimizer program values must be exact binary32",
                id="scalars-binary32-overflow",
            ),
            pytest.param(
                lambda: _scalars(beta_one=1.0),
                "optimizer program values are outside OPT-STATE-001",
                id="scalars-unit-beta",
            ),
            pytest.param(
                lambda: _advance(first_beta_product=_FORGED),
                "cohort products must be exact TensorViews",
                id="advance-forged-product",
            ),
            pytest.param(
                lambda: _advance(cohort_activity=CohortActivity(b"\x01")),
                "cohort activity must contain one exact bit per cohort",
                id="advance-short-activity",
            ),
            pytest.param(
                lambda: _advance(cohort_activity=CohortActivity(b"")),
                "cohort activity must contain one exact bit per cohort",
                id="advance-empty-activity",
            ),
            pytest.param(
                lambda: _advance(beta_one=float("inf")),
                "cohort-product beta values must be finite floats",
                id="advance-infinite-beta",
            ),
            pytest.param(
                lambda: _advance(beta_two=0.1),
                "cohort-product beta values are outside OPT-STATE-001",
                id="advance-inexact-beta",
            ),
            pytest.param(
                lambda: _adamw(shape=(4,)),
                "AdamW32 request metadata must use exact types",
                id="adamw-tuple-shape",
            ),
            pytest.param(
                lambda: _adamw(gradient=_FORGED),
                "AdamW32 request inputs must be exact TensorViews",
                id="adamw-forged-gradient",
            ),
            pytest.param(
                lambda: _hybrid(scale_shape=(1,)),
                "hybrid request metadata must use exact types",
                id="hybrid-tuple-scale-shape",
            ),
            pytest.param(
                lambda: _hybrid(first_moment_code=_FORGED),
                "hybrid request inputs must be exact TensorViews",
                id="hybrid-forged-code",
            ),
            pytest.param(
                lambda: _complete_optimizer_program(_advance(), (_view(2),), (_OWNER,)),
                "completed optimizer program outputs are invalid",
                id="completion-missing-output",
            ),
            pytest.param(
                lambda: _complete_optimizer_program(
                    _advance(), (_view(2), _view(2)), (_OWNER, None)
                ),
                "completed optimizer program outputs are invalid",
                id="completion-without-owner",
            ),
        ),
    )
    def should_refuse_a_value_with_one_malformed_field(
        self, build: Callable[[], object], message: str
    ) -> None:
        # Given: one program value built with one malformed field
        construction = build

        # When: it is constructed
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            construction()

        # Then: the exact program rule is refused
        assert str(refused.value) == message


class WhenAProgramRequestNamesItsOutputs:
    @pytest.mark.parametrize(
        ("build", "identity", "outputs"),
        (
            pytest.param(
                _advance,
                OptimizerProgramIdentity.ADVANCE_COHORT_PRODUCTS,
                (
                    ("first_beta_product", (2,), ElementDataType.FP32),
                    ("second_beta_product", (2,), ElementDataType.FP32),
                ),
                id="advance-cohort-products",
            ),
            pytest.param(
                _adamw,
                OptimizerProgramIdentity.ADAMW32_PARAMETER,
                (
                    ("parameter", (4,), ElementDataType.FP32),
                    ("first_moment", (4,), ElementDataType.FP32),
                    ("second_moment", (4,), ElementDataType.FP32),
                ),
                id="adamw32-parameter",
            ),
            pytest.param(
                _hybrid,
                OptimizerProgramIdentity.HYBRID_BLOCKWISE_PARAMETER,
                (
                    ("parameter", (4,), ElementDataType.FP32),
                    ("first_moment_code", (4,), ElementDataType.UINT8),
                    ("first_moment_scale", (1,), ElementDataType.FP32),
                    ("second_moment_code", (4,), ElementDataType.UINT8),
                    ("second_moment_scale", (1,), ElementDataType.FP32),
                ),
                id="hybrid-blockwise-parameter",
            ),
        ),
    )
    def should_name_its_program_and_exact_fresh_outputs(
        self,
        build: Callable[[], Any],
        identity: OptimizerProgramIdentity,
        outputs: tuple[tuple[str, tuple[int, ...], ElementDataType], ...],
    ) -> None:
        # Given: one well-formed request of a statically named program
        request = build()

        # When: its program identity and output specifications are read
        declared = tuple(
            (spec.role, spec.shape.dimensions, spec.element_dtype) for spec in request.output_specs
        )

        # Then: the program and every fresh output are exactly the declared ones on a slotted value
        assert (request.program_identity, declared) == (identity, outputs)
        assert not hasattr(request, "__dict__")

    def should_seal_complete_outputs_in_an_immutable_receipt(self) -> None:
        # Given: a cohort-product request and one fresh view per declared output
        request, outputs = _advance(), (_view(2), _view(2))

        # When: the adapter seals the execution, and a caller tries to reopen the receipt
        receipt = _complete_optimizer_program(request, outputs, (_OWNER, _OWNER))
        with pytest.raises(AttributeError) as refused:
            receipt._completed = False

        # Then: the receipt holds exactly those outputs and stays completed
        assert (receipt.request, receipt.tensor_views, receipt.completed) == (
            request,
            outputs,
            True,
        )
        assert str(refused.value) == "ExecutedOptimizerProgramReceipt is immutable"

    def should_refuse_a_receipt_created_outside_the_adapter_seal(self) -> None:
        # Given: a well-formed request and an arbitrary construction token
        request = _advance()

        # When: a receipt is constructed directly
        with pytest.raises(TypeError) as refused:
            ExecutedOptimizerProgramReceipt(request, (), (), object())

        # Then: only the adapter completion function can create one
        assert str(refused.value) == (
            "optimizer program receipts are completed only by an engine adapter"
        )

    def should_keep_inherited_program_completion_bound_to_the_native_seal(self) -> None:
        # Given: admitted product operands and one exact view and owner per declared output.
        request, outputs, owners = _advance(), (_view(2), _view(2)), (_OWNER, _OWNER)

        # When: the common operation receives an unrelated token instead of adapter authority.
        with pytest.raises(TypeError) as refused:
            ExecutedOptimizerProgramReceipt._complete(request, outputs, owners, object())

        # Then: valid output metadata alone cannot manufacture native completion.
        assert str(refused.value) == (
            "optimizer program receipts are completed only by an engine adapter"
        )


class WhenActualRequestsSupplyTheirExtentSignature:
    @pytest.mark.parametrize(
        "build",
        (
            pytest.param(_advance, id="cohort-product"),
            pytest.param(_adamw, id="adamw32"),
            pytest.param(_hybrid, id="hybrid-q8"),
        ),
    )
    def should_admit_the_actual_closed_request_without_an_optional_scale_bypass(
        self, build: Callable[[], Any]
    ) -> None:
        # Given: each native request authenticates its immutable fields at construction.
        request = build()

        # When: the shared extent operation reads the actual request kind.
        require_optimizer_parameter_extents(request, ((1 << 31) - 1, 256), ValueError)

        # Then: admission leaves the exact native request and output signature unchanged.
        assert request.program_identity in tuple(OptimizerProgramIdentity)
        assert request.output_specs

    @pytest.mark.parametrize(
        "build_request",
        (
            pytest.param(lambda: _hybrid(scale_shape=TensorShape((2,))), id="q8-scale-count"),
            pytest.param(lambda: _adamw(second_beta_product=_view(3)), id="product-count"),
            pytest.param(object, id="unknown-request"),
        ),
    )
    def should_refuse_mismatched_or_unknown_extents_without_a_none_escape(
        self, build_request: Callable[[], object]
    ) -> None:
        # Given: one constructor-valid wrong extent, or a foreign object.
        captured_request = build_request()

        # When: the actual request is dispatched by the shared closed extent operation.
        expected = (
            "optimizer program request is outside its closed extent signature"
            if type(captured_request) is object
            else "optimizer program extents differ from their parameter/cohort signature"
        )
        with pytest.raises(ValueError, match=re.escape(expected)) as refused:
            # The foreign-object row intentionally violates this declared request boundary.
            require_optimizer_parameter_extents(
                cast(
                    AdamW32ParameterRequest | HybridBlockwiseParameterRequest,
                    captured_request,
                ),
                ((1 << 31) - 1, 256),
                ValueError,
            )

        # Then: no scale/count/type mismatch silently skips its required check.
        assert str(refused.value) == expected


class WhenProgramBoundaryDeclarationsAreMalformed:
    def should_refuse_malformed_output_spec_declarations(self) -> None:
        # Given: malformed output-spec subclasses missing concrete types, dtypes, or exception.
        # When: ValidatedProgramOutputSpecFields.__init_subclass__ validates each declaration.
        with pytest.raises(
            TypeError, match="validated program output spec must bind concrete shape and dtype"
        ):

            class _UnboundSpec(
                ValidatedProgramOutputSpecFields  # type: ignore[type-arg]  # negative control: unbound
            ):
                _output_dtypes = (ElementDataType.FP32, ElementDataType.UINT8)
                _output_error = OptimizerDeviceOperationError

        with pytest.raises(
            TypeError, match="validated program output spec must declare two admitted dtypes"
        ):

            class _BadDtypeSpec(ValidatedProgramOutputSpecFields[TensorShape, ElementDataType]):
                _output_dtypes = (ElementDataType.FP32,)
                _output_error = OptimizerDeviceOperationError

        with pytest.raises(
            TypeError, match="validated program output spec must declare an exception class"
        ):

            class _BadErrorSpec(ValidatedProgramOutputSpecFields[TensorShape, ElementDataType]):
                _output_dtypes = (ElementDataType.FP32, ElementDataType.UINT8)
                _output_error = cast(Any, object)

        # Then: valid native output spec remains bound to exact shape and dtype declarations.
        assert OptimizerProgramOutputSpec._output_shape_type is TensorShape

    def should_refuse_malformed_receipt_declarations(self) -> None:
        # Given: malformed receipt subclass declarations beside a non-class union alias.
        type _BadAlias = int
        type _UnboundUnion = AdvanceCohortProductsRequest | object

        def _reject_token(_token: object) -> bool:
            return False

        # When: ExecutedProgramReceipt.__init_subclass__ and union inspection validate them.
        with pytest.raises(
            TypeError, match="optimizer receipt subclass must supply an accept_token predicate"
        ):

            class _MissingTokenReceipt(
                ExecutedUpdateProgramReceipt[OptimizerProgramRequest, TensorView]
            ):
                __slots__ = ()

        with pytest.raises(
            TypeError,
            match="optimizer receipt subclass must bind a closed request union alias and view type",
        ):

            class _NonAliasReceipt(
                ExecutedUpdateProgramReceipt[AdvanceCohortProductsRequest, TensorView],
                accept_token=_reject_token,
            ):
                __slots__ = ()

        with pytest.raises(
            TypeError, match="optimizer request union must contain exact request classes"
        ):
            request_union_members(_BadAlias)

        with pytest.raises(
            TypeError, match="optimizer receipt requests must share one matching program boundary"
        ):

            class _UnboundReceipt(
                ExecutedUpdateProgramReceipt[_UnboundUnion, TensorView],
                accept_token=_reject_token,
            ):
                __slots__ = ()

        with pytest.raises(
            TypeError, match="optimizer receipt requests must share one matching program boundary"
        ):

            class _MismatchedViewReceipt(
                ExecutedUpdateProgramReceipt[OptimizerProgramRequest, object],
                accept_token=_reject_token,
            ):
                __slots__ = ()

        # Then: valid native receipt request types stay intact and publicly exposed.
        assert ExecutedOptimizerProgramReceipt.admitted_request_types == (
            AdvanceCohortProductsRequest,
            AdamW32ParameterRequest,
            HybridBlockwiseParameterRequest,
        )

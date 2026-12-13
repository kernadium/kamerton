"""Closed scalar and TensorView behavior tests for finite validation."""

from __future__ import annotations

import inspect
import struct
from typing import cast

import pytest
import torch

import kamerton_triton.data_type as data_type_facade
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    DataTypeError,
    ElementDataType,
    NonFiniteError,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewError,
    TensorViewErrorCode,
    validate_finite,
)
from kamerton_triton.data_type.binding import (
    _FiniteValidationBinding,
)
from kamerton_triton.runner.data_type_binding import (
    derive_finite_validation_request,
    resolve_finite_validation_binding,
)


def _binary64_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<d", struct.pack("<Q", bits))[0])


def _binary64_bits(value: float) -> int:
    return cast(int, struct.unpack("<Q", struct.pack("<d", value))[0])


def _binding(dtype: ElementDataType) -> _FiniteValidationBinding:
    request = derive_finite_validation_request(
        dtype,
        "edge.adamw_step_to_finite_validation",
        "apply_step",
    )
    resolution = resolve_finite_validation_binding(request)
    assert resolution.refusal is None
    assert resolution.value is not None
    return cast(
        _FiniteValidationBinding,
        resolution.value.opaque_zero_identity_finite_validation_capability,
    )


def _admit_tensor(tensor: torch.Tensor) -> TensorView:
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _capture_tensor_bits(
    tensor: torch.Tensor,
    unsigned_dtype: torch.dtype,
) -> torch.Tensor:
    return tensor.view(unsigned_dtype).clone()


class WhenAHostBinary64ScalarIsValidated:
    @pytest.mark.parametrize(
        "bits",
        (
            pytest.param(0x0000_0000_0000_0001, id="subnormal"),
            pytest.param(0x8000_0000_0000_0000, id="negative_zero"),
            pytest.param(0x3FF0_0000_0000_0000, id="normal"),
        ),
    )
    def should_preserve_exact_bits_when_authenticated_value_is_finite(self, bits: int) -> None:
        # Given: one finite binary64 scalar and its authenticated fp64 binding
        value = _binary64_from_bits(bits)
        binding = _binding(ElementDataType.FP64)

        # When: the sole public finite-validation operation examines the value
        validate_finite(value, binding)

        # Then: zero-value success leaves every input bit unchanged
        assert _binary64_bits(value) == bits

    @pytest.mark.parametrize(
        "bits",
        (
            pytest.param(0x7FF8_0000_0000_0001, id="nan"),
            pytest.param(0x7FF0_0000_0000_0000, id="positive_infinity"),
            pytest.param(0xFFF0_0000_0000_0000, id="negative_infinity"),
        ),
    )
    def should_refuse_atomically_when_authenticated_value_is_nonfinite(self, bits: int) -> None:
        # Given: one exact nonfinite binary64 scalar and its authenticated fp64 binding
        value = _binary64_from_bits(bits)
        binding = _binding(ElementDataType.FP64)

        # When: finite validation examines the scalar without canonicalizing it
        with pytest.raises(NonFiniteError) as captured:
            validate_finite(value, binding)

        # Then: the typed refusal identifies fp64 and leaves the payload unchanged
        assert captured.value.element_data_type is ElementDataType.FP64
        assert _binary64_bits(value) == bits

    @pytest.mark.parametrize(
        "foreign_value",
        (
            pytest.param(1, id="integer"),
            pytest.param(True, id="boolean"),
        ),
    )
    def should_refuse_instead_of_coercing_when_scalar_type_is_not_exact_binary64(
        self,
        foreign_value: object,
    ) -> None:
        # Given: one foreign scalar that Python's math functions would silently coerce
        binding = _binding(ElementDataType.FP64)

        # When: it reaches the closed scalar-or-TensorView operation
        def validate() -> None:
            validate_finite(foreign_value, binding)

        # Then: exact input typing fails rather than substituting binary64
        with pytest.raises(DataTypeError, match="binary64 scalar or admitted TensorView"):
            validate()


class WhenAnAdmittedTensorViewIsValidated:
    @pytest.mark.parametrize(
        ("dtype", "tensor"),
        (
            pytest.param(
                ElementDataType.FP64,
                torch.tensor([1.0, -0.0, 5e-324], dtype=torch.float64),
                id="fp64",
            ),
            pytest.param(
                ElementDataType.FP32,
                torch.tensor([1.0, -0.0, 1.401298464324817e-45], dtype=torch.float32),
                id="fp32",
            ),
            pytest.param(
                ElementDataType.BF16,
                torch.tensor([0x3F80, 0x8000, 0x0001], dtype=torch.uint16).view(torch.bfloat16),
                id="bf16",
            ),
            pytest.param(
                ElementDataType.INT8,
                torch.tensor([-128, 0, 127], dtype=torch.int8),
                id="int8",
            ),
            pytest.param(
                ElementDataType.UINT8,
                torch.tensor([0, 255], dtype=torch.uint8),
                id="uint8",
            ),
            pytest.param(
                ElementDataType.UINT32,
                torch.tensor([0, 0xFFFF_FFFF], dtype=torch.uint32),
                id="uint32",
            ),
            pytest.param(
                ElementDataType.UINT64,
                torch.tensor([0, 0xFFFF_FFFF_FFFF_FFFF], dtype=torch.uint64),
                id="uint64",
            ),
        ),
    )
    def should_preserve_storage_when_each_applicable_closed_dtype_is_finite(
        self,
        dtype: ElementDataType,
        tensor: torch.Tensor,
    ) -> None:
        # Given: one admitted typed TensorView and an immutable copy of its logical storage
        view = _admit_tensor(tensor)
        expected = tensor.clone()
        binding = _binding(dtype)

        # When: the provider reauthenticates storage and traverses every logical element
        validate_finite(view, binding)

        # Then: validation is read-only and retains every logical value exactly
        assert torch.equal(tensor, expected)

    @pytest.mark.parametrize(
        ("dtype", "tensor", "unsigned_dtype"),
        (
            pytest.param(
                ElementDataType.FP64,
                torch.tensor([0x7FF8_0000_0000_0001], dtype=torch.uint64).view(torch.float64),
                torch.uint64,
                id="fp64_nan",
            ),
            pytest.param(
                ElementDataType.FP32,
                torch.tensor([0x7F80_0000], dtype=torch.uint32).view(torch.float32),
                torch.uint32,
                id="fp32_positive_infinity",
            ),
            pytest.param(
                ElementDataType.BF16,
                torch.tensor([0xFF80], dtype=torch.uint16).view(torch.bfloat16),
                torch.uint16,
                id="bf16_negative_infinity",
            ),
        ),
    )
    def should_refuse_atomically_and_preserve_payload_when_logical_element_is_nonfinite(
        self,
        dtype: ElementDataType,
        tensor: torch.Tensor,
        unsigned_dtype: torch.dtype,
    ) -> None:
        # Given: an admitted view with one exact nonfinite payload and authenticated dtype authority
        view = _admit_tensor(tensor)
        expected_bits = _capture_tensor_bits(tensor, unsigned_dtype)
        binding = _binding(dtype)

        # When: exact logical payload validation encounters NaN or infinity
        with pytest.raises(NonFiniteError) as captured:
            validate_finite(view, binding)

        # Then: the failure is typed and no payload is canonicalized or mutated
        assert captured.value.element_data_type is dtype
        assert torch.equal(_capture_tensor_bits(tensor, unsigned_dtype), expected_bits)

    def should_ignore_unaddressed_nonfinite_storage_when_logical_elements_are_finite(self) -> None:
        # Given: finite offset-view elements bracketed by nonfinite allocation sentinels
        allocation = torch.tensor([float("inf"), 1.0, 2.0, float("nan")], dtype=torch.float32)
        logical_tensor = allocation[1:3]
        view = _admit_tensor(logical_tensor)
        allocation_bits = allocation.view(torch.uint32).clone()

        # When: validation traverses exactly the admitted logical indices
        validate_finite(view, _binding(ElementDataType.FP32))

        # Then: unaddressed sentinels do not enter the denominator and storage is unchanged
        assert torch.equal(allocation.view(torch.uint32), allocation_bits)

    def should_refuse_before_payload_inspection_when_storage_extent_has_changed(self) -> None:
        # Given: an admitted view whose referenced allocation is resized after admission
        tensor = torch.tensor([1.0, 2.0], dtype=torch.float32)
        view = _admit_tensor(tensor)
        tensor.untyped_storage().resize_(tensor.untyped_storage().nbytes() * 2)

        # When: provider-side storage reauthentication precedes payload traversal
        def validate() -> None:
            validate_finite(view, _binding(ElementDataType.FP32))

        # Then: the stale extent is a typed TensorView failure, not arithmetic evidence
        with pytest.raises(TensorViewError) as captured:
            validate()
        assert captured.value.code is TensorViewErrorCode.STORAGE_EXTENT_MISMATCH

    def should_refuse_before_payload_inspection_when_binding_dtype_does_not_match_view(
        self,
    ) -> None:
        # Given: an fp32 TensorView paired with otherwise valid bf16 authority
        view = _admit_tensor(torch.tensor([1.0], dtype=torch.float32))

        # When: the public operation authenticates the binding-to-view join
        def validate() -> None:
            validate_finite(view, _binding(ElementDataType.BF16))

        # Then: the mismatch fails as authentication, never as nonfinite arithmetic
        with pytest.raises(DataTypeBindingAuthenticationError, match="dtype does not match"):
            validate()


class WhenTheFiniteValidationFacadeIsInspected:
    def should_require_only_value_and_opaque_binding_when_public_signature_is_read(self) -> None:
        # Given: the public data-type facade and Candidate-G finite operation

        # When: their callable and export surfaces are inspected
        parameter_names = tuple(inspect.signature(validate_finite).parameters)
        exported = tuple(data_type_facade.__all__)

        # Then: raw edge, operation, policy, and storage-bit helper operations are absent
        assert parameter_names == ("value", "binding")
        assert "validate_finite" in exported
        assert "validate_binary32_bits" not in exported
        assert "validate_binary16_bits" not in exported
        assert "validate_bfloat16_bits" not in exported
        assert not hasattr(data_type_facade, "validate_binary32_bits")

    @pytest.mark.parametrize(
        "binding",
        (
            pytest.param(object(), id="wrong_variant"),
            pytest.param(object.__new__(_FiniteValidationBinding), id="forged_exact_variant"),
        ),
    )
    def should_refuse_before_value_inspection_when_binding_is_missing_or_forged(
        self,
        binding: object,
    ) -> None:
        # Given: one poison value whose contract must not be inspected without authority
        poison_value = float("nan")

        # When: validation receives no authenticated Candidate-G binding
        def validate() -> None:
            validate_finite(poison_value, binding)

        # Then: binding authentication fails distinctly before nonfinite classification
        with pytest.raises(
            DataTypeBindingAuthenticationError,
            match=r"missing, malformed|forged or unauthenticated",
        ):
            validate()

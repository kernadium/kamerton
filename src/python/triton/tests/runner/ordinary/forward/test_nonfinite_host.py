"""HOST all-route nonfinite and binding controls; no tensors, device or kernels."""

from dataclasses import fields

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.runner._ordinary_execution import classify_training_failure
from kamerton_triton.runner.data_type_binding import (
    derive_conversion_request,
    derive_finite_validation_request,
    resolve_finite_validation_binding,
)


class WhenFiniteValidationHasNoMode:
    def should_keep_the_nonfinite_status_and_exit_three(self) -> None:
        # Given: a typed numerical error, without any partial parameter/state publication.
        error = KernelError(KernelErrorCode.NONFINITE, "synthetic NaN")
        # When: the production ordinary training classifier handles it.
        failure = classify_training_failure(error)
        # Then: repeatability discovery does not downgrade the mandatory error.
        assert failure.status == "non_finite" and failure.exit_code == 3

    def should_keep_the_finite_rule_for_the_live_consumer_without_a_selector(self) -> None:
        # Given: the real live edge and dtype, with no execution-mode field.
        request = derive_finite_validation_request(
            ElementDataType.FP32, "edge.adamw_step_to_finite_validation", "apply_step"
        )
        # When: the unchanged finite-validation rule is bound, not executed on a tensor.
        resolution = resolve_finite_validation_binding(request)
        # Then: only dtype/consumer/operation are identity and validation stays enabled.
        assert len(fields(request)) == 3
        assert resolution.refusal is None and resolution.value is not None

    @pytest.mark.parametrize(
        "dtype",
        (ElementDataType.FP32, ElementDataType.BF16),
        ids=["case-0-elementdatatype-fp32", "case-1-elementdatatype-bf16"],
    )
    def should_keep_direct_conversion_authority_without_a_mode(
        self, dtype: ElementDataType
    ) -> None:
        # Given: only the retained direct-rounding tuple derives authority.
        # When: the declared operation is exercised below.
        request = derive_conversion_request(ElementDataType.FP64, dtype)
        # Then: no alternative mode or scalar-conversion math is introduced.
        assert len(fields(request)) == 2 and request.destination_dtype is dtype

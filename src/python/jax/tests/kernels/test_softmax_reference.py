"""Direct unit tests for the shared binary64 softmax reference and ULP distance helpers."""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest
from kamerton_python_test_support.softmax_reference import (
    binary32_ulp_distance,
    binary64_softmax_cross_entropy_reference,
)


class WhenSharedSoftmaxReferenceHelperComputesExpectedValues:
    def should_measure_signed_zero_and_subnormal_distances_when_given_boundary_values(
        self,
    ) -> None:
        # Given: signed zeros, smallest positive and negative binary32 subnormals, and nonfinite
        smallest = np.uint32(1).view(np.float32)

        # When: ULP distances are computed across zero and nonfinite inputs are rejected
        zero_distance = binary32_ulp_distance(np.float32(-0.0), np.float32(0.0))
        subnormal_span = binary32_ulp_distance(-smallest, smallest)

        # Then: signed zeros are 0 ULP apart, +/-min-subnormal are 2 ULP apart, nonfinite raises
        assert zero_distance == 0
        assert subnormal_span == 2
        for bad in (np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf)):
            with pytest.raises(ValueError, match="finite binary32 values"):
                binary32_ulp_distance(bad, np.float32(0.0))

    def should_match_high_precision_decimal_reference_when_subnormal_tail_present(self) -> None:
        # Given: an ultra-confident row whose non-peak tail exp(-100) is binary32-subnormal
        logits = np.array([[100.0, 0.0]], dtype=np.float32)
        classes = np.array([0], dtype=np.uint32)

        # When: the shared compensated binary64 helper computes loss, probs, and gradient
        loss, probs, grad = binary64_softmax_cross_entropy_reference(logits, classes)
        with localcontext() as ctx:
            ctx.prec = 100
            tail = Decimal(-100).exp()
            denom = Decimal(1) + tail
            exact_loss = np.float32(float(denom.ln()))
            exact_probs = np.array([[float(Decimal(1) / denom), float(tail / denom)]], np.float32)
            exact_grad = np.array([[float(-tail / denom), float(tail / denom)]], np.float32)

        # Then: loss, probabilities, and target gradient match 100-digit Decimal bit-for-bit
        assert float(loss) > 0.0
        assert binary32_ulp_distance(loss, exact_loss) == 0
        assert all(
            binary32_ulp_distance(actual, expected) == 0
            for actual, expected in zip(probs.flat, exact_probs.flat, strict=True)
        )
        assert all(
            binary32_ulp_distance(actual, expected) == 0
            for actual, expected in zip(grad.flat, exact_grad.flat, strict=True)
        )
        assert int(grad[0, 0].view(np.uint32)) == 0x8000001B
        assert int(grad[0, 1].view(np.uint32)) == 0x0000001B

    def should_refuse_malformed_inputs_when_shapes_values_or_classes_are_invalid(self) -> None:
        # Given: valid baseline logits/classes plus malformed shape, value, and index inputs
        valid_logits = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        valid_classes = np.array([0, 1], dtype=np.uint32)
        binary64_softmax_cross_entropy_reference(valid_logits, valid_classes)
        invalid_cases = (
            (np.array([1.0, 2.0], dtype=np.float32), valid_classes, "non-empty 2D logits"),
            (
                np.empty((0, 2), dtype=np.float32),
                np.empty((0,), dtype=np.uint32),
                "non-empty 2D logits",
            ),
            (
                valid_logits,
                np.array([0], dtype=np.uint32),
                "1D classes matching logits rows",
            ),
            (
                valid_logits,
                np.array([[0], [1]], dtype=np.uint32),
                "1D classes matching logits rows",
            ),
            (
                np.array([[np.nan, 0.0], [1.0, 2.0]], dtype=np.float32),
                valid_classes,
                "finite logits",
            ),
            (
                valid_logits,
                np.array([0, 2], dtype=np.uint32),
                "class indices within logit columns",
            ),
        )

        # When: each invalid logit or class array is passed to the shared reference
        # Then: every malformed input fails closed with its specific ValueError message
        for bad_logits, bad_classes, expected_match in invalid_cases:
            with pytest.raises(ValueError, match=expected_match):
                binary64_softmax_cross_entropy_reference(bad_logits, bad_classes)

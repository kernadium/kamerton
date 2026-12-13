"""Given/When/Then host proof that the contraction KAT arguments discriminate.

The device KAT (tests/kernels/contraction/test_contraction_kat_triton.py) only detects contraction
if an uncontracted and a contracted evaluation of its arguments publish different words. This host
contract evaluates both independently (binary32 rounding per operation versus exact rational fused
multiply-adds) and pins the two words derived in
tests/kernels/contraction/contraction_kat_test_support.py.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from tests.kernels.contraction.contraction_kat_test_support import (
    CONTRACTED_WORD,
    UNCONTRACTED_WORD,
    binary32_word,
    contracted_dot,
    uncontracted_dot,
)


class WhenTheContractionKatArgumentsAreEvaluatedOnTheHost:
    def should_publish_positive_zero_without_contraction(self) -> None:
        # Given: the derived two-term arguments of the contraction KAT
        evaluate = uncontracted_dot

        # When: every product and sum is rounded to binary32 in ascending order
        result = evaluate()

        # Then: the rounded second product cancels the first exactly
        assert binary32_word(result) == UNCONTRACTED_WORD

    def should_keep_the_two_to_minus_twenty_four_tail_with_contraction(self) -> None:
        # Given: the same derived arguments evaluated as fused multiply-adds
        evaluate = contracted_dot

        # When: each ascending fused step is evaluated exactly and rounded once
        result = evaluate()

        # Then: the tail of the unrounded second product survives
        assert result == Fraction(1, 2**24)
        assert binary32_word(np.float32(float(result))) == CONTRACTED_WORD

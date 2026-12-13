"""The Python family keeps independent copies of reference decisions; these tests keep them equal.

The family freeze decoder and q8 codebook tables are not imported from the reference, so that
the reference stays an independent answer key. Each pair is compared here on full contents.
"""

from __future__ import annotations

from typing import cast

import pytest
from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.optimizer.cohorts import FreezeSelection, frozen_cohort_ordinals
from kamerton_canonical.optimizer.state_persistence._codebook_data import (
    SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX,
    UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX,
)
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_shared.optimizer.state.q8_codebook import (
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_WORDS,
)

_REFUSED = "refused"
_CODEBOOK_ENTRY_COUNT = 256  # contract: OPT-STATE-001 one word per 8-bit code.

# 2 * 5 + 2 * (5 + 7) + 11 = 45 cohorts with two blocks; 2 * 5 + (5 + 7) + 11 = 33 with one.
_TWO_BLOCK_MODEL = ModelConfiguration(
    input_width=3,
    model_width=5,
    intermediate_width=7,
    block_count=2,
    output_width=11,
    output_bias=True,
    rms_epsilon=2.0**-20,
)
_ONE_BLOCK_MODEL = ModelConfiguration(
    input_width=3,
    model_width=5,
    intermediate_width=7,
    block_count=1,
    output_width=11,
    output_bias=False,
    rms_epsilon=2.0**-20,
)


def _family_answer(model: ModelConfiguration, ordinals: object) -> frozenset[int] | str:
    try:
        return decode_frozen_cohort_ordinals(ordinals, model)
    except ValueError:
        return _REFUSED


def _reference_answer(model: ModelConfiguration, ordinals: object) -> frozenset[int] | str:
    try:
        selection = FreezeSelection(update_cohort_ordinals=cast(tuple[str, ...], ordinals))
        return frozen_cohort_ordinals(plan_parameter_shapes(model), selection)
    except ValueError:
        return _REFUSED


@pytest.mark.parametrize(
    "model",
    (
        pytest.param(_TWO_BLOCK_MODEL, id="two-blocks-with-bias"),
        pytest.param(_ONE_BLOCK_MODEL, id="one-block-without-bias"),
    ),
)
@pytest.mark.parametrize(
    "ordinals",
    (
        pytest.param((), id="empty"),
        pytest.param(("0",), id="first"),
        pytest.param(("0", "1", "32"), id="sorted-valid"),
        pytest.param(("32",), id="last-of-one-block"),
        pytest.param(("33",), id="first-past-one-block"),
        pytest.param(("44",), id="last-of-two-blocks"),
        pytest.param(("45",), id="first-past-two-blocks"),
        pytest.param(("100",), id="three-digits"),
        pytest.param(("1", "0"), id="unsorted"),
        pytest.param(("3", "3"), id="duplicated"),
        pytest.param(("2", "45", "1"), id="unsorted-and-out-of-range"),
        pytest.param(("00",), id="double-zero"),
        pytest.param(("01",), id="leading-zero"),
        pytest.param(("-1",), id="negative"),
        pytest.param(("",), id="empty-text"),
        pytest.param((" 1",), id="leading-space"),
        pytest.param(("1.0",), id="decimal-point"),
        pytest.param((chr(0x0661),), id="arabic-indic-digit"),
        pytest.param((chr(0xFF11),), id="fullwidth-digit"),
        pytest.param((7,), id="integer-not-text"),
        pytest.param(["1"], id="list-not-tuple"),
    ),
)
def test_should_answer_like_the_reference_when_one_freeze_corpus_is_decoded(
    model: ModelConfiguration, ordinals: object
) -> None:
    # Given: one request-local freeze selection and one admitted model

    # When: the family decoder and the reference decoder each read it
    family = _family_answer(model, ordinals)
    reference = _reference_answer(model, ordinals)

    # Then: both accept the same cohort set or both refuse
    assert family == reference


@pytest.mark.parametrize(
    ("family_words", "reference_hex"),
    (
        pytest.param(SIGNED_CODEBOOK_WORDS, SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX, id="signed"),
        pytest.param(
            UNSIGNED_CODEBOOK_WORDS, UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX, id="unsigned"
        ),
    ),
)
def test_should_hold_the_reference_words_when_a_family_codebook_table_is_read(
    family_words: tuple[int, ...], reference_hex: str
) -> None:
    # Given: the family's own q8 table and the reference's independent table text

    # When: the reference text is read as 32-bit words
    reference_words = tuple(int(word, 16) for word in reference_hex.split())

    # Then: every word is identical and in the same order
    assert len(family_words) == _CODEBOOK_ENTRY_COUNT
    assert family_words == reference_words

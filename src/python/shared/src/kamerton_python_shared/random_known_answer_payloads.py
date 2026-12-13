"""Retained-vector scheduling through the actual one-vote Python-family RNG doorway."""

from collections.abc import Callable
from typing import Any, cast

from kamerton_python_shared.random_number_generation import (
    CanonicalNormalMath,
    binary32_bits,
    normal_conversion,
    philox4x32_10,
)


def normal_known_answer_payload(document: dict[str, Any], strict: dict[str, Any]) -> bytes:
    indexed = {row["id"]: row for row in strict["philox_sampler"]["cases"]}
    math = CanonicalNormalMath()
    words = []
    for vector in document["vectors"]:
        source = indexed[vector["case_id"]]
        if (source["N"]["first_word_bits"], source["N"]["second_word_bits"]) != (
            vector["first_word_bits"],
            vector["second_word_bits"],
        ):
            raise ValueError(
                "selftest indexed normal input differs from retained word-pair identity"
            )
        value = normal_conversion(
            key=int(source["seed"], 16),
            random_matrix_ordinal=source["matrix_ordinal"],
            element_index=int(source["element_index"], 16),
            normal_math=math,
        )
        words.append(binary32_bits(value).to_bytes(4, "little"))
    return b"".join(words)


type Permutation = Callable[[tuple[int, int, int, int], tuple[int, int]], tuple[int, ...]]


def permutation_known_answer_payload(
    document: dict[str, Any], permutation: Permutation = philox4x32_10
) -> bytes:
    """Run the official vectors through one Philox implementation; the doorway's by default."""
    return b"".join(
        word.to_bytes(4, "little")
        for vector in document["vectors"]
        for word in permutation(
            cast(
                tuple[int, int, int, int],
                tuple(int(value, 16) for value in vector["counter_words"]),
            ),
            cast(tuple[int, int], tuple(int(value, 16) for value in vector["key_words"])),
        )
    )

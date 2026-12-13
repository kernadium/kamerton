"""The hard q8 codec cases of every Python engine's tests, judged by the canonical codec.

Each block depends on float32 subnormals or lies next to a code midpoint, where an engine that
reads subnormals as zero, or rounds value / scale twice, leaves the canonical codec's bytes:
ten subnormal or near-smallest-normal blocks, eight recorded near-tie blocks, and six decodes
whose products are subnormal.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest
from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
)
from numpy.typing import ArrayLike, NDArray

type MomentKind = Literal["signed_first_moment", "unsigned_second_moment"]
type Words = NDArray[np.uint32]

_SIGN_BIT = np.uint32(0x8000_0000)
_MAGNITUDE_MASK = np.uint32(0x7FFF_FFFF)
_KINDS: tuple[MomentKind, MomentKind] = ("signed_first_moment", "unsigned_second_moment")


@dataclass(frozen=True, slots=True)
class Q8EncodeCase:
    """One 256-value block, as float32 bit patterns, to encode."""

    name: str
    kind: MomentKind
    words: Words

    @property
    def signed(self) -> bool:
        return self.kind == "signed_first_moment"

    def values(self) -> NDArray[np.float32]:
        return self.words.view(np.float32)


@dataclass(frozen=True, slots=True)
class Q8DecodeCase:
    """Every code of one codebook, decoded with one scale whose products include subnormals."""

    name: str
    kind: MomentKind
    scale_word: int

    @property
    def signed(self) -> bool:
        return self.kind == "signed_first_moment"

    def codes(self) -> NDArray[np.uint8]:
        return np.arange(256, dtype=np.uint8)

    def scale(self) -> NDArray[np.float32]:
        return np.asarray([self.scale_word], dtype=np.uint32).view(np.float32)


def assert_canonical_encoding(case: Q8EncodeCase, codes: ArrayLike, scale: ArrayLike) -> None:
    """Codes and scale equal the canonical codec's encoding of the block, bit for bit."""

    values = case.values()
    expected = encode_first_moment(values) if case.signed else encode_second_moment(values)
    assert np.asarray(codes, dtype=np.uint8).reshape(-1).tolist() == expected.moment_code.tolist()
    assert np.asarray(scale, dtype=np.float32).reshape(-1).view(np.uint32).tolist() == (
        expected.moment_scale.view(np.uint32).tolist()
    )


def assert_canonical_decoding(case: Q8DecodeCase, decoded: ArrayLike) -> None:
    """Every decoded value has the canonical codec's float32 word, subnormal ones included."""

    encoding = BlockwiseMomentEncoding(
        kind=case.kind, moment_code=case.codes(), moment_scale=case.scale()
    )
    expected = np.asarray(decode_moment(encoding), dtype=np.float32)
    assert np.asarray(decoded, dtype=np.float32).reshape(-1).view(np.uint32).tolist() == (
        expected.view(np.uint32).tolist()
    )


def _alternate_signs(words: Words) -> Words:
    signs = np.where(np.arange(words.size) % 2 == 0, np.uint32(0), _SIGN_BIT)
    return (words | signs).astype(np.uint32)


def _subnormal_blocks() -> dict[str, Words]:
    subnormal = np.arange(1, 257, dtype=np.uint32) * np.uint32(0x7FFF)
    with_zeros = subnormal.copy()
    with_zeros[::3] = 0
    least_pair = np.zeros(256, dtype=np.uint32)
    least_pair[:2] = 1
    near_normal = subnormal.copy()
    near_normal[0] = 0x00C0_0000
    normal = np.uint32(0x3F00_0000) + np.arange(256, dtype=np.uint32)
    normal[::4] = subnormal[::4]
    return {
        "all-subnormal": _alternate_signs(subnormal),
        "subnormal-largest-with-zeros": _alternate_signs(with_zeros),
        "least-subnormal-pair": _alternate_signs(least_pair),
        "near-smallest-normal-largest": _alternate_signs(near_normal),
        "normal-largest-with-subnormal-entries": _alternate_signs(normal),
    }


# Recorded training values next to a code midpoint: value * (1 / scale) rounds across it,
# value / scale does not. Each pair is (the block's largest value, the near-tie value).
_NEAR_TIES: dict[MomentKind, tuple[tuple[int, int], ...]] = {
    "signed_first_moment": (
        (0x3867_0004, 0x3621_B336),
        (0x3A24_4003, 0xB97A_7B37),
        (0x3C98_8002, 0xBA1E_999C),
        (0x39FF_F004, 0xB7E1_399D),
    ),
    "unsigned_second_moment": (
        (0x3912_4DEB, 0x388A_4DA8),
        (0x32D3_3F4E, 0x2DE4_7C2D),
        (0x37B9_AAA3, 0x32C8_D123),
        (0x31B0_7FD0, 0x2B61_EB48),
    ),
}


def _encode_cases() -> tuple[Q8EncodeCase, ...]:
    cases: list[Q8EncodeCase] = []
    for name, words in _subnormal_blocks().items():
        cases.append(Q8EncodeCase(name, "signed_first_moment", words))
        cases.append(Q8EncodeCase(name, "unsigned_second_moment", words & _MAGNITUDE_MASK))
    for kind, pairs in _NEAR_TIES.items():
        for largest, value in pairs:
            words = np.zeros(256, dtype=np.uint32)
            words[0], words[1] = largest, value
            cases.append(Q8EncodeCase(f"near-tie-{value:08x}-of-{largest:08x}", kind, words))
    return tuple(cases)


def _decode_cases() -> tuple[Q8DecodeCase, ...]:
    # Normal scales whose products with small codebook entries are float32 subnormals.
    return tuple(
        Q8DecodeCase(f"scale-{scale_word:08x}", kind, scale_word)
        for scale_word in (0x0080_0000, 0x0380_0000, 0x0400_0000)
        for kind in _KINDS
    )


# Each test with a ``case`` argument runs once per hard block, named by block and moment kind.
parametrize_hard_q8_encodes = pytest.mark.parametrize(
    "case", [pytest.param(case, id=f"{case.name}-{case.kind}") for case in _encode_cases()]
)
parametrize_hard_q8_decodes = pytest.mark.parametrize(
    "case", [pytest.param(case, id=f"{case.name}-{case.kind}") for case in _decode_cases()]
)

__all__ = [
    "MomentKind",
    "Q8DecodeCase",
    "Q8EncodeCase",
    "assert_canonical_decoding",
    "assert_canonical_encoding",
    "parametrize_hard_q8_decodes",
    "parametrize_hard_q8_encodes",
]

"""Focused ARCH-001 TensorShape value and refusal evidence."""

from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from kamerton_canonical.configuration import ConfigurationError, TensorShape

_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF


class _ForeignInteger(int):
    pass


class WhenATensorShapeIsConstructed:
    @pytest.mark.parametrize(
        ("dimensions", "rank", "element_count"),
        (
            pytest.param((), 0, 1, id="rank-zero"),
            pytest.param((7,), 1, 7, id="vector"),
            pytest.param((2, 3, 5), 3, 30, id="rank-three"),
            pytest.param((_UINT64_MAXIMUM,), 1, _UINT64_MAXIMUM, id="u64-maximum"),
        ),
    )
    def should_derive_rank_and_checked_count_from_one_dimension_sequence(
        self, dimensions: tuple[int, ...], rank: int, element_count: int
    ) -> None:
        # Given: one immutable positive-u64 dimension sequence

        # When: the configuration owner constructs the protected shape value
        shape = TensorShape(dimensions)

        # Then: rank and count are derived without storing a second dimension authority
        assert shape.dimensions is dimensions
        assert shape.rank == rank
        assert shape.checked_element_count == element_count

    def should_remain_immutable_after_validation(self) -> None:
        # Given: one admitted protected TensorShape
        shape = TensorShape((2, 3))
        field_name = "dimensions"

        # When: a caller attempts to replace the sole dimension sequence
        # Then: the frozen value refuses mutation
        with pytest.raises(FrozenInstanceError):
            setattr(shape, field_name, (6,))


class WhenATensorShapeIsOutsideTheProtectedDomain:
    @pytest.mark.parametrize(
        "dimensions",
        (
            pytest.param([], id="mutable-container"),
            pytest.param((0,), id="zero-dimension"),
            pytest.param((-1,), id="negative-dimension"),
            pytest.param((True,), id="boolean-dimension"),
            pytest.param((_ForeignInteger(1),), id="integer-subclass-dimension"),
            pytest.param((1 << 64,), id="dimension-above-u64"),
            pytest.param((1,) * 9, id="rank-nine"),
            pytest.param((_UINT64_MAXIMUM, 2), id="element-count-overflow"),
        ),
    )
    def should_refuse_before_publishing_a_shape(self, dimensions: object) -> None:
        # Given: a container, rank, dimension, or product outside ARCH-001

        # When: it crosses the single configuration-owned constructor
        # Then: construction fails instead of truncating or recomputing unchecked
        with pytest.raises(ConfigurationError):
            TensorShape(cast(tuple[int, ...], dimensions))

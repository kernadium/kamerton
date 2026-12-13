"""Existing selected-slice byte-value assertions, never a producer or calibration policy."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class _ResetMaterial(Protocol):
    @property
    def up_projection_row(self) -> ArrayLike: ...

    @property
    def gate_projection_row(self) -> ArrayLike: ...

    @property
    def down_projection_column(self) -> ArrayLike: ...


def assert_selected_reset_parameters(
    by_role: Mapping[str, NDArray[np.float32]], expected: _ResetMaterial
) -> None:
    np.testing.assert_array_equal(
        by_role["block_up_projection_weight"][1, :],
        expected.up_projection_row,
    )
    np.testing.assert_array_equal(
        by_role["block_gate_projection_weight"][1, :],
        expected.gate_projection_row,
    )
    np.testing.assert_array_equal(
        by_role["block_down_projection_weight"][:, 1],
        expected.down_projection_column,
    )

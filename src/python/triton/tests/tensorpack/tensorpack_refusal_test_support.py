"""Shared TensorPack records, budget and refusal capture for the stream and publication tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import ResourceBudget, TensorPackFormatError, TensorRecord

BUDGET = ResourceBudget(1 << 16, 8, 1 << 15)
RECORDS = (
    TensorRecord("alpha.weight", ElementDataType.FP32, (2,), bytes(range(8))),
    TensorRecord("beta.weight", ElementDataType.UINT8, (3,), b"\x01\x02\x03"),
)


def refusal(action: Callable[[], object]) -> TensorPackFormatError:
    """Run one action that must be refused and return its TensorPack refusal."""

    with pytest.raises(TensorPackFormatError) as refused:
        action()
    return refused.value

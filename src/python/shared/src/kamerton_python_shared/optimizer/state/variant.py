"""Closed Python-family optimizer identity and its unchanged canonical wire spelling."""

from enum import StrEnum
from typing import Literal, assert_never


class OptimizerVariant(StrEnum):
    """The two optimizer variants admitted by configuration contract 1.0."""

    ADAMW32 = "adamw32"
    HYBRID_BLOCKWISE_ADAMW8BIT = "hybrid_blockwise_adamw8bit"

    @property
    def wire_value(self) -> Literal["adamw32", "hybrid_blockwise_adamw8bit"]:
        """Project an admitted identity without a fallback for future or forged variants."""

        match self:
            case OptimizerVariant.ADAMW32:
                return "adamw32"
            case OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT:
                return "hybrid_blockwise_adamw8bit"
            case _:
                assert_never(self)

    def uses_blockwise_q8(self) -> bool:
        """Select moment representation exhaustively; parameter eligibility stays separate."""

        match self:
            case OptimizerVariant.ADAMW32:
                return False
            case OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT:
                return True
            case _:
                assert_never(self)

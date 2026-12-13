"""Training-session step-safety stop exception."""

from __future__ import annotations

from ..adaptive.adaptive_collection import AdaptiveLimitError
from ..jsonio import JsonObject


class StepSafetyLimitError(AdaptiveLimitError):
    """A single training step reached step_safety_limit_seconds after clean descendant reap."""

    def __init__(
        self,
        *,
        position: tuple[str, int],
        sample_id: str,
        limit_seconds: int,
        reason: str,
        terminal_record: JsonObject,
    ) -> None:
        super().__init__(reason)
        self.stage, self.ordinal = position
        self.sample_id = sample_id
        self.limit_seconds = limit_seconds
        self.terminal_record = terminal_record


class PointWallStopError(AdaptiveLimitError):
    """A forward or training session hit point_wall_time_limit_seconds after clean cleanup."""

    def __init__(
        self,
        *,
        position: tuple[str, int],
        sample_id: str,
        limit_seconds: int,
        terminal_record: JsonObject | None,
    ) -> None:
        super().__init__("point_wall_time_limit_seconds")
        self.stage, self.ordinal = position
        self.sample_id = sample_id
        self.limit_seconds = limit_seconds
        self.terminal_record = terminal_record


__all__ = ["PointWallStopError", "StepSafetyLimitError"]

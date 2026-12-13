"""Structured errors for common decision schemas and native layout checks."""

from __future__ import annotations


class DecisionContractError(ValueError):
    """A failed rule, its cause, and the offending input remain explicit to callers."""

    def __init__(self, rule_id: str, message: str) -> None:
        super().__init__(f"{rule_id}: {message}")
        self.rule_id = rule_id


__all__ = ["DecisionContractError"]

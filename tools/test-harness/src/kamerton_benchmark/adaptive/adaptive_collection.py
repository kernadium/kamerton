"""Shared adaptive limit errors for bounded measurement sessions."""

from __future__ import annotations


class AdaptiveLimitError(Exception):
    """A declared bound, not an assertion about permanent engine capability."""


class AdaptivePrelaunchLimitError(AdaptiveLimitError):
    """The deadline expired before any engine execute exchange, so no consumer started."""

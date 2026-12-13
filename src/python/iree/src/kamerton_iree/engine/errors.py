"""Typed refusals for python_iree engine-owned parameter and graph state."""

from __future__ import annotations

from enum import StrEnum

from kamerton_python_shared.graph.records import CodedEngineError


class EngineErrorCode(StrEnum):
    """Stable python_iree engine refusal identifiers."""

    RUNTIME_FAILURE = "runtime_failure"
    UNSUPPORTED_EXECUTION_PROFILE = "unsupported_execution_profile"
    NONFINITE = "nonfinite"


class EngineError(CodedEngineError[EngineErrorCode]):
    """One typed refusal from python_iree engine state construction or execution."""

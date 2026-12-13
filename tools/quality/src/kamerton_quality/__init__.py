"""Executable, fail-closed quality gates for the Kamerton repository."""

from .coverage_core.coverage_gate import CoverageError
from .gate_registry import RegistryError

__all__ = ["CoverageError", "RegistryError"]

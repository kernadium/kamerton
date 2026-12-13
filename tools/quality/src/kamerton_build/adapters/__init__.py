"""Exactly one native adapter per admitted language family."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, Protocol, cast

from ..registry import BuildError, Registry


class Adapter(Protocol):
    def setup_commands(self, row: dict[str, Any], registry: Registry) -> list[list[str]]: ...
    def validate(self, command: list[str], required_version: str) -> None: ...
    def telemetry(self, environment: Mapping[str, str]) -> dict[str, str]: ...


def load(family: str) -> Adapter:
    if family not in {"python", "rust", "dotnet", "cpp", "julia", "mojo"}:
        raise BuildError(f"No native adapter: {family}", 2)
    return cast(Adapter, importlib.import_module(f"{__name__}.{family}"))

"""Python engine packages are selected by their native hash lock, never inferred."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..registry import Registry


def setup_commands(row: dict[str, Any], registry: Registry) -> list[list[str]]:
    # The quality bootstrap owns the selected runtime lock installation.
    del row, registry
    return []


def validate(command: list[str], required_version: str) -> None:
    del required_version
    if any(action in command for action in ("install", "download")):
        raise ValueError("Python package installation belongs to setup only.")


def telemetry(environment: Mapping[str, str]) -> dict[str, str]:
    del environment
    return {"setting": "not_applicable_to_CPython; third_party_SDKs_not_observed"}

"""External hardware device and probe cache binding for public machine_reference validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NoReturn

from ...hardware_limits.hardware_device_specs import (
    TheoreticalDevice,
    load_theoretical_device,
)
from ...hardware_limits.task_limits import TaskWork, TrainingTaskWork
from ...jsonio import BenchmarkError, JsonValue, require_string

_KEBAB_ID: Final = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z", re.ASCII)


class _UnsetCacheType:
    """Sentinel distinguishing omitted external cache evidence from verified None (unprobed)."""


UNSET_CACHE: Final = _UnsetCacheType()


def _fail(message: str) -> NoReturn:
    raise BenchmarkError("BENCH_PUBLIC_RESULT", message)


@dataclass(frozen=True, slots=True)
class MachineReferenceBinding:
    """External hardware device and optional verified probe cache size from outside the row."""

    device_id: str
    cache_bytes: int | _UnsetCacheType | None = UNSET_CACHE

    def __post_init__(self) -> None:
        if _KEBAB_ID.fullmatch(self.device_id) is None:
            _fail("bound hardware device_id is invalid")
        if (
            not isinstance(self.cache_bytes, _UnsetCacheType)
            and self.cache_bytes is not None
            and (type(self.cache_bytes) is not int or self.cache_bytes < 1)
        ):
            _fail("bound probe cache_bytes must be a positive integer")


def resolve_bound_device(
    raw: JsonValue, root: Path, binding: MachineReferenceBinding | None
) -> TheoreticalDevice:
    """Resolve the hardware spec, refusing null IDs or divergence from external binding."""
    if raw is None:
        _fail("machine reference requires a bound device")
    device_id = require_string(raw, "machine reference device_id")
    if _KEBAB_ID.fullmatch(device_id) is None:
        _fail("theoretical device_id is invalid")
    if binding is not None and device_id != binding.device_id:
        _fail("machine reference device_id differs from bound hardware device")
    expected_id = binding.device_id if binding is not None else device_id
    try:
        return load_theoretical_device(
            root, Path("benchmarks/hardware/devices") / f"{expected_id}.json"
        )
    except BenchmarkError as error:
        raise BenchmarkError("BENCH_PUBLIC_RESULT", str(error)) from error


def resolve_basis_cache_bytes(
    *,
    meas_bound: str | None,
    meas_cache_bytes: int | None,
    work: TaskWork | TrainingTaskWork,
    binding: MachineReferenceBinding | None,
) -> int | None:
    """Verify row cache_bytes against external probe evidence before building MeasuredBasis."""
    if isinstance(work, TrainingTaskWork) and not work.optimizer_modeled:
        return None
    if binding is not None and not isinstance(binding.cache_bytes, _UnsetCacheType):
        if meas_cache_bytes != binding.cache_bytes:
            _fail("measured_reference cache_bytes contradicts bound probe cache")
        return binding.cache_bytes
    if meas_bound == "cache bandwidth":
        _fail("cache-resident machine reference requires bound probe cache evidence")
    if meas_cache_bytes is not None:
        _fail("measured_reference cache_bytes requires bound probe evidence")
    return None


__all__ = [
    "UNSET_CACHE",
    "MachineReferenceBinding",
    "resolve_basis_cache_bytes",
    "resolve_bound_device",
]

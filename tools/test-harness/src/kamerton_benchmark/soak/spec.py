"""Soak workload specifications, configurable settings, paths, and driver protocol."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

from ..jsonio import JsonObject
from ..machine.steady_step_memory import DEFAULT_GPU_POLL_INTERVAL_NS

DEFAULT_MEMORY_GROWTH_FLOOR_BYTES = 100 * 1024 * 1024  # 100 MiB = 104,857,600 B


class SoakRouteSpec(NamedTuple):
    engine_id: str
    backend_id: str
    device: str
    network_profile: str
    batch_size: int
    optimizer_variant: str
    reason: str


@dataclass(frozen=True, slots=True)
class SoakSettings:
    warmup_seconds: int = 300
    measured_seconds: int = 2700
    minute_interval_seconds: int = 60
    memory_growth_ratio_max: float = 0.02
    memory_growth_floor_bytes: int = DEFAULT_MEMORY_GROWTH_FLOOR_BYTES
    loss_explosion_ratio_max: float = 10.0
    slowdown_flag_ratio_max: float = 0.05
    gpu_poll_interval_ns: int = DEFAULT_GPU_POLL_INTERVAL_NS

    def __post_init__(self) -> None:
        if (
            min(self.warmup_seconds, self.measured_seconds, self.minute_interval_seconds) < 1
            or not 1 <= self.gpu_poll_interval_ns <= DEFAULT_GPU_POLL_INTERVAL_NS
            or min(self.memory_growth_ratio_max, self.memory_growth_floor_bytes) < 0
            or self.loss_explosion_ratio_max <= 0
            or self.slowdown_flag_ratio_max < 0
        ):
            raise ValueError("invalid soak settings")

    def changed_settings(self) -> JsonObject:
        base, cur = asdict(DEFAULT_SOAK_SETTINGS), asdict(self)
        return {
            key: {"default": base[key], "actual": cur[key]}
            for key in sorted(base)
            if cur[key] != base[key]
        }


DEFAULT_SOAK_SETTINGS = SoakSettings()


class SoakSessionDriver(Protocol):
    """Existing-command adapter: OPEN/READY/RUN(1)/FINISH plus short-replay and end batch loss."""

    def pids(self) -> set[int]: ...
    def run_step(self) -> int: ...
    def replay_warmup_loss(self, warmup_steps: int) -> float | None: ...
    def measure_end_loss(self) -> float | None: ...
    def finish(self) -> None: ...


class SoakPaths(NamedTuple):
    proc_root: Path = Path("/proc")
    sys_root: Path = Path("/sys")


DEFAULT_SOAK_PATHS = SoakPaths()


@dataclass(frozen=True, slots=True)
class SoakObservation:
    warmup_peaks: dict[str, int]
    measured_peaks: dict[str, int]
    warmup_loss: float | None
    end_loss: float | None
    minute_samples: list[JsonObject]
    crash_reason: str | None = None
    vmhwm_reset_supported: bool = True
    warmup_steps: int = 0
    measured_steps: int = 0


def soak_route_table(repo_root: Path) -> tuple[SoakRouteSpec, ...]:
    """Pre-declared soak workload table for all shipping routes in benchmarks/route-names.json."""
    routes = json.loads((repo_root / "benchmarks/route-names.json").read_bytes())["routes"]
    out: list[SoakRouteSpec] = []
    for row in routes:
        eng, back, dev = str(row["engine_id"]), str(row["backend_id"]), str(row["device"])
        if dev == "GPU":
            eager = eng == "rust_burn"
            out.append(
                SoakRouteSpec(
                    eng,
                    back,
                    dev,
                    "network_1" if eager else "network_2",
                    64,
                    "adamw32",
                    "eager GPU; steps < 1 min" if eager else "compiled GPU; sustained VRAM/GTT",
                )
            )
        else:
            edu = eng in {"dotnet_educational", "rust_educational"}
            out.append(
                SoakRouteSpec(
                    eng,
                    back,
                    dev,
                    "network_1",
                    1 if edu else 64,
                    "adamw32",
                    "scalar educational CPU; steps/min" if edu else "optimized/compiled CPU load",
                )
            )
    return tuple(out)


def soak_route_spec(
    repo_root: Path, engine_id: str, backend_id: str, device: str | None = None
) -> SoakRouteSpec:
    """Resolve one shipping workload; an omitted device must leave exactly one route."""
    selected_device = None if device is None else device.upper()
    matches = [
        spec
        for spec in soak_route_table(repo_root)
        if (spec.engine_id, spec.backend_id) == (engine_id, backend_id)
        and (selected_device is None or spec.device == selected_device)
    ]
    name = f"{engine_id!r}/{backend_id!r}"
    if selected_device is not None:
        name += f" on {selected_device!r}"
    if not matches:
        raise ValueError(f"unknown soak route {name}")
    if len(matches) != 1:
        hint = "; pass --device CPU or GPU" if selected_device is None else ""
        raise ValueError(f"ambiguous soak route {name}{hint}")
    return matches[0]

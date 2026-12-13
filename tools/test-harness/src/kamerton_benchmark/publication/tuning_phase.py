"""Which launches may tune saved choices: one untimed fill, never a checked or timed run.

JAX and Reactant on a graphics card read KAMERTON_TUNING_PHASE. Under ``replay`` they compile
with the saved choices only and refuse a missing one instead of tuning it, so a cold store needs
one earlier launch under ``tuning``. That fill is the route's prepared correctness plan, run
untimed with the harness phase set to ``tuning``: the engine tunes into the route's declared
roots, the harness records the saved-choice manifest before and after, and the run is then
refused, so a tuning launch never becomes a checked or timed result. Checked and timed launches
name ``replay``; their own before/after manifests then prove they tuned nothing.

CubeCL (Burn ROCm, CubeCL HIP) reads no phase: any run of it that tunes is refused by the
after-run manifest, so its first cold run is its fill.
"""

from __future__ import annotations

from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
)
from ..machine.measurement_fitness import physical_target

PHASE_ENGINES = frozenset({"python_jax", "julia"})
FILL_SCHEMA = "kamerton.tuning-fill/v1"
FILL_RECORD = "tuning-fill.json"
_MANIFEST_FIELDS = ("tuning_choices", "tuning_choices_sha256")


def reads_tuning_phase(execution: JsonObject, route: JsonObject | None) -> bool:
    """Whether the engine child honours the phase: JAX or Reactant on a graphics card.

    The route is the authenticated layout route: Reactant's wire target ``native`` names its
    physical device only through it.
    """
    engine = execution.get("engine_id")
    expects_phase = engine == "python_jax" or (
        engine == "julia"
        and execution.get("backend_id") == "reactant_xla"
        and execution.get("provider_id") == "reactant_project_owned_optimizer"
    )
    return expects_phase and physical_target(execution, route) == "gpu"


def require_launch_phase(
    execution: JsonObject, route: JsonObject | None, phase: str | None, *, measured: bool
) -> None:
    """Admit replay, or tuning for an untimed fill; refuse everything else before launch."""
    if not reads_tuning_phase(execution, route) or phase == "replay":
        return
    if phase == "tuning" and not measured:
        return
    raise BenchmarkError(
        "BENCH_SAME_COMPUTATION",
        "timed XLA runs require replay"
        if measured
        else "checked XLA runs require replay; only an untimed fill names tuning",
    )


def refuse_tuning_fill(
    binding: JsonObject, launched: JsonObject, finished: JsonObject, directory: Path
) -> None:
    """After an untimed tuning launch, retain both manifests and refuse the run as a result.

    ``launched`` is the same-computation record taken at launch and ``finished`` the one
    recomputed after the run; any other launch returns without writing anything.
    """
    settings = require_object(launched["execution_settings"], "execution settings")
    execution = require_object(binding["requested_execution"], "execution")
    if settings["tuning_phase"] != "tuning" or execution.get("engine_id") not in PHASE_ENGINES:
        return
    if not reads_tuning_phase(execution, require_object(binding["route"], "route")):
        return
    record: JsonObject = {
        "schema": FILL_SCHEMA,
        "tuning_store": settings["tuning_store"],
        "before": {field: launched[field] for field in _MANIFEST_FIELDS},
        "after": {field: finished[field] for field in _MANIFEST_FIELDS},
        "timed": False,
        "checked": False,
    }
    # A run names its work folder through the state root's open handle (/proc/self/fd/N), the
    # way the runtime recheck writes there; the record is created once, never replaced.
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / FILL_RECORD).open("xb") as stream:
            stream.write(canonical_json_bytes(record))
    except OSError as error:
        raise BenchmarkError("BENCH_FILE_CREATE", f"cannot create {FILL_RECORD}") from error
    raise BenchmarkError(
        "BENCH_TUNING_FILL",
        f"untimed tuning launch left saved choices {finished['tuning_choices_sha256']} "
        f"(recorded in {FILL_RECORD} beside the runtime recheck); a tuning launch is never a "
        "checked or timed result: check and time this route with KAMERTON_TUNING_PHASE=replay",
    )


__all__ = [
    "FILL_RECORD",
    "FILL_SCHEMA",
    "PHASE_ENGINES",
    "reads_tuning_phase",
    "refuse_tuning_fill",
    "require_launch_phase",
]

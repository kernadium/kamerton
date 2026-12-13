"""One compilation doorway for ordinary programs and saved-choice replay.

The launch environment chooses tuning or replay before imports. Both checked and timed
launches use replay with the same store. Replay never retries a missing choice with tuning.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import jax

from . import autotune_policy as policy

if TYPE_CHECKING:
    from kamerton_jax.kernels.compilation_types import CompiledProgram

PHASE_SETTING = "KAMERTON_TUNING_PHASE"


@dataclass(slots=True)
class _LaunchPolicy:
    phase: str | None = None


_LAUNCH = _LaunchPolicy()


def process_phase() -> policy._CompilePhase:
    """Freeze the launch policy, refusing a late environment change instead of mixing modes."""
    phase = os.environ.get(PHASE_SETTING, "tuning")
    if phase not in {"tuning", "replay"}:
        raise ValueError("JAX tuning phase must be tuning or replay")
    if _LAUNCH.phase is not None and phase != _LAUNCH.phase:
        raise ValueError("JAX tuning phase changed after program construction")
    _LAUNCH.phase = phase
    return policy._CompilePhase.TUNING if phase == "tuning" else policy._CompilePhase.CONFORMANCE


def compile_program[**Parameters, Result](
    function: Callable[Parameters, Result],
    *,
    static_argnames: str | tuple[str, ...] | None = None,
    compiler_options: Mapping[str, policy._CompilerOption] | None = None,
) -> CompiledProgram[Parameters, Result]:
    """Preserve JAX's ordinary callable/lowering surface and every numerical option."""
    with policy._phase_scope(process_phase()):
        options = policy._compiler_options(compiler_options)
    return cast(
        "CompiledProgram[Parameters, Result]",
        jax.jit(function, static_argnames=static_argnames, compiler_options=options),
    )

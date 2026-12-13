"""Ordinary numerical programs use the launch policy, including their lowering surface."""

from collections.abc import Callable

import jax
import pytest

from kamerton_jax._internal import autotune_policy as policy
from kamerton_jax._internal import compilation
from kamerton_jax.kernels.compilation_port import compile_program


@pytest.mark.parametrize(
    ("phase", "read_only"),
    (pytest.param("tuning", False, id="tuning"), pytest.param("replay", True, id="replay")),
)
def test_should_compile_with_saved_choice_policy_when_an_ordinary_program_is_constructed(
    phase: str, read_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual compilation doorway and a host-only JAX call recorder.
    monkeypatch.setattr(compilation._LAUNCH, "phase", None)
    monkeypatch.setenv(compilation.PHASE_SETTING, phase)
    captured: list[dict[str, object]] = []

    def record(
        function: Callable[[int], int],
        *,
        static_argnames: str | tuple[str, ...] | None,
        compiler_options: dict[str, policy._CompilerOption],
    ) -> Callable[[int], int]:
        captured.append({"static": static_argnames, **compiler_options})
        return function

    monkeypatch.setattr(jax, "jit", record)
    # When: an ordinary program supplies its existing numerical option.
    program = compile_program(
        lambda value: value + 1, compiler_options={"xla_cpu_enable_fast_math": False}
    )
    # Then: cache policy and numerical option coexist, without replacing the callable.
    assert program(1) == 2
    assert compile_program is compilation.compile_program
    assert captured == [
        {
            "static": None,
            "xla_cpu_enable_fast_math": False,
            "xla_gpu_experimental_autotune_cache_mode": 2 if read_only else 1,
            "xla_gpu_require_complete_aot_autotune_results": read_only,
        }
    ]


def test_should_refuse_policy_change_when_programs_already_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a process whose launch selected replay.
    monkeypatch.setattr(compilation._LAUNCH, "phase", None)
    monkeypatch.setenv(compilation.PHASE_SETTING, "replay")
    assert compilation.process_phase() is policy._CompilePhase.CONFORMANCE
    # When: later code tries to turn tuning back on.
    monkeypatch.setenv(compilation.PHASE_SETTING, "tuning")
    # Then: admission refuses a mixed-policy process.
    with pytest.raises(ValueError, match="changed after"):
        compilation.process_phase()


def test_should_refuse_unknown_policy_when_a_launch_misspells_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an unrecognized launch policy.
    monkeypatch.setattr(compilation._LAUNCH, "phase", None)
    monkeypatch.setenv(compilation.PHASE_SETTING, "read")
    # When: compilation inspects the launch policy.
    with pytest.raises(ValueError, match="tuning or replay") as caught:
        compilation.process_phase()
    # Then: there is no best-effort fallback to tuning.
    assert "tuning or replay" in str(caught.value)

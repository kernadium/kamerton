"""Private phase and Lowered.compile HOST controls; no JAX/device import or compilation."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import pytest

from kamerton_jax._internal import autotune_policy as policy

_READ_MODE = 2


class _Lowered:
    def __init__(self) -> None:
        self.options: list[dict[str, policy._CompilerOption]] = []

    def compile(self, compiler_options: dict[str, policy._CompilerOption]) -> Callable[[int], int]:
        self.options.append(compiler_options)
        return lambda value: value


class WhenPrivateCompilationIsScoped:
    def should_propagate_a_missing_choice_without_retrying_tuning(self) -> None:
        # Given: a HOST seam that reports a missing choice at the compiler doorway.
        class MissingChoice(_Lowered):
            def compile(
                self, compiler_options: dict[str, policy._CompilerOption]
            ) -> Callable[[int], int]:
                self.options.append(compiler_options)
                raise LookupError("No cached config found for HLO instr")

        lowered = MissingChoice()
        # When: a private timing invocation fails at that doorway.
        with (
            policy._phase_scope(policy._CompilePhase.TIMING),
            pytest.raises(LookupError, match="No cached config"),
        ):
            policy._compile_lowered(lowered)
        # Then: only one READ/complete request was made; no UPDATE retry occurred.
        assert lowered.options == [
            {
                "xla_gpu_experimental_autotune_cache_mode": 2,
                "xla_gpu_require_complete_aot_autotune_results": True,
            }
        ]

    def should_default_to_update_without_changing_numerical_options(self) -> None:
        # Given: an ordinary numerical threshold and a HOST-only lowered seam.
        lowered = _Lowered()
        original = {"xla_gpu_gemm_rewrite_size_threshold": 100}
        # When: the private adapter is invoked with no phase scope.
        compiled = policy._compile_lowered(lowered, original)
        # Then: default tuning owns only UPDATE/completeFalse and leaves the input unchanged.
        assert lowered.options == [
            {
                **original,
                "xla_gpu_experimental_autotune_cache_mode": 1,
                "xla_gpu_require_complete_aot_autotune_results": False,
            }
        ]
        assert original == {"xla_gpu_gemm_rewrite_size_threshold": 100}
        sample = 7
        assert compiled(sample) == sample

    @pytest.mark.parametrize(
        "phase",
        (policy._CompilePhase.CONFORMANCE, policy._CompilePhase.TIMING),
        ids=("conformance", "timing"),
    )
    def should_apply_read_and_complete_only_in_the_engine_scope(
        self, phase: policy._CompilePhase
    ) -> None:
        # Given: the same lowered seam for an engine-selected private replay scope.
        lowered = _Lowered()
        # When: conformance or timing reaches the per-compilation adapter.
        with policy._phase_scope(phase):
            compiled = policy._compile_lowered(lowered)
        # Then: READ/completeTrue is delivered together and tuning is restored on exit.
        assert lowered.options == [
            {
                "xla_gpu_experimental_autotune_cache_mode": 2,
                "xla_gpu_require_complete_aot_autotune_results": True,
            }
        ]
        sample = 9
        assert compiled(sample) == sample
        assert policy._compiler_options()["xla_gpu_experimental_autotune_cache_mode"] == 1

    def should_restore_nested_scopes_even_when_the_inner_compilation_fails(self) -> None:
        # Given: private replay with an inner tuning scope that raises before publication.
        observed_modes: list[object] = []

        def _fail_in_tuning_scope() -> None:
            with policy._phase_scope(policy._CompilePhase.TUNING):
                observed_modes.append(
                    policy._compiler_options()["xla_gpu_experimental_autotune_cache_mode"]
                )
                raise RuntimeError("planted compile failure")

        with policy._phase_scope(policy._CompilePhase.CONFORMANCE):
            # When: an inner scope exits exceptionally.
            with pytest.raises(RuntimeError, match="planted compile failure"):
                _fail_in_tuning_scope()
            # Then: replay remains complete, and outer teardown restores the default.
            assert observed_modes == [1]
            assert (
                policy._compiler_options()["xla_gpu_require_complete_aot_autotune_results"] is True
            )
        assert policy._compiler_options()["xla_gpu_require_complete_aot_autotune_results"] is False

    def should_not_leak_private_replay_into_an_independent_thread(self) -> None:
        # Given: a calling thread's private replay scope and a separate HOST worker.
        with policy._phase_scope(policy._CompilePhase.TIMING):
            # When: the worker queries its own default policy.
            with ThreadPoolExecutor(max_workers=1) as executor:
                observed = executor.submit(policy._compiler_options).result()
            # Then: that unrelated invocation still tunes in UPDATE mode.
            assert observed["xla_gpu_experimental_autotune_cache_mode"] == 1
            assert observed["xla_gpu_require_complete_aot_autotune_results"] is False
            assert (
                policy._compiler_options()["xla_gpu_experimental_autotune_cache_mode"] == _READ_MODE
            )

    def should_reject_untyped_phase_instead_of_turning_it_into_replay(self) -> None:
        # Given: a foreign string rather than an internal phase member.
        phase = cast(policy._CompilePhase, "timing")
        # When: the private scope admits the value.
        with (
            pytest.raises(ValueError, match="engine-owned phase"),
            policy._phase_scope(phase),
        ):
            pytest.fail("foreign phase was entered")
        # Then: failure did not leave the default mode in READ.
        assert policy._compiler_options()["xla_gpu_experimental_autotune_cache_mode"] == 1

    @pytest.mark.parametrize(
        "name",
        (
            "xla_gpu_experimental_autotune_cache_mode",
            "xla_gpu_require_complete_aot_autotune_results",
            "xla_gpu_per_fusion_autotune_cache_dir",
            "xla_gpu_load_autotune_results_from",
            "xla_gpu_dump_autotune_results_to",
        ),
        ids=("mode", "completeness", "directory", "load", "dump"),
    )
    def should_refuse_override_instead_of_silently_merging_phase_options(self, name: str) -> None:
        # Given: original options attempting to preselect an owned cache policy.
        lowered = _Lowered()
        # When: private compilation admits the options.
        with pytest.raises(ValueError, match="phase owns"):
            policy._compile_lowered(lowered, {name: True})
        # Then: no compile doorway was reached and the phase remains unchanged.
        assert lowered.options == []
        assert policy._compiler_options()["xla_gpu_experimental_autotune_cache_mode"] == 1

    @pytest.mark.parametrize(
        "flags",
        (
            "--xla_gpu_require_complete_aot_autotune_results=true",
            "--xla_gpu_require_complete_aot_autotune_results=false",
            "--xla_gpu_experimental_autotune_cache_mode=read",
            "--noxla_gpu_require_complete_aot_autotune_results",
        ),
        ids=("complete-true", "complete-false", "read", "negated-complete"),
    )
    def should_keep_user_phase_overrides_refused_inside_private_replay(self, flags: str) -> None:
        # Given: user-supplied cache policy rather than internal compile options.
        environment = {"XLA_FLAGS": flags}
        # When: the ordinary guard checks it even while an internal replay scope exists.
        with (
            policy._phase_scope(policy._CompilePhase.CONFORMANCE),
            pytest.raises(ValueError, match="cache context owns"),
        ):
            policy.require_tuning_on(environment)
        # Then: the caller's bytes were neither rewritten nor admitted by the private scope.
        assert environment == {"XLA_FLAGS": flags}

    def should_leave_environment_namespace_and_choices_identical_across_private_phases(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one authenticated context and saved native bytes, without any GPU proof.
        flags = "--xla_gpu_gemm_rewrite_size_threshold=100"
        monkeypatch.setenv("XLA_FLAGS", flags)
        monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        environment = dict(os.environ)
        context = {"device": "authenticated-fixture", "xla_flags": flags}
        namespace = policy.select_namespace(tmp_path / "cache", context)
        (namespace / policy.CHOICE_CACHE / "fusion.textproto").write_bytes(b"fixture-choice")
        inventory = policy.choice_inventory(namespace)
        # When: private tune/replay scopes use their compile-option doorway.
        for phase in policy._CompilePhase:
            with policy._phase_scope(phase):
                policy._compile_lowered(_Lowered())
                assert policy.select_namespace(tmp_path / "cache", context) == namespace
        # Then: phase policy changed no environment, namespace identity or saved choice byte.
        assert dict(os.environ) == environment
        assert policy.choice_inventory(namespace) == inventory

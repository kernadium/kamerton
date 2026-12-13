"""Given/When/Then contracts for bounded autotune benchmarking and fixed-default-tile scope."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from kamerton_triton._internal import tile_choices
from kamerton_triton.kernels.dense._strided_product import (
    _AUTOTUNE_TIMED_RUNS,
    _AUTOTUNE_WARMUP_RUNS,
    CandidateBenchmarkRuntime,
    benchmark_kernel_candidate,
    launch_strided_product,
)
from kamerton_triton.kernels.errors import KernelError, KernelErrorCode
from tests.kernels.dense.test_tile_choices_contract import (
    _TUNED_TILE,
    _install,
    _product,
    _ProductModule,
)
from tests.kernels.kernel_launch_test_support import FAKE_DEFAULT_TILE


class WhenAutotuneBenchmarksACandidate:
    def should_run_fixed_bounded_synchronized_repeats_and_return_quantiles_in_ms(self) -> None:
        # Given: a fake synchronized device clock whose per-launch duration varies across repeats
        events: list[str] = []
        durations_ns = iter(range(1_000_000, (_AUTOTUNE_TIMED_RUNS + 1) * 1_000_000, 1_000_000))
        clock_value = 10_000_000
        in_timed_call = False

        def kernel_call() -> None:
            nonlocal clock_value
            events.append("kernel")
            if in_timed_call:
                clock_value += next(durations_ns)

        def synchronize() -> None:
            events.append("sync")

        def clear_cache() -> None:
            events.append("clear")

        def clock_ns() -> int:
            nonlocal in_timed_call
            in_timed_call = not in_timed_call
            return clock_value

        # When: benchmarking a candidate with the module's fixed repeat constants
        quantiles = benchmark_kernel_candidate(
            kernel_call,
            CandidateBenchmarkRuntime(
                synchronize=synchronize,
                clear_cache=clear_cache,
                clock_ns=clock_ns,
            ),
            quantiles=(0.0, 0.5, 1.0),
        )

        # Then: exact call counts run (1 initial + warmup + timed) with sync bracketing
        prefix = ["kernel", "sync", *(["clear", "kernel"] * _AUTOTUNE_WARMUP_RUNS), "sync"]
        assert quantiles == [1.0, (_AUTOTUNE_TIMED_RUNS + 1) / 2.0, float(_AUTOTUNE_TIMED_RUNS)]
        assert events.count("kernel") == 1 + _AUTOTUNE_WARMUP_RUNS + _AUTOTUNE_TIMED_RUNS
        assert events.count("clear") == _AUTOTUNE_WARMUP_RUNS + _AUTOTUNE_TIMED_RUNS
        assert events[: len(prefix)] == prefix
        assert events[len(prefix) :] == ["clear", "sync", "kernel", "sync"] * _AUTOTUNE_TIMED_RUNS

    def should_stay_bounded_even_when_elapsed_time_is_zero(self) -> None:
        # Given: a clock reporting zero elapsed time on every launch
        launches = 0

        def kernel_call() -> None:
            nonlocal launches
            launches += 1

        # When: benchmarking with the module's fixed repeat constants
        median_ms = benchmark_kernel_candidate(
            kernel_call,
            CandidateBenchmarkRuntime(
                synchronize=lambda: None,
                clear_cache=lambda: None,
                clock_ns=lambda: 123_456,
            ),
        )

        # Then: the repeat count remains strictly fixed rather than dividing by zero/noise
        assert median_ms == 0.0
        assert launches == 1 + _AUTOTUNE_WARMUP_RUNS + _AUTOTUNE_TIMED_RUNS


class WhenDefaultTileIsForcedForCapabilities:
    def should_run_default_tile_without_tuning_or_writing_on_a_cold_store(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a cold tuning store with KAMERTON_TRITON_TILE_TUNING=1 enabled
        _install(monkeypatch, tmp_path, tuning=True)
        module = _ProductModule()

        # When: a launch runs inside force_default_tile()
        with tile_choices.force_default_tile():
            evidence = launch_strided_product(module, _product())

        # Then: DEFAULT_TILE ran directly, the autotuner was never called, and nothing was written
        assert module._strided_matrix_product_autotuned_kernel.grids == []
        assert module._strided_matrix_product_kernel.grids == [(3, 4)]
        assert module.options[-1] == {
            "has_bias": False,
            "result_is_bfloat16": False,
            **FAKE_DEFAULT_TILE,
        }
        assert (evidence.choice_source, evidence.tile, evidence.store_sha256) == (
            "default",
            FAKE_DEFAULT_TILE,
            None,
        )
        assert list(tmp_path.iterdir()) == []

        # And after exiting the scope, normal tuning resumes cleanly
        tuned = launch_strided_product(module, _product())
        assert tuned.choice_source == "tuned"
        assert tuned.tile == _TUNED_TILE

    @pytest.mark.parametrize("tuning", (False, True), ids=("replay-mode", "tuning-mode"))
    def should_run_default_tile_and_ignore_saved_choices_on_a_populated_store(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tuning: bool
    ) -> None:
        # Given: a tuning store already populated with a non-default tuned tile for this launch key
        _install(monkeypatch, tmp_path, tuning=True)
        seeded = launch_strided_product(_ProductModule(), _product())
        store_file = tmp_path / seeded.store_path
        before_bytes = store_file.read_bytes()
        before_sha = sha256(before_bytes).hexdigest()
        assert json.loads(before_bytes)["choices"] == {seeded.launch_key: _TUNED_TILE}

        # When: a launch runs inside force_default_tile() under replay or tuning mode
        _install(monkeypatch, tmp_path, tuning=tuning)
        probe_module = _ProductModule()
        with tile_choices.force_default_tile():
            forced = launch_strided_product(probe_module, _product())

        # Then: DEFAULT_TILE ran (not the saved tuned tile), and the store bytes are untouched
        assert probe_module._strided_matrix_product_autotuned_kernel.grids == []
        assert probe_module._strided_matrix_product_kernel.grids == [(3, 4)]
        assert forced.choice_source == "default"
        assert forced.tile == FAKE_DEFAULT_TILE
        assert forced.store_sha256 is None
        assert sha256(store_file.read_bytes()).hexdigest() == before_sha

        # And outside force_default_tile(), replay still uses the saved tuned tile
        replay_module = _ProductModule()
        replayed = launch_strided_product(replay_module, _product())
        assert replayed.choice_source == "tuned"
        assert replayed.tile == _TUNED_TILE

    def should_still_refuse_invalid_tuning_env_inside_forced_default_tile_scope(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: an invalid KAMERTON_TRITON_TILE_TUNING value
        _install(monkeypatch, tmp_path, tuning=False)
        monkeypatch.setenv(tile_choices.TUNING_SETTING, "invalid")
        module = _ProductModule()

        # When: a launch runs inside force_default_tile()
        with pytest.raises(KernelError) as exc_info, tile_choices.force_default_tile():
            launch_strided_product(module, _product())

        # Then: machine_store validation still fails closed before launching any kernel
        assert exc_info.value.code is KernelErrorCode.TILE_CHOICE_INVALID
        assert module._strided_matrix_product_kernel.grids == []

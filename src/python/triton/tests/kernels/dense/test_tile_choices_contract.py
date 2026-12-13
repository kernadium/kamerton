"""Given/When/Then contracts for the dense product's per-machine tile choices on CPU doubles.

A tuning process times the candidates with the tuner and saves the fastest; every other process
replays the saved tile, or the kernel's default tile when the store has none for the launch key,
and each launch reports which. The store, its file and the launch arguments are real; only the
device identity query and the kernels are doubles, so no GPU is needed.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import torch

from kamerton_triton._internal import tile_choices, torch_backend
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.kernels.dense._strided_product import (
    StridedOperand,
    StridedProduct,
    launch_strided_product,
)
from tests.kernels.kernel_launch_test_support import (
    FAKE_DEFAULT_TILE,
    FakeProductKernel,
    consume_compile_policy,
)
from tests.kernels.kernel_view_test_support import view

_TUNED_TILE: Final = {**FAKE_DEFAULT_TILE, "block_rows": 4, "num_warps": 2}
_SIMULATED_DEVICE: Final = {
    "architecture": "simulated-architecture",
    "hip_runtime": "simulated-hip-runtime",
    "name": "simulated device",
    "uuid": "simulated-uuid",
}


@dataclass(frozen=True)
class _TunedConfiguration:
    kwargs: dict[str, int]
    num_warps: int
    num_stages: int


class _FakeTuner:
    """Times nothing: records the grid it was given and reports one candidate as fastest."""

    def __init__(self) -> None:
        block_names = ("block_rows", "block_columns", "block_shared")
        self.best_config = _TunedConfiguration(
            {name: _TUNED_TILE[name] for name in block_names},
            _TUNED_TILE["num_warps"],
            _TUNED_TILE["num_stages"],
        )
        self.grids: list[tuple[int, int]] = []

    def __getitem__(
        self, grid: Callable[[Mapping[str, int]], tuple[int, int]]
    ) -> Callable[..., None]:
        def launch(*_arguments: object, **options: object) -> None:
            consume_compile_policy(options)
            self.grids.append(grid(_TUNED_TILE))

        return launch


class _ProductModule:
    TILE_CANDIDATES: tuple[dict[str, int], ...] = (FAKE_DEFAULT_TILE, _TUNED_TILE)
    DEFAULT_TILE: dict[str, int] = FAKE_DEFAULT_TILE
    TRITON_VERSION = "fake-triton"

    def __init__(self) -> None:
        self.options: list[dict[str, object]] = []
        self._strided_matrix_product_kernel = FakeProductKernel(self._launch)
        self._strided_matrix_product_autotuned_kernel = _FakeTuner()

    def _launch(self, *_arguments: object, **options: object) -> None:
        self.options.append(options)


def _product() -> StridedProduct:
    left = view([[1.0, 2.0, 3.0]] * 5)
    right = view([[1.0] * 7] * 3)
    return StridedProduct(
        StridedOperand(left, 3, 1),
        StridedOperand(right, 1, 7),
        None,
        torch.empty((5, 7)),
        ElementDataType.FP32,
        torch.zeros((1,), dtype=torch.int32),
        (5, 7, 3),
    )


def _install(monkeypatch: pytest.MonkeyPatch, root: Path, *, tuning: bool) -> None:
    monkeypatch.setattr(torch_backend, "runtime_device_identity", lambda _view: _SIMULATED_DEVICE)
    monkeypatch.setenv(tile_choices.TUNING_STORE_SETTING, str(root))
    if tuning:
        monkeypatch.setenv(tile_choices.TUNING_SETTING, "1")
    else:
        monkeypatch.delenv(tile_choices.TUNING_SETTING, raising=False)


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected the tile choice to be refused")


class WhenNoTuningProcessSavedATile:
    def should_run_the_default_tile_and_report_it_without_writing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: an empty tile-choice root and a process that only replays
        _install(monkeypatch, tmp_path, tuning=False)
        module = _ProductModule()

        # When: one product launches
        evidence = launch_strided_product(module, _product())

        # Then: the default tile ran, the evidence says so, and the root is still empty
        assert module.options[-1] == {
            "has_bias": False,
            "result_is_bfloat16": False,
            **FAKE_DEFAULT_TILE,
        }
        assert module._strided_matrix_product_kernel.grids == [(3, 4)]
        assert (evidence.choice_source, evidence.tile, evidence.store_sha256) == (
            "default",
            FAKE_DEFAULT_TILE,
            None,
        )
        assert list(tmp_path.iterdir()) == []


class WhenATuningProcessMeetsANewLaunchKey:
    def should_save_the_tuned_tile_that_a_later_replay_runs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a tuning process, then a replaying process on the same machine and root
        _install(monkeypatch, tmp_path, tuning=True)
        tuning_module = _ProductModule()
        tuned = launch_strided_product(tuning_module, _product())
        _install(monkeypatch, tmp_path, tuning=False)
        replay_module = _ProductModule()

        # When: the replaying process launches the same product
        replayed = launch_strided_product(replay_module, _product())

        # Then: both report the tuned tile from the one store file whose bytes they name
        store_file = tmp_path / replayed.store_path
        assert tuning_module._strided_matrix_product_autotuned_kernel.grids == [(2, 4)]
        assert replay_module._strided_matrix_product_kernel.grids == [(2, 4)]
        assert (tuned.choice_source, replayed.choice_source) == ("tuned", "tuned")
        assert tuned.tile == replayed.tile == _TUNED_TILE
        assert (
            tuned.store_sha256
            == replayed.store_sha256
            == sha256(store_file.read_bytes()).hexdigest()
        )
        assert list((tmp_path / "triton-tile-choices").iterdir()) == [store_file]
        assert json.loads(store_file.read_bytes())["choices"] == {replayed.launch_key: _TUNED_TILE}


class WhenTheStoreCannotBeTrusted:
    @pytest.mark.parametrize(
        "corruption",
        (
            pytest.param("not-a-candidate", id="tile-outside-the-candidates"),
            pytest.param("foreign-machine", id="identity-of-another-machine"),
            pytest.param("not-json", id="unreadable-store"),
        ),
    )
    def should_refuse_the_launch_with_a_typed_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, corruption: str
    ) -> None:
        # Given: a tuned store file, then edited, replaced by another machine's or garbled
        _install(monkeypatch, tmp_path, tuning=True)
        store_file = tmp_path / launch_strided_product(_ProductModule(), _product()).store_path
        document = json.loads(store_file.read_bytes())
        if corruption == "not-a-candidate":
            for tile in document["choices"].values():
                tile["block_rows"] = 3
        if corruption == "foreign-machine":
            document["identity"]["device"]["uuid"] = "another-uuid"
        payload = b"{" if corruption == "not-json" else json.dumps(document).encode()
        store_file.write_bytes(payload)
        _install(monkeypatch, tmp_path, tuning=False)

        # When: a replaying process opens the store for its launch
        error = _capture_kernel_error(lambda: launch_strided_product(_ProductModule(), _product()))

        # Then: the launch is refused before any tile runs
        assert error.code is KernelErrorCode.TILE_CHOICE_INVALID


class WhenTheTuningSettingIsMalformed:
    def should_refuse_instead_of_guessing_the_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a tuning setting other than 1 or nothing
        _install(monkeypatch, tmp_path, tuning=False)
        monkeypatch.setenv(tile_choices.TUNING_SETTING, "yes")

        # When: a product launches
        error = _capture_kernel_error(lambda: launch_strided_product(_ProductModule(), _product()))

        # Then: the mode is refused, naming the setting
        assert error.code is KernelErrorCode.TILE_CHOICE_INVALID
        assert tile_choices.TUNING_SETTING in str(error)


class WhenTheMachineIdentityChanges:
    def should_keep_each_device_in_its_own_store_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: one root and two devices that differ only in UUID
        _install(monkeypatch, tmp_path, tuning=False)
        reference = view([1.0])
        kernel = tile_choices.KernelTuningIdentity("triton", "source", (FAKE_DEFAULT_TILE,))
        first = tile_choices.machine_store(reference, kernel)
        other = {**_SIMULATED_DEVICE, "uuid": "other-uuid"}
        monkeypatch.setattr(torch_backend, "runtime_device_identity", lambda _view: other)

        # When: the store for the second device opens
        second = tile_choices.machine_store(reference, kernel)

        # Then: the two devices never share saved choices
        assert first.path != second.path
        assert first.path.parent == second.path.parent == tmp_path / "triton-tile-choices"


class WhenOnlyReplaying:
    def should_refuse_to_save_a_tile(self, tmp_path: Path) -> None:
        # Given: a store opened by a replaying process
        store = tile_choices.TileChoiceStore(tmp_path, {}, (FAKE_DEFAULT_TILE,), tuning=False)

        # When: something tries to save a tile through it
        with pytest.raises(tile_choices.TileChoiceError) as refused:
            store.save("launch", FAKE_DEFAULT_TILE)

        # Then: nothing is written
        assert "only a tuning process" in str(refused.value)
        assert list(tmp_path.iterdir()) == []


class WhenTheRootIsRelative:
    def should_refuse_the_store(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a relative tile-choice root
        monkeypatch.setattr(
            torch_backend, "runtime_device_identity", lambda _view: _SIMULATED_DEVICE
        )
        monkeypatch.setenv(tile_choices.TUNING_STORE_SETTING, "relative-root")
        kernel = tile_choices.KernelTuningIdentity("triton", "source", (FAKE_DEFAULT_TILE,))

        # When: the store opens
        with pytest.raises(tile_choices.TileChoiceError) as refused:
            tile_choices.machine_store(view([1.0]), kernel)

        # Then: the root is refused, never resolved against the working directory
        assert "absolute" in str(refused.value)


class WhenLaunchEvidenceIsExported:
    def should_record_session_diagnostics_per_launch_key_when_opt_in_is_enabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: an empty tuning store and an explicit opt-in session-diagnostic path
        evidence_path = tmp_path / "evidence" / "tile-choices.json"
        monkeypatch.setenv(tile_choices.EVIDENCE_PATH_SETTING, str(evidence_path))
        _install(monkeypatch, tmp_path / "store", tuning=False)
        tile_choices.reset_observed_launch_choices()

        # When: default, tuned, and replay launches run and export session diagnostics
        default_ev = launch_strided_product(_ProductModule(), _product())
        written_default = tile_choices.export_observed_tile_choices_if_configured()
        assert written_default == evidence_path
        default_doc = json.loads(evidence_path.read_bytes())

        _install(monkeypatch, tmp_path / "store", tuning=True)
        tile_choices.reset_observed_launch_choices()
        tuned_ev = launch_strided_product(_ProductModule(), _product())
        tile_choices.export_observed_tile_choices_if_configured()
        tuned_doc = json.loads(evidence_path.read_bytes())

        _install(monkeypatch, tmp_path / "store", tuning=False)
        tile_choices._STORES.clear()
        tile_choices.reset_observed_launch_choices()
        launch_strided_product(_ProductModule(), _product())
        launch_strided_product(_ProductModule(), _product())
        tile_choices.export_observed_tile_choices_if_configured()
        replay_doc = json.loads(evidence_path.read_bytes())

        # Then: each phase writes session_diagnostic data (never scored measured_launch_choices)
        assert default_doc["schema"] == "kamerton.triton-tile-choice-session-diagnostic/v1"
        assert default_doc["scope"] == "session_diagnostic"
        assert "measured_launch_choices" not in default_doc
        assert default_doc["all_tuned"] is False
        assert default_doc["tuning_enabled"] is False
        assert default_doc["launch_keys"][default_ev.launch_key]["choice_source"] == "default"
        assert (
            default_doc["launch_keys"][default_ev.launch_key]["launch_key"] == default_ev.launch_key
        )
        assert default_doc["launch_keys"][default_ev.launch_key]["launch_count"] == 1
        assert tuned_doc["scope"] == "session_diagnostic"
        assert tuned_doc["all_tuned"] is True
        assert tuned_doc["tuning_enabled"] is True
        assert tuned_doc["launch_keys"][tuned_ev.launch_key]["choice_source"] == "tuned"
        assert replay_doc["scope"] == "session_diagnostic"
        assert replay_doc["all_tuned"] is True
        assert replay_doc["tuning_enabled"] is False
        assert replay_doc["launch_keys"][tuned_ev.launch_key]["choice_source"] == "tuned"
        assert replay_doc["launch_keys"][tuned_ev.launch_key]["launch_count"] == 2
        assert replay_doc["launch_keys"][tuned_ev.launch_key]["store_sha256"] == (
            tuned_ev.store_sha256
        )
        assert default_doc["session_launch_choices"] == [
            {"choice_source": "default", "launch_key": default_ev.launch_key}
        ]
        assert replay_doc["session_launch_choices"] == [
            {
                "choice_source": "tuned",
                "launch_key": tuned_ev.launch_key,
                "store_path": tuned_ev.store_path,
            }
        ]
        assert "measured_launch_choices" not in replay_doc
        assert tuned_ev.store_path.startswith("triton-tile-choices/")

    def should_fail_closed_to_default_when_a_session_mixes_default_and_tuned_for_one_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: opt-in collection enabled across a default launch followed by a tuned launch
        evidence_path = tmp_path / "evidence" / "mixed.json"
        monkeypatch.setenv(tile_choices.EVIDENCE_PATH_SETTING, str(evidence_path))
        _install(monkeypatch, tmp_path / "store", tuning=False)
        tile_choices.reset_observed_launch_choices()
        first = launch_strided_product(_ProductModule(), _product())
        _install(monkeypatch, tmp_path / "store", tuning=True)
        second = launch_strided_product(_ProductModule(), _product())

        # When: session diagnostics are exported without resetting between launches
        tile_choices.export_observed_tile_choices_if_configured()
        mixed_doc = json.loads(evidence_path.read_bytes())

        # Then: the session summary fails closed to default and counts both launches
        assert (first.choice_source, second.choice_source) == ("default", "tuned")
        assert mixed_doc["scope"] == "session_diagnostic"
        assert mixed_doc["all_tuned"] is False
        assert mixed_doc["launch_keys"][first.launch_key]["choice_source"] == "default"
        assert mixed_doc["launch_keys"][first.launch_key]["launch_count"] == 2
        assert mixed_doc["session_launch_choices"] == [
            {"choice_source": "default", "launch_key": first.launch_key}
        ]

    def should_skip_all_bookkeeping_and_retain_zero_entries_when_collection_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: collection disabled (env path unset) and a forbidden lock double
        monkeypatch.delenv(tile_choices.EVIDENCE_PATH_SETTING, raising=False)
        tile_choices.reset_observed_launch_choices()
        _install(monkeypatch, tmp_path / "store", tuning=False)

        class _ForbiddenLock:
            def __enter__(self) -> None:
                raise AssertionError("lock must not be acquired when collection is disabled")

            def __exit__(self, *_args: object) -> None:
                return None

        monkeypatch.setattr(tile_choices, "_EVIDENCE_LOCK", _ForbiddenLock())

        # When: ordinary library launches execute with collection disabled
        evidence = launch_strided_product(_ProductModule(), _product())

        # Then: per-launch return evidence works while zero entries are retained or locked
        assert evidence.choice_source == "default"
        assert tile_choices._OBSERVED_LAUNCHES == {}
        assert tile_choices.export_observed_tile_choices_if_configured() is None

    def should_refuse_relative_evidence_export_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a relative session-diagnostic export path
        monkeypatch.setenv(tile_choices.EVIDENCE_PATH_SETTING, "relative/evidence.json")
        # When: exporting observed tile choices to a relative path
        with pytest.raises(tile_choices.TileChoiceError, match="absolute") as exc_info:
            tile_choices.export_observed_tile_choices_if_configured()

        # Then: exporting fails closed
        assert exc_info.value is not None

    def should_clear_store_lookup_cache_on_save_and_key_on_tuning_settings(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a tuning store whose lookup cache is populated and then updated via save()
        store = tile_choices.TileChoiceStore(
            tmp_path / "root_a", {}, (FAKE_DEFAULT_TILE, _TUNED_TILE), tuning=True
        )
        store.save("launch-a", FAKE_DEFAULT_TILE)
        first = store.resolve_replay("launch-a", FAKE_DEFAULT_TILE)
        assert first is not None and store._lookup_cache

        # When: a subsequent save writes to the store and tuning settings switch roots/modes
        store.save("launch-a", _TUNED_TILE)
        cache_empty_after_save = not store._lookup_cache
        refreshed = store.resolve_replay("launch-a", FAKE_DEFAULT_TILE)
        _install(monkeypatch, tmp_path / "root_a", tuning=False)
        replay_a = tile_choices.machine_store(
            view([1.0]), tile_choices.KernelTuningIdentity("t", "s", (FAKE_DEFAULT_TILE,))
        )
        _install(monkeypatch, tmp_path / "root_b", tuning=False)
        replay_b = tile_choices.machine_store(
            view([1.0]), tile_choices.KernelTuningIdentity("t", "s", (FAKE_DEFAULT_TILE,))
        )
        _install(monkeypatch, tmp_path / "root_b", tuning=True)
        tune_b = tile_choices.machine_store(
            view([1.0]), tile_choices.KernelTuningIdentity("t", "s", (FAKE_DEFAULT_TILE,))
        )

        # Then: save clears stale cached entries and distinct tuning roots/modes stay isolated
        assert cache_empty_after_save
        assert refreshed is not None and refreshed[0] == _TUNED_TILE
        assert refreshed[1].store_sha256 != first[1].store_sha256
        assert replay_a is not replay_b and replay_b is not tune_b

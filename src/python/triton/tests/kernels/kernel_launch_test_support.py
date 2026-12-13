"""The strict compile option every fake kernel launch must receive, then consume.

Production launches pass ``enable_fp_fusion=STRICT_ENABLE_FP_FUSION`` (a Triton compile option,
not a kernel argument). Fake launchers wrap their host action with ``strict_launch`` so a launch
without the option, or with any other value, fails the CPU contract instead of passing silently.
``FakeKernel`` is the shared fake launcher of the kernel host-contract tests; ``FakeProductKernels``
and ``replay_default_tiles`` stand in for the strided product kernel and its tile-choice store.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from kamerton_triton._internal import tile_choices
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION


def consume_compile_policy(keywords: dict[str, object]) -> dict[str, object]:
    """Require exactly the strict compile option and return the remaining launch keywords."""

    remaining = dict(keywords)
    if "enable_fp_fusion" not in remaining:
        raise TypeError("an python_triton kernel launch omitted enable_fp_fusion")
    if remaining.pop("enable_fp_fusion") is not STRICT_ENABLE_FP_FUSION:
        raise TypeError("an python_triton kernel launch did not pass the strict compile policy")
    return remaining


def strict_launch(action: Callable[..., None]) -> Callable[..., None]:
    """Wrap one fake launcher so it enforces and strips the compile option."""

    def launch(*arguments: object, **keywords: object) -> None:
        action(*arguments, **consume_compile_policy(keywords))

    return launch


class FakeKernel:
    """One fake JIT kernel: records each launch grid and runs its host action strictly."""

    def __init__(self, action: Callable[..., None]) -> None:
        self._action = action
        self.grids: list[tuple[int, ...]] = []

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        self.grids.append(grid)
        return strict_launch(self._action)


class FakeProductKernel(FakeKernel):
    """The fake strided product kernel, with the source key the tile-choice store reads."""

    cache_key = "fake-strided-product-kernel-source"


# The fake product routes' only tile; the grid divides each result side by it.
FAKE_DEFAULT_TILE: Final[dict[str, int]] = {
    "block_rows": 2,
    "block_columns": 2,
    "block_shared": 16,
    "num_warps": 1,
    "num_stages": 1,
}
# A tuning store that is never created: fake routes replay the default tile and never write.
_ABSENT_TUNING_STORE: Final = Path(__file__).parent / "absent-tuning-store"


# The route evidence of a launch the fakes stand in for: the default tile from an absent store.
SIMULATED_TILE_CHOICE: Final = tile_choices.TileChoiceEvidence(
    "simulated launch", FAKE_DEFAULT_TILE, "default", "triton-tile-choices/absent.json", None
)


class FakeProductKernels:
    """The tl.dot product surface of a fake dense or matrix kernel module."""

    TILE_CANDIDATES: tuple[dict[str, int], ...] = (FAKE_DEFAULT_TILE,)
    DEFAULT_TILE: dict[str, int] = FAKE_DEFAULT_TILE
    TRITON_VERSION = "fake-triton"

    def __init__(self, action: Callable[..., None]) -> None:
        self._strided_matrix_product_kernel = FakeProductKernel(action)
        self._strided_matrix_product_autotuned_kernel = FakeKernel(action)


def replay_default_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give fake product launches a store with no saved choice, so they run the default tile."""

    def store(
        _view: object, kernel: tile_choices.KernelTuningIdentity
    ) -> tile_choices.TileChoiceStore:
        return tile_choices.TileChoiceStore(
            _ABSENT_TUNING_STORE, {}, kernel.candidates, tuning=False
        )

    monkeypatch.setattr(tile_choices, "machine_store", store)

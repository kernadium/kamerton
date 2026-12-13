"""The results page: the hardware limit first, one row per engine, GPU and CPU column groups."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits.task_limits import DeviceLimits
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import MatrixFormat
from kamerton_benchmark.jsonio import JsonObject, JsonValue, require_object
from kamerton_benchmark.preview.preview_page import render_preview_page
from kamerton_benchmark.preview.preview_results import Cell
from kamerton_benchmark.preview.preview_routes import (
    EXECUTION_MODE_CAPTION,
    Network,
    Route,
    benchmark_networks,
)

from preview.preview_page_support import COMPLETE, create_preview_repository

_BURN_CPU = Route("rust-burn-cpu", "Rust", "Rust Burn", "CPU", 5, "rust_burn")
_BURN_GPU = Route("rust-burn-gpu", "Rust", "Rust Burn", "GPU", 5, "rust_burn")
_JAX_GPU = Route("python-jax-gpu", "Python", "Python JAX", "GPU", 4, "python_jax")
_NO_RUN = Cell(None, None, "no run yet", None)


def _page(
    routes: list[Route],
    networks: list[Network],
    shown: dict[tuple[str, str], Cell],
    limits: dict[str, DeviceLimits] | None = None,
) -> list[str]:
    cells = {
        (route.plan_id, network.label): shown.get((route.plan_id, network.label), _NO_RUN)
        for route in routes
        for network in networks
    }
    return render_preview_page(routes, networks, cells, limits=limits).splitlines()


def _table(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("|")]


def test_should_name_device_network_size_and_batch_in_each_heading_when_rendered(
    tmp_path: Path,
) -> None:
    # Given: the committed network profiles, with no large batch chosen yet.
    networks = benchmark_networks(create_preview_repository(tmp_path))

    # When: the page is rendered.
    header = _table(_page([_BURN_CPU], networks, {}))[0]

    # Then: GPU columns come first, then CPU, each network's batch 1 beside its large batch.
    assert header.startswith(
        "| Engine | GPU: Network 1 (8.47 M weights, 16.9 MB in BF16), batch 1: time per forward "
        "pass (ms) | GPU: Network 1 (8.47 M weights, 16.9 MB in BF16), large batch: time per "
        "forward pass (ms), examples per second | GPU: Network 2 (75.5 M weights, 151 MB in "
        "BF16), batch 1: time per forward pass (ms) |"
    )
    assert "| CPU: Network 1 (8.47 M weights, 16.9 MB in BF16), batch 1:" in header


def test_should_show_one_row_per_engine_when_it_has_gpu_and_cpu_routes() -> None:
    # Given: one engine with a CPU and a GPU route, each timed on network 1.
    network = Network("Network 1", "network_1")
    shown = {
        (_BURN_CPU.plan_id, network.label): Cell(COMPLETE, 1, None, None),
        (_BURN_GPU.plan_id, network.label): Cell(COMPLETE, 1, None, None),
    }

    # When: the page is rendered.
    rows = _table(_page([_BURN_CPU, _BURN_GPU], [network], shown))[2:]

    # Then: after the measured reference, the engine has one row with its GPU and its CPU time.
    assert [row.split(" | ")[0] for row in rows] == ["| Measured reference", "| Rust Burn"]
    assert rows[1].startswith("| Rust Burn | 2.61 | 2.61 |")
    assert "GPU Network 1: " in rows[1] and "<br>CPU Network 1: " in rows[1]


def test_should_say_the_limits_are_not_measured_yet_when_no_probe_runs_are_selected() -> None:
    # Given: no selection of hardware-limit probe runs.
    network = Network("Network 1", "network_1", model={"input_width": 32}, parameter_count=1)

    # When: the page is rendered.
    limit = _table(_page([_BURN_CPU], [network], {}))[2]

    # Then: the first row is the measured reference, saying each cell is not measured.
    assert limit == (
        "| Measured reference | not measured | not measured | not applicable "
        "| no measured reference probe runs selected |"
    )


def test_should_show_each_task_limit_and_its_bounding_resource_when_runs_are_selected() -> None:
    # Given: network 1 at batch 1 and a GPU with a measured BF16 peak and a memory copy.
    network = Network(
        "Network 1",
        "network_1",
        model={
            "input_width": 32,
            "model_width": 512,
            "intermediate_width": 1376,
            "block_count": 4,
            "output_width": 1,
            "output_bias": False,
        },
        parameter_count=8_473_600,
    )
    rung = MeasuredRung(
        "a" * 64,
        "rocblas",
        "b" * 64,
        MatrixFormat("bf16", "fp32", "bf16"),
        (4096, 4096, 4096),
        5e13,
        2e11,
        1 << 30,
        "test-gpu-identity",
        power_profile="performance",
        cache_bytes=2 << 20,
        power_policy_sha256="1" * 64,
    )

    # When: the page is rendered with that GPU's measured reference rates.
    limit = _table(_page([_BURN_GPU], [network], {}, {"GPU": DeviceLimits("GPU", (rung,))}))[2]

    # Then: the GPU cell is the memory time of 16.9 MB at 200 GB/s; the row names the rates.
    assert limit.startswith("| Measured reference | 0.0847 ms (memory bandwidth) | not measured |")
    assert "GPU: BF16 matrix 50.0 TFLOPS; copy of 1070 MB 200 GB/s" in limit


def test_should_render_jax_row_with_cell_caveats_only_when_jax_is_on_the_page() -> None:
    # Given: the JAX GPU route.
    network = Network("Network 1", "network_1")

    # When: the page is rendered.
    row = _table(_page([_JAX_GPU], [network], {}))[3]

    # Then: its row starts with the JAX label and lists only cell caveats.
    assert row.startswith("| Python JAX |")
    assert row.endswith("| GPU Network 1: no run yet |")


_REACTANT_GPU = Route(
    "julia-reactant-gpu",
    "Julia",
    "Julia Reactant",
    "GPU",
    2,
    "julia",
    execution_mode="compiled",
)


def _reactant_report(level: str) -> JsonObject:
    """A synthetic Reactant result whose producer toolchain records its XLA autotune level."""
    toolchain: list[JsonValue] = [
        {"name": "Reactant.jl", "version": "0.2.0"},
        {"name": "xla_gpu_autotune_level", "version": level},
        {
            "name": "xla_gpu_autotune_reason",
            "version": "chip_not_supported_by_reactant_prebuilt_library"
            if level == "0"
            else "chip_supported_by_reactant_prebuilt_library",
        },
    ]
    identity = require_object(COMPLETE["route_identity"], "route identity")
    producer: JsonObject = {"toolchain": toolchain}
    return {
        **COMPLETE,
        "route_identity": {
            **identity,
            "build_configuration": {"runtime_identity": {"producer": producer}},
        },
    }


@pytest.mark.parametrize(
    ("level", "shown"),
    [
        pytest.param("0", True, id="tuning-off"),
        pytest.param("3", False, id="tuned"),
    ],
)
def test_should_say_xla_tuning_is_off_when_a_reactant_result_ran_at_level_0(
    level: str, shown: bool
) -> None:
    # Given: a Julia Reactant GPU result recorded at this XLA autotune level.
    network = Network("Network 1", "network_1")
    cell = Cell(_reactant_report(level), 1, None, None)

    # When: the page is rendered.
    lines = _page([_REACTANT_GPU], [network], {(_REACTANT_GPU.plan_id, "Network 1"): cell})
    row = _table(lines)[3]

    # Then: only a level-0 result says so in its row, and the execution-mode caption follows.
    words = "XLA tuning off: Reactant's prebuilt library does not support this chip"
    assert row.startswith("| Julia Reactant (compiled) |")
    assert (words in row) is shown
    assert EXECUTION_MODE_CAPTION in lines

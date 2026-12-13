"""Facts for the GPU and number pages: conformance shapes, launch rules and exact BF16 stores.

Shapes come from the reference's scenario generator and SCEN-001; the launch rules are checked in
the C++ HIP and Kokkos sources (a page may only say what the code does); rounding examples are
computed exactly with the number-format decoder. The test machine's wave widths and its matrix
instruction's tile come from its hardware settings file (benchmarks/hardware/devices), with
their sources there; the one teaching constant no setting holds, an example workgroup size,
lives in ``data/teaching-constants.json`` with its reason, never in a page.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from .number_formats import FLOATS, decimal_string, round_value

_SHAPES = "canonical-reference/src/kamerton_canonical/runner/scenarios/scenario_generation.py"
_SCENARIO = "spec/decisions/SCEN-001.json"
_LAUNCH = "src/cpp/hip/source/backend/hip_device/kernel_launch.hpp"
_ELEMENTWISE = "src/cpp/hip/source/backend/residual_block/residual_block_forward_kernel.hip"
_MATRIX = "src/cpp/kokkos/source/backend/matrix_multiplication.cpp"
TEACHING = "tools/docs-site/data/teaching-constants.json"
TEST_MACHINE = "benchmarks/hardware/devices/strix-halo.json"
# What the pages say about the launch code, and the source text that must still say it.
_LAUNCH_RULES = (
    (_LAUNCH, "hipOccupancyMaxPotentialBlockSize"),
    (_ELEMENTWISE, "launch_occupancy_element_kernel<device_swiglu_forward_kernel>"),
    (_MATRIX, "kokkos_kernels_gemm_fp32"),
)
_BF16 = next(fmt for fmt in FLOATS if fmt.key == "bf16")
_FP32 = next(fmt for fmt in FLOATS if fmt.key == "fp32")


def gpu_input_paths(root: Path) -> tuple[Path, ...]:
    return tuple(
        root / relative
        for relative in (_SHAPES, _SCENARIO, _LAUNCH, _ELEMENTWISE, _MATRIX, TEACHING, TEST_MACHINE)
    )


def _grab(root: Path, relative: str, pattern: str) -> int:
    match = re.search(pattern, (root / relative).read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"{relative} does not contain what the GPU pages read: {pattern}")
    return int(match.group(1))


def _stored(value: Fraction, fmt: str = "bf16") -> Fraction:
    rounded, _ = round_value(_BF16 if fmt == "bf16" else _FP32, value)
    if rounded is None:
        raise ValueError("a rounding example overflowed")
    return rounded


def _add_one_stall(limit: int) -> dict[str, int]:
    """Add one again and again, storing the total in BF16 after every add."""
    total = Fraction(0)
    for step in range(1, limit + 1):
        following = _stored(total + 1)
        if following == total:
            return {"stall_step": step, "stuck_at": int(total)}
        total = following
    raise ValueError("adding one in BF16 did not stall within the example's range")


def _example(text: str) -> dict[str, object]:
    exact = Fraction(text)
    fp32, bf16 = _stored(exact, "fp32"), _stored(exact)
    return {
        "input": text,
        "fp32": decimal_string(fp32),
        "bf16": decimal_string(bf16),
        "bf16_abs_error": float(abs(bf16 - exact)),
        "bf16_rel_error": float(abs(bf16 - exact) / abs(exact)),
    }


def _machine(root: Path) -> dict[str, int]:
    """The test machine's wave widths and BF16 matrix-instruction tile, from its settings file."""
    device = json.loads((root / TEST_MACHINE).read_bytes())
    widths = sorted(int(width) for width in device["architecture"]["wave_widths"])
    tile = device["instructions"]["bf16"]["matrix"]["entries"][0]["tile"]
    if len(set(tile)) != 1:
        raise ValueError(f"{TEST_MACHINE}: the pages explain a square matrix tile, not {tile}")
    return {"wave_width_narrow": widths[0], "wave_width_wide": widths[-1], "matrix_tile": tile[0]}


def _tile(machine: dict[str, int]) -> dict[str, int]:
    """One matrix instruction's tile against the same work on a vector unit."""
    edge = machine["matrix_tile"]
    wave = machine["wave_width_narrow"]
    return {
        "outputs": edge * edge,
        "multiply_adds": edge**3,
        "vector_instructions": edge**3 // wave,
        "rows_per_instruction": wave // edge,
    }


def gpu_facts(root: Path) -> dict[str, object]:
    for relative, text in _LAUNCH_RULES:
        if text not in (root / relative).read_text(encoding="utf-8"):
            raise ValueError(f"{relative} does not contain {text}; update the GPU pages")
    input_width = _grab(root, _SHAPES, r"input_width=(\d+)")
    intermediate = _grab(root, _SHAPES, r"intermediate_width=(\d+)")
    rows = _grab(root, _SCENARIO, r'"batch_size":\s*(\d+)')
    teaching = json.loads((root / TEACHING).read_bytes())
    machine = _machine(root)
    workgroup = int(teaching["example_workgroup_size"]["value"])
    elements = rows * intermediate
    passes = -(-elements // workgroup)
    wave = machine["wave_width_narrow"]
    last_busy = elements - (passes - 1) * workgroup
    active_waves = -(-last_busy // wave)
    return {
        "case1_rows": rows,
        "input_width": input_width,
        "model_width": _grab(root, _SHAPES, r"model_width=(\d+)"),
        "intermediate_width": intermediate,
        "swiglu_elements": elements,
        "example_workgroups": passes,
        "example_threads": passes * workgroup,
        "example_idle": passes * workgroup - elements,
        "example_last_busy": last_busy,
        "example_last_idle": workgroup - last_busy,
        "example_active_waves": active_waves,
        "example_last_wave_lanes": last_busy - (active_waves - 1) * wave,
        "example_empty_waves": workgroup // wave - active_waves,
        "example_utilization": elements / (passes * workgroup),
        "matmul_outputs": elements,
        "matmul_multiply_adds": input_width,
        "add_one": _add_one_stall(1 << (_BF16.fraction_bits + 2)),
        "examples": [_example(text) for text in ("0.1", "257", "259")],
        "teach": {**{name: entry["value"] for name, entry in teaching.items()}, **machine},
        "tile": _tile(machine),
    }

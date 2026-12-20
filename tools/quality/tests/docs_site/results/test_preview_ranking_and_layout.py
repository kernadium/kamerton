"""Tests for within-device ranking, time placement, launch-to-READY, and time-notes layout."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.publication.public_rows.output_check import forward_output_check
from kamerton_benchmark.publication.public_rows.routes import (
    public_route_document,
    resolve_public_route,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_NOT_STEADY,
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
    validate_public_result,
)
from kamerton_quality.docs_site.results import (
    NOT_YET_KNOWN,
    PYTORCH_LIMITATIONS_PARAGRAPH,
    WHERE_TIME_GOES_HEADING,
    PreviewResults,
    SlowEngineLimitation,
    format_slow_engine_limitations_markdown,
    read_preview_results,
    slow_engine_notes_from_design_reasons,
)
from kamerton_quality.docs_site.results.formatting import (
    FRAMING_SENTENCE,
    PYTORCH_COMPARISON_NOTE,
)

from tools.quality.tests.docs_site.results.test_preview_results import (
    ROOT,
    _document,
    _pin,
    _put,
    checkout,
)

__all__ = ["checkout"]

_B1_PROFILE = "diagnostic_network_2_batch1_existing_2a_streams"
_UNCHECKED_FWD = forward_output_check(
    outcome="not_checked",
    reason_code="no_reference_answer_for_this_plan",
    tolerance_status=None,
)
_RANK_ONE = 1
_RANK_TWO = 2
_RANK_THREE = 3


def _make_b1_row(
    plan_id: str,
    median_ns: str | None,
    *,
    labels: list[str] | None = None,
    spread: str | None = "0.02",
    load_to_ready_ns: list[str] | None = None,
) -> JsonObject:
    route = resolve_public_route(ROOT, plan_id)
    doc = _document()
    doc["profile_id"] = _B1_PROFILE
    doc["operation"] = "forward"
    doc["route"] = public_route_document(route)
    doc["outcome"] = "preview" if median_ns is not None else "did_not_run"
    if median_ns is None:
        doc["measurements"] = {"reason_code": "out_of_memory"}
        doc["output_check"] = forward_output_check(
            outcome="not_checked", reason_code="did_not_run", tolerance_status=None
        )
        return doc
    doc["output_check"] = _UNCHECKED_FWD
    measurements: JsonObject = {
        "median": median_ns,
        "unit": "ns/forward",
        "repeat_count": 9,
        "spread_range_over_median": spread,
        "start_medians": [median_ns, median_ns, median_ns],
    }
    if load_to_ready_ns is not None:
        measurements["load_to_ready_ns"] = list(load_to_ready_ns)
        measurements["load_to_ready_stage"] = "score"
    if labels:
        measurements["labels"] = list(labels)
        if LABEL_PARTIAL in labels:
            measurements["repeat_count"] = 3
            measurements["spread_range_over_median"] = None
            measurements["check_note"] = {
                "code": PARTIAL_ESTIMATE_NOTE,
                "completed_intervals": 3,
                "planned_intervals": 9,
                "stop_limit": "scored_run_budget_seconds",
                "budget_seconds": 600,
            }
    doc["measurements"] = measurements
    return doc


def _table_rows_in_section(markdown: str, heading: str) -> list[str]:
    lines = markdown.splitlines()
    start = lines.index(heading)
    rows: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("| ") and not line.startswith(("| Engine |", "| --- |")):
            rows.append(line)
    return rows


def _assert_ranked_device_tables(projected: PreviewResults, page: str) -> None:
    by_plan = {
        row.identity.plan_id: row
        for row in projected.rows
        if row.identity.profile_id == _B1_PROFILE
    }
    assert by_plan["cpp-hip-forward-session"].rank == _RANK_ONE
    assert by_plan["pytorch_rocm_bf16"].rank is None
    assert by_plan["cpp-kokkos-forward-session"].rank is None
    assert by_plan["python-triton-gpu-forward-session"].rank == _RANK_TWO
    assert by_plan["python-jax-gpu-forward-session"].rank is None
    assert by_plan["python-iree-gpu-forward-session"].rank is None
    assert by_plan["rust-optimized-portable-forward-session"].rank == _RANK_ONE
    assert by_plan["pytorch_cpu_bf16"].rank is None
    assert by_plan["dotnet-optimized-forward-session"].rank == _RANK_TWO
    assert by_plan["julia-cpu-forward-session"].rank == _RANK_TWO
    assert by_plan["dotnet-educational-forward-session"].rank is None
    assert by_plan["rust-educational-forward-session"].rank == _RANK_THREE + 1

    gpu_table = _table_rows_in_section(page, "## Forward, batch 1 (GPU)")
    assert gpu_table[0].startswith("| Kamerton's C++ HIP engine | 1 |")
    assert gpu_table[1].startswith("| PyTorch (eager) (unranked comparison) | Comparison |")
    assert gpu_table[2].startswith("| Kamerton's C++ Kokkos engine | — |")
    assert gpu_table[3].startswith("| Kamerton's Python Triton engine | 2 |")
    assert "launch to READY (calibration start): 140.0 ms" in gpu_table[4]
    assert "Did not run: out of memory" in gpu_table[5]
    assert "| — |" in gpu_table[5]

    cpu_table = _table_rows_in_section(page, "## Forward, batch 1 (CPU)")
    assert cpu_table[0].startswith("| Kamerton's Rust optimized engine | 1 |")
    assert cpu_table[1].startswith("| PyTorch (eager) (unranked comparison) | Comparison |")
    assert "| 2 |" in cpu_table[2] and "| 2 |" in cpu_table[3]
    assert cpu_table[4].startswith("| Kamerton's .NET educational engine | — |")
    assert cpu_table[5].startswith("| Kamerton's Rust educational engine | 4 |")


def test_should_rank_rows_within_device_when_rendering_labeled_and_pytorch_results(
    checkout: Path, v010_root: Path
) -> None:
    # Given: GPU and CPU rows on batch 1 mixing complete ranked rows, a labeled row sitting between
    # rank 1 and rank 2, a PyTorch comparison row sitting between ranked rows, an unusable row with
    # retained READY evidence, and a did_not_run row.
    unusable_with_ready = _make_b1_row("python-jax-gpu-forward-session", None)
    unusable_with_ready["outcome"] = "ran_unusable"
    unusable_with_ready["output_check"] = _UNCHECKED_FWD
    unusable_with_ready["measurements"] = {
        "reason_code": "failed_checks",
        "load_to_ready_ns": ["140000000"],
        "load_to_ready_stage": "calibration",
    }
    rows = (
        _make_b1_row(
            "cpp-hip-forward-session",
            "2000000",
            load_to_ready_ns=["110000000", "120000000", "115000000"],
        ),
        _make_b1_row("pytorch_rocm_bf16", "3000000", load_to_ready_ns=["850000000"]),
        _make_b1_row(
            "cpp-kokkos-forward-session",
            "4000000",
            labels=[LABEL_NOT_STEADY],
            spread="0.18",
        ),
        _make_b1_row("python-triton-gpu-forward-session", "5000000"),
        unusable_with_ready,
        _make_b1_row("python-iree-gpu-forward-session", None),
        _make_b1_row("rust-optimized-portable-forward-session", "6000000"),
        _make_b1_row("pytorch_cpu_bf16", "7000000"),
        _make_b1_row("dotnet-optimized-forward-session", "8000000"),
        _make_b1_row("julia-cpu-forward-session", "8000001"),
        _make_b1_row("dotnet-educational-forward-session", "9000000", labels=[LABEL_PARTIAL]),
        _make_b1_row("rust-educational-forward-session", "10000000"),
    )
    for row in rows:
        _put(checkout, canonical_json_bytes(row))
    # When: reading preview results directly through the real reader.
    projected = read_preview_results(v010_root, _pin(checkout))
    page = projected.markdown()
    # Then: framing sentence, PyTorch disclosures, READY evidence, and ranked tables render.
    assert FRAMING_SENTENCE in page
    assert "equal times share a place" in page
    assert PYTORCH_COMPARISON_NOTE in page
    assert PYTORCH_LIMITATIONS_PARAGRAPH in page
    assert "labelled" not in page.casefold()
    assert "launch to READY: 110.0 ms, 120.0 ms, 115.0 ms" in page
    assert "launch to READY: 850.0 ms" in page
    assert (
        "Ran without a usable measurement: benchmark checks failed; "
        "launch to READY (calibration start): 140.0 ms" in page
    )
    assert WHERE_TIME_GOES_HEADING in page
    assert "our engine code" in page
    assert "framework packaging" in page
    assert "framework code" in page
    assert "library code" in page
    assert NOT_YET_KNOWN in page
    _assert_ranked_device_tables(projected, page)


@pytest.mark.parametrize(
    "bad_loads",
    [
        pytest.param([], id="empty"),
        pytest.param(["0"], id="zero"),
        pytest.param(["-5"], id="negative"),
        pytest.param(["100"] * 65, id="over-max-starts"),
    ],
)
def test_should_reject_invalid_load_to_ready_ns_when_validating_public_row(
    v010_root: Path, bad_loads: list[str]
) -> None:
    # Given: a public forward row carrying an invalid load_to_ready_ns array.
    row = _make_b1_row("cpp-hip-forward-session", "2000000", load_to_ready_ns=bad_loads)
    # When: fail-closed public row validation checks the row.
    # Then: every invalid load_to_ready_ns array raises BenchmarkError.
    with pytest.raises(BenchmarkError, match=r"load_to_ready_ns|load to ready"):
        validate_public_result(row, root=v010_root)


def test_should_key_notes_by_route_and_escape_cells_when_formatting_time_limitations() -> None:
    # Given: Julia's two distinct CPU routes sharing engine_id="julia", factual notes using
    # technical phrases like std::future / planned graph / will be reallocated, and table pipes.
    notes = slow_engine_notes_from_design_reasons(
        ROOT,
        [
            ("julia-cpu", "julia", "Kamerton's Julia Enzyme + OpenBLAS (eager) engine", "CPU"),
            ("julia-reactant-cpu", "julia", "Kamerton's Julia Reactant (compiled) engine", "CPU"),
            ("rust-educational", "rust_educational", "Kamerton's Rust educational engine", "CPU"),
            ("julia-gpu", "julia", "Kamerton's Julia Reactant (compiled) engine", "GPU"),
            ("mojo-max", "mojo", "Kamerton's Mojo MAX engine", "GPU"),
        ],
        explicit_notes={
            "julia-reactant-cpu": (
                "each step waits on a std::future while the planned graph is recompiled",
                "framework",
            ),
        },
    )
    # When: the route-keyed slow-engine limitations are rendered to Markdown.
    rendered = format_slow_engine_limitations_markdown(notes)
    # Then: julia-cpu stays unknown while julia-reactant-cpu carries its own note; factual
    # technical terms are accepted without regex refusal; and table-breaking chars are escaped.
    assert WHERE_TIME_GOES_HEADING in rendered
    assert (
        "| Kamerton's Julia Enzyme + OpenBLAS (eager) engine | CPU "
        f"| {NOT_YET_KNOWN} | {NOT_YET_KNOWN} |" in rendered
    )
    assert "std::future while the planned graph is recompiled" in rendered
    assert "prebuilt library has no gfx1151 kernels" in rendered
    assert "framework packaging" in rendered
    assert f"| Kamerton's Mojo MAX engine | GPU | {NOT_YET_KNOWN} | {NOT_YET_KNOWN} |" in rendered
    escaped = format_slow_engine_limitations_markdown(
        [
            SlowEngineLimitation(
                "mojo-max", "mojo", "Kamerton's Mojo MAX engine", "GPU", "a | b\nc", "project"
            )
        ],
        include_pytorch_scope=False,
    )
    assert r"| Kamerton's Mojo MAX engine | GPU | a \| b c | our engine code |" in escaped

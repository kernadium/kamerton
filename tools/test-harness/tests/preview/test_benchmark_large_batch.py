"""Networks 1 and 2 at a large batch: trial profiles, failure statuses and the page columns."""

from __future__ import annotations

import shutil
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.workload_profile import (
    load_workload_profile,
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.measurement.measurement_parameters import INFERENCE_UNSUPPORTED_REASON
from kamerton_benchmark.preview.batch_trial import growth, render_trial, trial_rows
from kamerton_benchmark.preview.preview_page import render_preview_page
from kamerton_benchmark.preview.preview_results import Cell, collect_cells
from kamerton_benchmark.preview.preview_routes import (
    LARGE_BATCH_PATH,
    Network,
    Route,
    benchmark_networks,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.engine_failure import (
    OUT_OF_MEMORY_CODE,
    UNSUPPORTED_CODE,
    classify_engine_failure,
)
from kamerton_canonical.runner.artifacts.artifact_records import stored_tensor_records

from preview.preview_page_support import (
    COMPLETE,
    SOURCE_ROOT,
    create_preview_repository,
    record_jobs,
    write_json,
)

_TRIAL_BATCHES = (16, 64, 256, 1024, 4096, 16384)
_PARAMETERS = {"network_1": 8_473_600, "network_2": 75_535_872}
_ROUTE = Route("rust-burn-cpu-forward-session", "Rust", "Rust Burn", "CPU", 5)
_LARGE = Network("Network 1, large batch", "large_suffix", 4096, large=True)


@pytest.mark.parametrize(
    ("network", "batch"),
    [
        pytest.param(network, batch, id=f"{network}-batch{batch}")
        for network in ("network_1", "network_2")
        for batch in _TRIAL_BATCHES
    ],
    ids=[
        "network_1-batch16",
        "network_1-batch64",
        "network_1-batch256",
        "network_1-batch1024",
        "network_1-batch4096",
        "network_1-batch16384",
        "network_2-batch16",
        "network_2-batch64",
        "network_2-batch256",
        "network_2-batch1024",
        "network_2-batch4096",
        "network_2-batch16384",
    ],
)
def test_should_take_the_batch_from_the_profile_when_a_trial_profile_is_loaded(
    network: str, batch: int
) -> None:
    # Given: the committed trial profile for this network and batch.
    path = Path("benchmarks/profiles") / f"{network.replace('_', '-')}-batch{batch}.json"

    # When: it is loaded.
    profile = load_workload_profile(SOURCE_ROOT, path)

    # Then: the batch is the profile's own, named in its id, with the frozen network unchanged.
    assert (profile.network_id, profile.batch_size) == (network, batch)
    assert profile.diagnostic_id == f"diagnostic_{network}_batch{batch}_existing_2a_streams"
    assert profile.parameter_count == _PARAMETERS[network]


def _rows(tmp_path: Path, batch: int) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    root = tmp_path / f"batch{batch}"
    (root / "benchmarks/profiles").mkdir(parents=True)
    name = Path(f"benchmarks/profiles/network-1-batch{batch}.json")
    shutil.copyfile(SOURCE_ROOT / name, root / name)
    (root / "build").mkdir()
    store = FileStore(root / "build")
    reference = materialize_workload_profile(
        root, store, Path("build/operands"), load_workload_profile(root, name), step_count=4
    )
    payload = (root / Path(str(reference["path"])).parent / "input.tpk").read_bytes()
    record = stored_tensor_records(payload)[0]
    return np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)


def test_should_extend_the_batch1_operands_when_a_larger_batch_is_materialized(
    tmp_path: Path,
) -> None:
    # Given: network 1's operands materialized at batch 1 and at batch 16.
    # When: their inputs are read back.
    single, larger = _rows(tmp_path, 1), _rows(tmp_path, 16)

    # Then: the larger batch begins with batch 1's row, from the same registered stream.
    assert larger.shape == (16, 32)
    assert np.array_equal(larger[:1], single)
    assert not np.array_equal(larger[1], larger[0])


@pytest.mark.parametrize(
    ("exit_code", "stderr", "code"),
    [
        pytest.param(5, b"", UNSUPPORTED_CODE, id="exit-5-refusal"),
        pytest.param(1, b"hipErrorOutOfMemory: out of memory\n", OUT_OF_MEMORY_CODE, id="hip"),
        pytest.param(
            -6, b"memory allocation of 4294967296 bytes failed\n", OUT_OF_MEMORY_CODE, id="rust"
        ),
        pytest.param(1, b"RESOURCE_EXHAUSTED: Out of memory\n", OUT_OF_MEMORY_CODE, id="xla"),
        pytest.param(-9, b"", "BENCH_SESSION_EOF", id="killed-without-message"),
        pytest.param(0, b"out of memory\n", "BENCH_SESSION_EOF", id="clean-exit-unchanged"),
    ],
)
def test_should_name_the_cause_when_the_engine_reports_it(
    exit_code: int, stderr: bytes, code: str
) -> None:
    # Given: a failed session with the engine's exit status and standard error.
    # When: the failure is classified.
    named, message = classify_engine_failure(
        "BENCH_SESSION_EOF", "engine exited/closed output before ack", exit_code, stderr
    )

    # Then: only the engine's own evidence names a refusal or a memory failure.
    assert named == code
    assert message


def _page(cell: Cell) -> str:
    cells = {(_ROUTE.plan_id, _LARGE.label): cell}
    row = render_preview_page([_ROUTE], [_LARGE], cells).splitlines()
    return next(line for line in row if line.startswith("| Rust Burn |"))


_UNSUPPORTED: JsonObject = {
    **COMPLETE,
    "reason": INFERENCE_UNSUPPORTED_REASON,
    "inference_speed": {"status": "not_measured", "reason": INFERENCE_UNSUPPORTED_REASON},
}
_DID_NOT_FINISH: JsonObject = {
    **COMPLETE,
    "reason": "inference_numerics_not_verified; precision_not_satisfied; "
    "unmeasurable_within_plan_limits",
    "inference_speed": {"status": "not_measured", "reason": "precision_not_satisfied"},
    "forward_session": {
        "outcome": "unmeasurable_within_plan_limits",
        "limit_reason": "calibration_incomplete",
        "calibration": {
            "sample": {
                "session_time_budget": {
                    "runs": [
                        {"phase": "ramp", "work_count": 1, "duration_ns": 3_200_000_000},
                        {"phase": "ramp", "work_count": 2, "duration_ns": 6_000_000_000},
                    ]
                }
            }
        },
        "intervals": [],
    },
}


@pytest.mark.parametrize(
    ("cell", "shown"),
    [
        pytest.param(
            Cell(COMPLETE, 1, None, None),
            "| batch 4096: 2.61 ms, 1570000 examples/s |",
            id="timed",
        ),
        pytest.param(
            Cell(_DID_NOT_FINISH, 1, None, None),
            "| stopped within plan limits (fastest completed forward 3000 ms) |",
            id="stopped-within-plan-limits",
        ),
        pytest.param(
            Cell(_UNSUPPORTED, 1, None, None),
            "| unsupported |",
            id="unsupported-route",
        ),
        pytest.param(
            Cell(None, None, "last run failed", None, status="out of memory"),
            "| out of memory |",
            id="out-of-memory",
        ),
    ],
)
def test_should_show_the_large_batch_time_or_its_status_when_the_column_is_rendered(
    cell: Cell, shown: str
) -> None:
    # Given: one route's large-batch cell at batch 4096.
    # When: the page row is rendered.
    row = _page(cell)

    # Then: the time column holds the batch, time and rate, or the short status.
    assert shown in row


@pytest.mark.parametrize(
    ("code", "status"),
    [
        pytest.param(OUT_OF_MEMORY_CODE, "out of memory", id="memory"),
        pytest.param(UNSUPPORTED_CODE, "unsupported", id="refusal"),
        pytest.param("BENCH_SESSION_WALL", "time limit reached", id="wall-time"),
        pytest.param("BENCH_ENGINE_EXIT", None, id="unnamed-exit"),
    ],
)
def test_should_give_a_short_status_when_a_large_batch_run_failed(
    tmp_path: Path, code: str, status: str | None
) -> None:
    # Given: a chosen large batch whose only run failed with this code.
    root = create_preview_repository(tmp_path)
    write_json(
        root / LARGE_BATCH_PATH,
        {
            "schema": "kamerton.large-batch-choice/v1",
            "profiles": ["benchmarks/profiles/network-1-batch4096.json"],
        },
    )
    networks = benchmark_networks(root)
    large = next(network for network in networks if network.large and network.batch_size)
    state = root / "build/benchmark"
    plan = f"{_ROUTE.plan_id}-{large.plan_suffix}"
    record_jobs(state, [("job-large", plan, "failed", None)], error_code=code)

    # When: the cells are collected.
    cells = collect_cells(FileStore(state), [_ROUTE], networks)

    # Then: the cause the code names becomes the cell's status; others keep the reason only.
    assert cells[_ROUTE.plan_id, large.label].status == status


def test_should_refuse_another_batch_when_a_result_ran_a_different_size(tmp_path: Path) -> None:
    # Given: a large-batch column at 4096 whose result's workload ran batch 16.
    root = create_preview_repository(tmp_path)
    state = root / "build/benchmark"
    network = Network("Network 1, large batch", "large_suffix", 4096, large=True)
    plan = f"{_ROUTE.plan_id}-large_suffix"
    record_jobs(state, [("job-large", plan, "succeeded", COMPLETE)])
    bundle = next((state / "results/job-large" / plan).iterdir())
    write_json(bundle / "profile.json", {"workload_configuration": {"batch_size": 16}})

    # When: the cells are collected.
    cell = collect_cells(FileStore(state), [_ROUTE], [network])[_ROUTE.plan_id, network.label]

    # Then: the other batch's time is never shown under this batch size.
    assert cell.report is None
    assert cell.missing == "result ran batch 16, not batch 4096"


def test_should_say_the_large_batch_is_not_chosen_when_no_choice_is_recorded(
    tmp_path: Path,
) -> None:
    # Given: a repository with the trial profiles but no recorded large-batch choice.
    root = create_preview_repository(tmp_path)

    # When: the page columns are derived.
    networks = benchmark_networks(root)

    # Then: each network has a batch-1 column and an unchosen large-batch column.
    assert [(network.label, network.batch_size) for network in networks] == [
        ("Network 1", 1),
        ("Network 1, large batch", None),
        ("Network 2", 1),
        ("Network 2, large batch", None),
    ]


@pytest.mark.parametrize(
    ("points", "largest", "still_growing", "at_largest"),
    [
        pytest.param([(4096, "1000"), (16384, "1500")], 16384, True, True, id="still-growing"),
        pytest.param([(4096, "1000"), (16384, "1100")], 16384, False, True, id="levelled-off"),
        pytest.param([(1024, "800"), (4096, "1000")], 16384, True, False, id="largest-failed"),
    ],
)
def test_should_report_growth_per_doubling_when_the_two_largest_batches_were_measured(
    points: list[tuple[int, str]], largest: int, still_growing: bool, at_largest: bool
) -> None:
    # Given: examples per second at the two largest measured trial batches.
    measured = [(batch, Decimal(rate)) for batch, rate in points]

    # When: the growth is derived.
    result = growth(measured, largest)

    # Then: the gain is spread per doubling and flagged above the 10 percent example.
    assert (result["still_growing"], result["at_largest_trial_batch"]) == (
        still_growing,
        at_largest,
    )


def _trial_repository(tmp_path: Path) -> tuple[Path, Path]:
    """A repository whose route ran batch 4096 and 16384 of network 1 and ran out at 1024."""
    root = create_preview_repository(tmp_path)
    state = root / "build/benchmark"
    plans = {
        batch: f"{_ROUTE.plan_id}-diagnostic_network_1_batch{batch}_existing_2a_streams"
        for batch in (1024, 4096, 16384)
    }
    faster: JsonObject = {
        **COMPLETE,
        "inference_speed": {"status": "observed", "median_ns": "6000000"},
    }
    record_jobs(
        state,
        [
            ("job-1024", plans[1024], "failed", None),
            ("job-4096", plans[4096], "succeeded", COMPLETE),
            ("job-16384", plans[16384], "succeeded", faster),
        ],
        error_code=OUT_OF_MEMORY_CODE,
    )
    for batch in (4096, 16384):
        bundle = next((state / f"results/job-{batch}" / plans[batch]).iterdir())
        write_json(bundle / "profile.json", {"workload_configuration": {"batch_size": batch}})
    return root, state


def test_should_show_each_trial_batch_and_its_growth_when_the_trial_ran(tmp_path: Path) -> None:
    # Given: a route's network-1 trial runs at three batch sizes.
    root, state = _trial_repository(tmp_path)

    # When: the trial report is derived.
    batches, rows = trial_rows(root, FileStore(state))
    page = render_trial(batches, rows)

    # Then: each batch shows its rate or status, and the growth at the largest batch is named.
    line = next(
        row for row in page.splitlines() if row.startswith("| Rust Burn (eager) | CPU | Network 1")
    )
    assert "| out of memory | 1570000 examples/s | 2730000 examples/s |" in line
    assert line.endswith("| yes: 31.9% per doubling from batch 4096 to 16384 |")


def test_should_never_show_a_trial_size_as_the_large_batch_when_none_is_chosen(
    tmp_path: Path,
) -> None:
    # Given: trial results at batch 16384 but no recorded large-batch choice.
    root, state = _trial_repository(tmp_path)
    networks = benchmark_networks(root)

    # When: the results page cells are collected.
    cells = collect_cells(FileStore(state), [_ROUTE], networks)

    # Then: the large-batch column still says no size is chosen.
    assert cells[_ROUTE.plan_id, "Network 1, large batch"].missing == ("large batch not selected")

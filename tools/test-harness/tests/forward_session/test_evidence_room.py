"""Transient parameter leases do not multiply the retained-record budget."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.adaptive.adaptive_budget import bundle_usage, retained_usage
from kamerton_benchmark.forward_session.time_budget_collection import TimeBudgetCollector
from kamerton_benchmark.forward_session.time_budget_session import _EvidenceRoom
from kamerton_benchmark.jsonio import BenchmarkError, canonical_json_bytes
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.storage.store import FileStore

from .support import time_budget_parameters
from .test_collection import _context

# Synthetic sparse storage, not a tensor or a measured engine result.
_STATE_BYTES = 200 << 20


def _initial_state(bundle: Path) -> Path:
    outputs = bundle / "preparation/outputs"
    outputs.mkdir(parents=True)
    state = outputs / "parameters"
    with state.open("wb") as stream:
        stream.truncate(_STATE_BYTES)
    (outputs / "report.json").write_bytes(
        canonical_json_bytes(
            {
                "outputs": [
                    {
                        "name": "initial_parameters",
                        "path": "outputs/parameters",
                        "byte_count": str(_STATE_BYTES),
                    }
                ],
            }
        )
    )
    return state


@pytest.mark.parametrize("recording", [False, True], ids=["False", "True"])
def test_should_reserve_only_retained_bytes_when_forward_state_is_borrowed(
    tmp_path: Path,
    recording: bool,
) -> None:
    # Given: A large state and a real collector, with only engine execution absent.
    parameters = time_budget_parameters()
    if recording:
        parameters["state_retention"] = STATE_RECORDS_MODE
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store, parameters)
        initial = _initial_state(context.bundle)
        context = replace(
            context,
            profile={
                "model_configuration": {"output_width": 1},
                "workload_configuration": {"batch_size": 1},
                "steps": [
                    {
                        "input": {"byte_count": 100, "sha256": "a" * 64},
                        "target": {"byte_count": 100, "sha256": "b" * 64},
                    }
                ],
            },
        )
        collector = TimeBudgetCollector(
            context, {}, lambda *_args: {}, lambda *_args: healthy_boundary()
        )
        # When: the room for nine sessions is asked.
        # Then: nine sessions fit in both modes: records-only lends the weights, and
        # ordinary retention keeps their record instead of a copy.
        assert collector._room_for_session(8)
        sample = store.create_directory(context.bundle.relative_to(store.root) / "samples/active")
        (sample / "inputs").mkdir()
        initial.rename(sample / "inputs/parameters")
        room = _EvidenceRoom(context, {"evidence_reserve": collector._reserve(7)}, sample)
        assert room.allows(2)
        # Unrelated bytes still consume the same unmodified evidence cap.
        with (context.bundle / "unrelated.bin").open("wb") as stream:
            stream.truncate(128 << 20)
        assert not room.allows(2)


def test_should_count_both_locations_when_an_extra_weight_copy_is_present(tmp_path: Path) -> None:
    # Given: A records-only bundle with both an initial state and a spurious sample copy.
    parameters = time_budget_parameters()
    parameters["state_retention"] = STATE_RECORDS_MODE
    initial = _initial_state(tmp_path)
    sample = tmp_path / "samples/active"
    (sample / "inputs").mkdir(parents=True)
    with (sample / "inputs/parameters").open("wb") as stream:
        stream.truncate(_STATE_BYTES)
    # When: the retained usage is computed.
    # Then: only the original declared state is exempt, not two large files.
    usage = retained_usage(tmp_path, parameters, active_forward_sample=sample)
    assert (
        usage["byte_count"]
        == int(str(bundle_usage(tmp_path)["byte_count"])) - initial.stat().st_size
    )


def test_should_refuse_a_changed_lease_size_when_excluding_transient_state(tmp_path: Path) -> None:
    # Given: A moved state no longer agrees with its declared initial artifact size.
    parameters = time_budget_parameters()
    parameters["state_retention"] = STATE_RECORDS_MODE
    initial = _initial_state(tmp_path)
    sample = tmp_path / "samples/active"
    (sample / "inputs").mkdir(parents=True)
    initial.rename(sample / "inputs/parameters")
    with (sample / "inputs/parameters").open("r+b") as stream:
        stream.truncate(_STATE_BYTES - 1)
    # When: the retained usage is computed.
    # Then: a malformed lease is not silently exempted.
    with pytest.raises(BenchmarkError, match="active state lease size changed"):
        retained_usage(tmp_path, parameters, active_forward_sample=sample)

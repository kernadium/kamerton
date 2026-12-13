"""JAX and Reactant graphics routes replay saved choices; one untimed launch may fill them."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.publication.same_computation import (
    PHASE_VARIABLE,
    STORE_VARIABLE,
    tuning_choices,
)
from kamerton_benchmark.publication.tuning_phase import FILL_RECORD, FILL_SCHEMA

from publication.tuning_fill_support import ROOT_OF, launch, launch_repository, tune

# The launch refusal for a timed run and for an untimed run that names no phase.
_REFUSAL_OF = {True: "timed XLA runs require replay", False: "checked XLA runs require replay"}
_ROUTES = [
    pytest.param("python-jax-gpu", id="jax-gpu"),
    pytest.param("julia-gpu", id="reactant-gpu"),
]


def _recheck(
    tmp_path: Path, binding: JsonObject, directory: str = "recheck", *, run_completed: bool = True
) -> None:
    """Recheck as a run does: its work folder is named through the state root's open handle."""
    handle = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        measurement_routes.verify_live_same_computation(
            launch_repository(tmp_path),
            binding,
            Path(f"/proc/self/fd/{handle}") / directory,
            run_completed=run_completed,
        )
    finally:
        os.close(handle)


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
def test_should_admit_checked_replay_launch_when_route_names_its_graphics_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str
) -> None:
    # Given: the committed graphics route (Reactant's wire target is native) under replay.
    # When: the checked run launches with the authenticated layout route.
    binding, child, _fields = launch(tmp_path, monkeypatch, route_name, "replay", measured=False)
    # Then: the child replays from the harness store, and an untouched store passes the recheck.
    assert (child[STORE_VARIABLE], child[PHASE_VARIABLE]) == (str(tmp_path / "store"), "replay")
    _recheck(tmp_path, binding)
    assert not (tmp_path / "recheck" / FILL_RECORD).exists()


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
@pytest.mark.parametrize(
    ("phase", "measured"),
    [
        pytest.param("tuning", True, id="timed-tuning"),
        pytest.param(None, True, id="timed-unset"),
        pytest.param(None, False, id="untimed-unset"),
    ],
)
def test_should_refuse_launch_before_fingerprinting_when_phase_is_neither_replay_nor_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route_name: str,
    phase: str | None,
    measured: bool,
) -> None:
    # Given: a timed launch that is not replay, or an untimed one naming no phase.
    message = _REFUSAL_OF[measured]
    # When: the launch is attempted.
    # Then: it is refused and no tuning root is created.
    with pytest.raises(BenchmarkError, match=message) as caught:
        launch(tmp_path, monkeypatch, route_name, phase, measured=measured)
    assert caught.value.code == "BENCH_SAME_COMPUTATION"
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
@pytest.mark.parametrize(
    "tunes", [pytest.param(True, id="tunes-new-choice"), pytest.param(False, id="tunes-nothing")]
)
def test_should_retain_both_manifests_and_refuse_the_result_when_an_untimed_fill_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str, tunes: bool
) -> None:
    # Given: an untimed launch under tuning, whose child tunes into its declared root.
    binding, child, fields = launch(tmp_path, monkeypatch, route_name, "tuning", measured=False)
    assert child[PHASE_VARIABLE] == "tuning"
    if tunes:
        tune(tmp_path, binding)
    # When: the after-run recheck sees the run.
    with pytest.raises(BenchmarkError) as caught:
        _recheck(tmp_path, binding)
    # Then: it is never a checked result, and the record holds the store before and after.
    assert caught.value.code == "BENCH_TUNING_FILL"
    record = json.loads((tmp_path / "recheck" / FILL_RECORD).read_bytes())
    engine = str(require_object(binding["requested_execution"], "execution")["engine_id"])
    roots = [ROOT_OF[engine]]
    after = tuning_choices(roots, {STORE_VARIABLE: str(tmp_path / "store")})
    assert record == {
        "schema": FILL_SCHEMA,
        "tuning_store": str(tmp_path / "store"),
        "before": {
            "tuning_choices": require_object(fields["same_computation"], "record")[
                "tuning_choices"
            ],
            "tuning_choices_sha256": fields["tuning_choices_sha256"],
        },
        "after": {
            "tuning_choices": after,
            "tuning_choices_sha256": sha256_bytes(canonical_json_bytes(after)),
        },
        "timed": False,
        "checked": False,
    }
    assert (record["before"] != record["after"]) is tunes


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
def test_should_leave_the_fill_to_run_when_its_route_is_rechecked_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str
) -> None:
    # Given: an untimed launch under tuning whose route is rechecked before it runs, as the
    # learning check does on both sides of its segment.
    binding, _child, _fields = launch(tmp_path, monkeypatch, route_name, "tuning", measured=False)
    _recheck(tmp_path, binding, "route-before", run_completed=False)
    assert not (tmp_path / "route-before" / FILL_RECORD).exists()
    # When: the run tunes a choice and the recheck after it sees the run.
    tune(tmp_path, binding)
    with pytest.raises(BenchmarkError) as caught:
        _recheck(tmp_path, binding, "route-after")
    # Then: the choices it tuned are retained, and the fill is still never a checked result.
    assert caught.value.code == "BENCH_TUNING_FILL"
    record = json.loads((tmp_path / "route-after" / FILL_RECORD).read_bytes())
    assert record["before"] != record["after"]


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
def test_should_refuse_changed_choices_when_the_recheck_before_a_fill_sees_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str
) -> None:
    # Given: an untimed launch under tuning.
    binding, _child, _fields = launch(tmp_path, monkeypatch, route_name, "tuning", measured=False)
    # When: a choice appears before the run, and the route is rechecked before it.
    tune(tmp_path, binding)
    with pytest.raises(BenchmarkError) as caught:
        _recheck(tmp_path, binding, "route-before", run_completed=False)
    # Then: the store changed outside the run, so it is refused and no fill is recorded.
    assert caught.value.code == "BENCH_TUNING_CHOICES_CHANGED"
    assert not (tmp_path / "route-before" / FILL_RECORD).exists()


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
def test_should_admit_replay_of_filled_choices_when_the_fill_left_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str
) -> None:
    # Given: a store filled by an untimed tuning launch.
    fill, _child, _fields = launch(tmp_path, monkeypatch, route_name, "tuning", measured=False)
    tune(tmp_path, fill)
    with pytest.raises(BenchmarkError):
        _recheck(tmp_path, fill)
    filled = json.loads((tmp_path / "recheck" / FILL_RECORD).read_bytes())["after"]
    # When: the timed run launches under replay over that store and tunes nothing.
    timed, _child, fields = launch(tmp_path, monkeypatch, route_name, "replay", measured=True)
    # Then: it fingerprints exactly the filled choices and passes its recheck.
    assert fields["tuning_choices_sha256"] == filled["tuning_choices_sha256"]
    _recheck(tmp_path, timed, "timed-recheck")
    assert not (tmp_path / "timed-recheck" / FILL_RECORD).exists()


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
def test_should_refuse_replay_recheck_when_a_checked_run_tunes_a_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str
) -> None:
    # Given: a checked replay launch over an empty store.
    binding, _child, _fields = launch(tmp_path, monkeypatch, route_name, "replay", measured=False)
    # When: a choice appears during the run.
    tune(tmp_path, binding)
    # Then: the ordinary recheck refuses it as changed choices, not as a fill.
    with pytest.raises(BenchmarkError) as caught:
        _recheck(tmp_path, binding)
    assert caught.value.code == "BENCH_TUNING_CHOICES_CHANGED"
    assert not (tmp_path / "recheck" / FILL_RECORD).exists()


@pytest.mark.parametrize("route_name", _ROUTES, ids=["jax-gpu", "reactant-gpu"])
@pytest.mark.parametrize(
    "drift",
    [
        pytest.param("cpu-set", id="cpu-set"),
        pytest.param("reported-threads", id="reported-threads"),
    ],
)
@pytest.mark.parametrize(
    "tunes", [pytest.param(True, id="tunes-new-choice"), pytest.param(False, id="tunes-nothing")]
)
def test_should_refuse_completed_fill_without_receipt_when_execution_settings_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_name: str, drift: str, tunes: bool
) -> None:
    # Given: a completed untimed tuning fill whose live CPU set or reported threads changed.
    binding, _child, _fields = launch(tmp_path, monkeypatch, route_name, "tuning", measured=False)
    if tunes:
        tune(tmp_path, binding)
    if drift == "cpu-set":
        cpus = require_array(
            require_object(
                require_object(binding["same_computation"], "record")["execution_settings"],
                "execution settings",
            )["child_affinity"],
            "child affinity",
        )
        shifted = [require_integer(cpus[-1], 0, (1 << 20) - 2, "CPU") + 1]
        monkeypatch.setattr(measurement_routes, "child_affinity", lambda: shifted)
    else:
        probe = tmp_path / "recheck"
        probe.mkdir(parents=True, exist_ok=True)
        (probe / "blas-setting.json").write_bytes(
            canonical_json_bytes({"mechanism": "openblas", "threads": 4})
        )
    # When: the after-run recheck verifies the completed fill.
    with pytest.raises(BenchmarkError, match="execution settings changed") as caught:
        _recheck(tmp_path, binding)
    # Then: the execution-settings change is refused before any fill receipt is written.
    assert caught.value.code == "BENCH_SAME_COMPUTATION"
    assert not (tmp_path / "recheck" / FILL_RECORD).exists()

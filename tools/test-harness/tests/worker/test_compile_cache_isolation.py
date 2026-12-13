"""Per-start isolated compiler cache launch checks, compile_cache_policy refusal, and median."""

from __future__ import annotations

import copy
import os
import stat
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

import pytest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.forward_session.time_budget import validate_time_budget
from kamerton_benchmark.jsonio import BenchmarkError, require_object
from kamerton_benchmark.statistics import median, median_decimal
from kamerton_benchmark.supervision.compile_cache import (
    ISOLATED_COMPILE_CACHE_VARIABLES,
    prepare_isolated_compile_cache,
    verify_isolated_compile_cache,
)
from kamerton_benchmark.supervision.session_evidence import read_session_evidence
from kamerton_benchmark.train_session.parameters import validate_train_session_parameters
from ordinary_session_test_support import session_fixture
from train_session.test_train_session_policy import valid_train_parameters

_OWNER_ONLY_DIR_MODE = 0o700
_WORLD_READABLE_DIR_MODE = 0o755


def test_should_refuse_compile_cache_policy_when_passed_in_session_parameters() -> None:
    # Given: Forward and training parameters carrying a disallowed compile_cache_policy field.
    forward_params = copy.deepcopy(time_budget_parameters())
    require_object(forward_params["session_time_budget"], "budget")["compile_cache_policy"] = (
        "persistent"
    )
    train_params = copy.deepcopy(valid_train_parameters(cycle_length=4))
    require_object(train_params["session_time_budget"], "budget")["compile_cache_policy"] = (
        "isolated"
    )
    # When: Validating both parameter documents.
    # Then: Both fail closed because compile_cache_policy is not an admitted setting.
    with pytest.raises(BenchmarkError, match="compile_cache_policy") as forward_err:
        validate_time_budget(forward_params)
    assert forward_err.value.code == "BENCH_SCHEMA_FIELDS"
    with pytest.raises(BenchmarkError, match="compile_cache_policy") as train_err:
        validate_train_session_parameters(train_params)
    assert train_err.value.code == "BENCH_SCHEMA_FIELDS"


def test_should_assign_distinct_empty_owner_only_caches_when_preparing_starts() -> None:
    # Given: An ambient environment pointing cache variables at shared host locations.
    ambient = {
        "TRITON_CACHE_DIR": "/shared/ambient/triton",
        "JAX_COMPILATION_CACHE_DIR": "/shared/ambient/jax",
        "XDG_CACHE_HOME": "/shared/ambient/xdg",
        "XLA_FLAGS": "--xla_gpu_autotune_level=0",
    }
    first_paths: dict[str, Path] = {}
    second_paths: dict[str, Path] = {}
    # When: Two independent starts prepare isolated compiler caches and exit cleanly.
    with ExitStack() as first_cleanup:
        first_env, first_record = prepare_isolated_compile_cache(
            "start00000001", ambient, first_cleanup
        )
        for variable in ISOLATED_COMPILE_CACHE_VARIABLES:
            path = Path(first_env[variable])
            assert path.is_dir() and not path.is_symlink()
            assert stat.S_IMODE(os.lstat(path).st_mode) == _OWNER_ONLY_DIR_MODE
            assert list(path.iterdir()) == []
            first_paths[variable] = path
        with ExitStack() as second_cleanup:
            second_env, second_record = prepare_isolated_compile_cache(
                "start00000002", ambient, second_cleanup
            )
            for variable in ISOLATED_COMPILE_CACHE_VARIABLES:
                second_paths[variable] = Path(second_env[variable])
                assert second_paths[variable] != first_paths[variable]
                assert second_paths[variable].is_dir()
                assert list(second_paths[variable].iterdir()) == []
        # Then: Second start's directories are removed on exit while first remains live.
        assert all(not path.exists() for path in second_paths.values())
        assert all(path.exists() for path in first_paths.values())
    assert all(not path.exists() for path in first_paths.values())
    assert first_record["isolated"] is True
    assert first_record["verified_at_launch"] is True
    assert second_record["variables"] == list(ISOLATED_COMPILE_CACHE_VARIABLES)


@pytest.mark.parametrize(
    ("xla_flags", "expected_match"),
    [
        pytest.param(
            "--xla_gpu_persistent_cache_dir=/shared/xla",
            "persistent compile cache directory",
            id="gpu-persistent-equals",
        ),
        pytest.param(
            "--xla_gpu_autotune_level=0 --xla_cpu_persistent_cache_dir /shared/xla",
            "persistent compile cache directory",
            id="cpu-persistent-space",
        ),
    ],
)
def test_should_refuse_persistent_xla_cache_flags_when_preparing_start(
    xla_flags: str, expected_match: str
) -> None:
    # Given: An incoming launch environment carrying persistent XLA cache flags.
    environment = {"XLA_FLAGS": xla_flags}
    # When: Preparing the start's isolated compiler cache environment.
    # Then: Launch preparation fails closed with BENCH_COMPILE_CACHE.
    with ExitStack() as cleanup, pytest.raises(BenchmarkError, match=expected_match) as caught:
        prepare_isolated_compile_cache("start00000003", environment, cleanup)
    assert caught.value.code == "BENCH_COMPILE_CACHE"


@pytest.mark.parametrize(
    ("defect", "expected_match"),
    [
        pytest.param("nonempty", "must be empty at start launch", id="nonempty-cache-dir"),
        pytest.param("symlink", "real non-symlink directory", id="symlinked-cache-dir"),
        pytest.param("shared", "shares a directory", id="shared-between-two-vars"),
        pytest.param("missing", "must be set to an isolated empty directory", id="missing-var"),
        pytest.param("outside", "directly inside the start's isolated", id="outside-root"),
        pytest.param("permissions", "0700 permissions", id="loose-permissions"),
    ],
)
def test_should_refuse_compromised_cache_layout_when_verifying_launch(
    tmp_path: Path, defect: str, expected_match: str
) -> None:
    # Given: A fresh isolated cache root mutated with one launch-time integrity defect.
    with ExitStack() as cleanup:
        env, _record = prepare_isolated_compile_cache("start00000004", {}, cleanup)
        triton_dir = Path(env["TRITON_CACHE_DIR"])
        cache_root = triton_dir.parent
        if defect == "nonempty":
            (triton_dir / "cached.cubin").write_bytes(b"stale")
        elif defect == "symlink":
            outside = tmp_path / "target"
            outside.mkdir(mode=_OWNER_ONLY_DIR_MODE)
            outside.chmod(_OWNER_ONLY_DIR_MODE)
            triton_dir.rmdir()
            triton_dir.symlink_to(outside)
        elif defect == "shared":
            env["JAX_COMPILATION_CACHE_DIR"] = env["TRITON_CACHE_DIR"]
        elif defect == "missing":
            env.pop("TRITON_CACHE_DIR")
        elif defect == "outside":
            outside = tmp_path / "external-cache"
            outside.mkdir(mode=_OWNER_ONLY_DIR_MODE)
            outside.chmod(_OWNER_ONLY_DIR_MODE)
            env["TRITON_CACHE_DIR"] = str(outside)
        else:
            triton_dir.chmod(_WORLD_READABLE_DIR_MODE)
        # When: Verifying the child environment right before launch.
        # Then: Verification fails closed with BENCH_COMPILE_CACHE naming the exact defect.
        with pytest.raises(BenchmarkError, match=expected_match) as caught:
            verify_isolated_compile_cache(env, expected_root=cache_root)
        assert caught.value.code == "BENCH_COMPILE_CACHE"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([Decimal(10)], Decimal(10), id="single-odd"),
        pytest.param([Decimal(30), Decimal(10), Decimal(20)], Decimal(20), id="three-odd"),
        pytest.param([Decimal(10), Decimal(20)], Decimal(15), id="two-even-mean"),
        pytest.param(
            [Decimal(40), Decimal(10), Decimal(21), Decimal(20)],
            Decimal("20.5"),
            id="four-even-half-mean",
        ),
        pytest.param(
            [Decimal(9), Decimal(1), Decimal(8), Decimal(2), Decimal(5), Decimal(6)],
            Decimal("5.5"),
            id="six-even-mean",
        ),
        pytest.param(
            [Decimal(item) for item in (100, 102, 104, 106, 108, 110, 112, 114, 116)],
            Decimal(108),
            id="nine-odd-median",
        ),
    ],
)
def test_should_compute_exact_even_and_odd_medians_when_summarizing_values(
    values: list[Decimal], expected: Decimal
) -> None:
    # Given: An unsorted odd- or even-length sequence of positive Decimal estimates.
    # When: Computing the shared median helper.
    actual = median_decimal(values)
    # Then: Odd counts return the middle element and even counts return the mean of the two middle.
    assert actual == expected
    assert median([10, 21, 20, 40]) == Decimal("20.5")
    with pytest.raises(BenchmarkError, match="at least one value") as empty_err:
        median_decimal([])
    assert empty_err.value.code == "BENCH_SAMPLE_DURATION"


def test_should_attest_isolated_compile_cache_on_ready_when_launching_worker_session(
    tmp_path: Path,
) -> None:
    # Given: A live supervised ordinary session launched through WorkerClient.
    with (
        session_fixture(tmp_path, "good") as (worker, declaration, directory),
        worker.ordinary_session(declaration) as session,
    ):
        # When: Inspecting READY, EMPTY, and FINISH exchange records.
        ready_cache = require_object(
            session.ready["compile_cache_isolation"], "compile_cache_isolation"
        )
        retained = read_session_evidence(directory, sealed=False)[0].record
        empty = session.empty()
        session.run(1)
        session.run(1)
        terminal = session.finish()
    # Then: Only READY carries the verified compile_cache_isolation attestation.
    assert ready_cache == {
        "isolated": True,
        "verified_at_launch": True,
        "variables": list(ISOLATED_COMPILE_CACHE_VARIABLES),
    }
    assert retained["compile_cache_isolation"] == ready_cache
    assert "compile_cache_isolation" not in empty
    assert "compile_cache_isolation" not in terminal

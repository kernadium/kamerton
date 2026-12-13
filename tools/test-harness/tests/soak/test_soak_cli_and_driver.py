"""Tests for EngineSoakDriver over WorkerClient/OrdinarySessionClient and standalone soak CLI."""

from __future__ import annotations

import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, load_json, require_array, require_object
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.soak import (
    SOAK_REPORT_SCHEMA,
    EngineSoakDriver,
    SoakDriverOptions,
    SoakRouteSpec,
    SoakSettings,
    engine_driver,
    resolve_route_launch,
    run_soak_session,
    soak_route_spec,
)
from kamerton_benchmark.soak import __main__ as soak_cli
from kamerton_build import shared_tools

from .soak_fake_engine_support import (
    FAKE_SOURCE_BINDING,
    REPO_ROOT,
    fake_launch,
    write_fake_engine,
)

_EXPECTED_SHIPPING_ROUTES = 19
_REACTANT_SOAK_BATCH_SIZE = 64
_INVALID_CLI_ARGUMENT_EXIT = 2


def test_should_list_all_nineteen_routes_when_cli_receives_list_routes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the standalone soak CLI pointed at the repository root
    # When: invoking --list-routes
    exit_code = soak_cli.main(["--repository-root", str(REPO_ROOT), "--list-routes"])
    captured = json.loads(capsys.readouterr().out)

    # Then: CLI exits 0 and emits all 19 pre-declared shipping soak routes
    assert exit_code == 0
    rows = [require_object(row, "route") for row in require_array(captured["routes"], "routes")]
    assert len(rows) == _EXPECTED_SHIPPING_ROUTES
    assert {
        row["device"]
        for row in rows
        if (row["engine_id"], row["backend_id"]) == ("julia", "reactant_xla")
    } == {"CPU", "GPU"}


def test_should_refuse_ambiguous_route_when_reactant_device_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: the live Julia Reactant routes share an engine and backend.
    monkeypatch.setattr(
        soak_cli, "exclusive_gpu_lease", lambda *_args, **_kwargs: pytest.fail("lease requested")
    )
    args = ["--repository-root", str(REPO_ROOT), "--engine", "julia", "--backend", "reactant_xla"]
    # When: the CLI and lookup receive only the ambiguous pair.
    with pytest.raises(SystemExit) as cli_error:
        soak_cli.main(args)
    # Then: both refuse before any engine or lease is opened, with a device hint.
    assert cli_error.value.code == _INVALID_CLI_ARGUMENT_EXIT
    assert "ambiguous soak route 'julia'/'reactant_xla'; pass --device CPU or GPU" in (
        capsys.readouterr().err
    )
    with pytest.raises(ValueError, match="ambiguous soak route"):
        soak_route_spec(REPO_ROOT, "julia", "reactant_xla")


@pytest.mark.parametrize(
    ("device", "expected_device"),
    (pytest.param("cpu", "CPU", id="cpu"), pytest.param("GPU", "GPU", id="gpu")),
)
def test_should_pass_selected_route_to_driver_when_cli_names_a_reactant_device(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    device: str,
    expected_device: str,
) -> None:
    # Given: the CLI's driver and soak are replaced with in-process observations.
    selected: list[SoakRouteSpec] = []

    def capture_route(
        _root: Path, route: SoakRouteSpec, _work_dir: Path
    ) -> nullcontext[SoakRouteSpec]:
        selected.append(route)
        return nullcontext(route)

    monkeypatch.setattr(soak_cli, "exclusive_gpu_lease", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(soak_cli, "EngineSoakDriver", capture_route)
    monkeypatch.setattr(
        soak_cli, "run_soak_session", lambda _route, _driver, _settings: {"status": "passed"}
    )
    # When: the engine/backend pair is disambiguated by the CLI's device option.
    exit_code = soak_cli.main(
        [
            "--repository-root",
            str(REPO_ROOT),
            "--engine",
            "julia",
            "--backend",
            "reactant_xla",
            "--work-dir",
            str(tmp_path),
            "--device",
            device,
        ]
    )
    # Then: the driver's actual route argument carries the selected physical device.
    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == {"status": "passed"}
    (route,) = selected
    assert (route.engine_id, route.backend_id, route.device) == (
        "julia",
        "reactant_xla",
        expected_device,
    )


@pytest.mark.parametrize(
    ("device", "plan", "network", "depot_route"),
    (
        pytest.param("CPU", "julia-reactant-cpu", "network_1", "cpu", id="reactant-cpu"),
        pytest.param("GPU", "julia-gpu", "network_2", "rocm", id="reactant-rocm"),
    ),
)
def test_should_bind_real_execution_and_workload_when_reactant_device_is_selected(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    plan: str,
    network: str,
    depot_route: str,
) -> None:
    # Given: actual registered templates and profiles, without needing a built launcher or depot.
    template = load_json(
        REPO_ROOT / "benchmarks/plans" / f"{plan}-forward-session.json", "session route template"
    )
    route = soak_route_spec(REPO_ROOT, "julia", "reactant_xla", device)
    monkeypatch.setattr(
        engine_driver, "route_command_and_outputs", lambda *_args: (["/fixture/julia"], [], [])
    )
    monkeypatch.setattr(engine_driver, "source_identity", lambda *_a, **_kw: FAKE_SOURCE_BINDING)
    monkeypatch.setattr(
        shared_tools,
        "julia_depot_path",
        lambda _root, *, reactant_route: f"/depot/{reactant_route}",
    )
    # When: the real driver resolves its descriptor, runtime environment, and training profile.
    launch = resolve_route_launch(REPO_ROOT, route)
    profile, workload = engine_driver._load_soak_profile(REPO_ROOT, route)
    # Then: the selected row supplies the exact execution, device-specific depot, and workload.
    assert launch.requested_execution == template["requested_execution"]
    assert launch.env["JULIA_DEPOT_PATH"] == f"/depot/{depot_route}"
    assert workload.network_id == network and workload.batch_size == _REACTANT_SOAK_BATCH_SIZE
    assert require_object(profile["optimizer_configuration"], "optimizer")["optimizer_variant"] == (
        "adamw32"
    )


def test_should_run_engine_soak_driver_over_worker_session_when_soak_executes(
    tmp_path: Path,
) -> None:
    # Given: a fake engine implementing init, train --session, and forward loss commands
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    now_ns = [1_000_000_000]

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    # When: opening EngineSoakDriver and running a shortened soak session via WorkerClient
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with (
        exclusive_gpu_lease("soak-driver-test", lock_path=gpu_lock),
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "work",
            options=SoakDriverOptions(launch=fake_launch(script), cycle_batches=2),
        ) as drv,
    ):
        report = run_soak_session(
            route,
            drv,
            SoakSettings(warmup_seconds=1, measured_seconds=45, minute_interval_seconds=1),
            clock_ns=ticking_clock,
        )

    # Then: live session, warmup replay, and fixed-batch end loss succeed on real host VmHWM
    assert report["schema"] == SOAK_REPORT_SCHEMA and report["status"] == "passed"
    assert report["release_evidence"] is False
    loss = require_object(report["loss_check"], "loss_check")
    assert loss["status"] == "passed"
    assert float(str(loss["end_loss"])) < float(str(loss["warmup_loss"]))
    host = require_object(require_object(report["memory_comparison"], "mem")["host"], "host")
    assert host["status"] == "passed" and int(str(host["warmup_peak_bytes"])) > 0


def _soak_cli_argv(
    gpu_lock: Path, work_dir: Path, output_path: Path, svg_path: Path | None = None
) -> list[str]:
    argv = [
        "--repository-root",
        str(REPO_ROOT),
        "--gpu-lock",
        str(gpu_lock),
        "--engine",
        "dotnet_educational",
        "--backend",
        "cpu_scalar",
        "--work-dir",
        str(work_dir),
        "--output",
        str(output_path),
        "--warmup-seconds",
        "1",
        "--measured-seconds",
        "45",
        "--minute-interval-seconds",
        "1",
    ]
    if svg_path is not None:
        argv.extend(["--svg", str(svg_path)])
    return argv


def test_should_write_json_svg_and_exit_status_when_invoking_soak_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: CLI patched to resolve the fake engine launch for pass and loss-explosion cases
    script = write_fake_engine(tmp_path / "fake_engine")
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    out_pass, svg_pass, out_fail = (
        tmp_path / "pass.json",
        tmp_path / "pass.svg",
        tmp_path / "fail.json",
    )
    now_ns = [1_000_000_000]

    def ticking_clock() -> int:
        now_ns[0] += 1_000_000_000
        return now_ns[0]

    monkeypatch.setattr(
        engine_driver, "resolve_route_launch", lambda *_a, **_kw: fake_launch(script)
    )
    monkeypatch.setattr(
        soak_cli, "run_soak_session", partial(run_soak_session, clock_ns=ticking_clock)
    )

    # When: running the CLI with shortened settings for passing and exploding-loss engines
    rc_pass = soak_cli.main(_soak_cli_argv(gpu_lock, tmp_path / "w-pass", out_pass, svg_pass))
    monkeypatch.setattr(
        engine_driver,
        "resolve_route_launch",
        lambda *_a, **_kw: fake_launch(script, mode="explode"),
    )
    rc_fail = soak_cli.main(_soak_cli_argv(gpu_lock, tmp_path / "w-fail", out_fail))

    # Then: passing run exits 0 with canonical JSON + SVG; exploding loss exits 1 and fails closed
    assert rc_pass == 0 and out_pass.is_file() and svg_pass.is_file()
    assert "<svg " in svg_pass.read_text(encoding="utf-8")
    pass_doc = json.loads(out_pass.read_bytes())
    assert pass_doc["status"] == "passed" and pass_doc["release_evidence"] is False
    assert rc_fail == 1
    fail_doc = json.loads(out_fail.read_bytes())
    assert fail_doc["status"] == "failed"
    assert any(
        "loss_explosion:" in str(item) for item in require_array(fail_doc["hard_failures"], "hf")
    )


def test_should_resolve_command_override_when_source_binding_is_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a registered route with command_override and mocked source binding
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    monkeypatch.setattr(engine_driver, "source_identity", lambda *_a, **_kw: FAKE_SOURCE_BINDING)

    # When: resolving the route launch with an explicit command override
    bound = resolve_route_launch(REPO_ROOT, route, command_override=("/bin/true",))

    # Then: argv, requested_execution, and source_binding are bound cleanly
    assert bound.argv == ("/bin/true",)
    assert bound.requested_execution["engine_id"] == "dotnet_educational"
    assert bound.source_binding == FAKE_SOURCE_BINDING


def test_should_reject_wrong_device_when_registered_backend_is_cpu_only() -> None:
    # Given: a CPU-only route that still resolves without explicit disambiguation.
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    # When: the lookup and launch are each explicitly given a GPU selector.
    with pytest.raises(ValueError, match=r"unknown soak route.*on 'GPU'") as lookup_error:
        soak_route_spec(REPO_ROOT, route.engine_id, route.backend_id, "GPU")
    with pytest.raises(ValueError, match="no unique registered route descriptor") as launch_error:
        resolve_route_launch(
            REPO_ROOT, route._replace(device="GPU"), command_override=("/bin/true",)
        )
    # Then: neither path falls back to the equally named CPU route.
    assert route.device == "CPU"
    assert route.backend_id in str(lookup_error.value)
    assert f"{route.backend_id} on GPU" in str(launch_error.value)


@pytest.mark.parametrize(
    ("mode", "expected_code"),
    [
        pytest.param("stalled", "BENCH_SESSION_TIMEOUT", id="stalled-ack"),
        pytest.param("truncated", "BENCH_SESSION_FRAME", id="truncated-ack"),
        pytest.param("oversized", "BENCH_SESSION_FRAME", id="oversized-length"),
    ],
)
def test_should_fail_closed_and_reap_child_when_ack_is_stalled_truncated_or_oversized(
    tmp_path: Path, mode: str, expected_code: str
) -> None:
    # Given: a child whose RUN(1) ack stalls, truncates, or declares an oversized length
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    child_pid = 0

    # When: running one bounded step through EngineSoakDriver and exiting the context
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with (
        exclusive_gpu_lease("soak-ack-test", lock_path=gpu_lock),
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / mode,
            options=SoakDriverOptions(
                launch=fake_launch(script, mode=mode),
                cycle_batches=2,
                command_timeout_seconds=5,
                step_timeout_seconds=1,
            ),
        ) as drv,
    ):
        child_pid = next(iter(drv.pids()))
        with pytest.raises(BenchmarkError) as caught:
            drv.run_step()

    # Then: failure uses the exact bounded supervision error and teardown reaps the child
    assert caught.value.code == expected_code
    assert child_pid > 0 and not Path(f"/proc/{child_pid}").exists()


def test_should_complete_without_deadlock_when_healthy_child_writes_heavy_stderr(
    tmp_path: Path,
) -> None:
    # Given: a healthy child emitting >128 KiB to stderr across READY and RUN(1)
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    now_ns = [1_000_000_000]

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    # When: running the soak session through WorkerClient's concurrent SessionPipe draining
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with (
        exclusive_gpu_lease("soak-stderr-test", lock_path=gpu_lock),
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "stderr-heavy",
            options=SoakDriverOptions(
                launch=fake_launch(script, mode="heavy-stderr"),
                cycle_batches=2,
                command_timeout_seconds=10,
                step_timeout_seconds=5,
            ),
        ) as drv,
    ):
        report = run_soak_session(
            route,
            drv,
            SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1),
            clock_ns=ticking_clock,
        )

    # Then: stderr drains and the run finishes and judges loss, but one sample cannot judge trend.
    assert report["hard_failures"] == ["memory_trend_unavailable:host:too_few_scheduled_samples"]
    assert report["step_counts"] == {"warmup": 2, "measured": 2}
    assert require_object(report["loss_check"], "loss_check")["status"] == "passed"


def test_should_reap_lingering_child_when_engine_stays_alive_after_finish(
    tmp_path: Path,
) -> None:
    # Given: a child that sends a valid FINISH ack but stays alive sleeping instead of exiting
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    child_pid = 0

    # When: finish() hits the worker's FINISH drain/exit deadline and the context exits
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with (
        exclusive_gpu_lease("soak-lingering-test", lock_path=gpu_lock),
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "lingering",
            options=SoakDriverOptions(
                launch=fake_launch(script, mode="lingering-after-finish"),
                cycle_batches=2,
                command_timeout_seconds=1,
                step_timeout_seconds=5,
                answer_wait_limit_seconds=60,
            ),
        ) as drv,
    ):
        child_pid = next(iter(drv.pids()))
        drv.run_step()
        with pytest.raises(BenchmarkError) as caught:
            drv.finish()

    # Then: worker session failed closed on strict FINISH timeout and reaped the lingering child
    assert caught.value.code == "BENCH_SESSION_TIMEOUT"
    assert child_pid > 0 and not Path(f"/proc/{child_pid}").exists()

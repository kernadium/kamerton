"""CLI contracts, visibility rules, and whole-registry partition proofs for --gpu-only mode."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn, cast

import pytest
from kamerton_build import cli, execution, gpu_authority, gpu_routing, native_rows
from kamerton_build.gpu_authority import (
    DECLARED,
    FREE,
    SKIPPED_GPU_ONLY,
    SKIPPED_NO_GPU,
    WHOLE,
    GpuPlan,
    Job,
)
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import gate_execution
from kamerton_quality.coverage_rust import coverage_rust_environment

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository

_USAGE = 2
_UNMARKED_COMPONENTS = frozenset(
    {
        "cpp_hip",
        "cpp_kokkos",
        "dotnet_educational",
        "dotnet_optimized",
        "hardware_limits_native",
        "rust_burn",
        "rust_cubecl",
        "rust_educational",
        "rust_optimized",
    }
)


class _StubAuthority:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path

    def run(self, job: Job, command: Callable[[object], int]) -> int:
        del job
        return command(None)


@pytest.mark.parametrize(
    ("verb", "flag"),
    [
        pytest.param("check", "--no-gpu", id="check-no-gpu"),
        pytest.param("check", "--gpu-only", id="check-gpu-only"),
        pytest.param("test", "--no-gpu", id="test-no-gpu"),
        pytest.param("test", "--gpu-only", id="test-gpu-only"),
    ],
)
def test_should_accept_gpu_mode_flags_when_verb_is_check_or_test(verb: str, flag: str) -> None:
    # Given: the front-door parser.
    parser = cli.parser()
    # When: --no-gpu or --gpu-only is passed to check or test.
    parsed = parser.parse_args([verb, flag])
    # Then: the selected flag is active and its complement stays false.
    assert parsed.no_gpu is (flag == "--no-gpu")
    assert parsed.gpu_only is (flag == "--gpu-only")


@pytest.mark.parametrize(
    ("verb", "flag"),
    [
        pytest.param("list", "--gpu-only", id="list-gpu-only"),
        pytest.param("list", "--no-gpu", id="list-no-gpu"),
        pytest.param("build", "--gpu-only", id="build-gpu-only"),
        pytest.param("build", "--no-gpu", id="build-no-gpu"),
    ],
)
def test_should_reject_gpu_mode_flags_when_verb_does_not_support_them(verb: str, flag: str) -> None:
    # Given: the front-door parser.
    parser = cli.parser()
    # When: --no-gpu or --gpu-only is passed to a verb outside check and test.
    # Then: argument parsing fails with usage status.
    with pytest.raises(BuildError) as caught:
        parser.parse_args([verb, flag])
    assert caught.value.code == _USAGE


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["check", "--no-gpu", "--gpu-only"], id="check-both-modes"),
        pytest.param(["test", "--no-gpu", "--gpu-only"], id="test-both-modes"),
        pytest.param(
            [
                "check",
                "--gpu-only",
                "--full",
                "--release-output",
                "build/r",
                "--comparison-ref",
                "m",
            ],
            id="gpu-only-full",
        ),
        pytest.param(
            [
                "check",
                "--gpu-only",
                "--changed",
                "--development-output",
                "build/d",
                "--comparison-ref",
                "m",
            ],
            id="gpu-only-changed",
        ),
        pytest.param(["check", "--gpu-only", "--generated"], id="gpu-only-generated"),
        pytest.param(
            ["check", "--no-gpu", "--full", "--release-output", "build/r", "--comparison-ref", "m"],
            id="no-gpu-full",
        ),
        pytest.param(
            [
                "check",
                "--no-gpu",
                "--changed",
                "--development-output",
                "build/d",
                "--comparison-ref",
                "m",
            ],
            id="no-gpu-changed",
        ),
        pytest.param(["check", "--no-gpu", "--generated"], id="no-gpu-generated"),
        pytest.param(["check", "--gpu-only", "--route", "cpu"], id="check-gpu-only-cpu-route"),
        pytest.param(["test", "--gpu-only", "--route", "cpu"], id="test-gpu-only-cpu-route"),
        pytest.param(["check", "--no-gpu", "--route", "gpu"], id="check-no-gpu-gpu-route"),
        pytest.param(["test", "--no-gpu", "--route", "gpu"], id="test-no-gpu-gpu-route"),
        pytest.param(["check", "--no-gpu", "--gpu-time-limit", "30"], id="no-gpu-time-limit"),
        pytest.param(["test", "--no-gpu", "--gpu-priority", "1"], id="no-gpu-priority"),
    ],
)
def test_should_refuse_contradictory_gpu_mode_options_when_cli_validates_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    # Given: a repository and an execution seam that must not be reached.
    repository(tmp_path)

    def unexpected(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("contradictory GPU mode options reached execution")

    monkeypatch.setattr(execution, "selected_quality_host", unexpected)
    monkeypatch.setattr(execution, "native", unexpected)
    # When: contradictory GPU mode flags enter the CLI.
    code = cli.main([*arguments, "--repository-root", str(tmp_path), "--json"])
    envelope = json.loads(capsys.readouterr().out)
    # Then: the CLI refuses with usage exit 2 before launching anything.
    assert code == _USAGE and envelope["exit_code"] == _USAGE
    assert envelope["status"] == "failed" and envelope["errors"]


def test_should_refuse_contradictory_native_options_when_constructed_directly(
    tmp_path: Path,
) -> None:
    # Given: an authority plan and a repository registry.
    plan = GpuPlan(cast("gpu_authority.GpuAuthority", _StubAuthority(tmp_path / "gpu.lock")), {})
    registry = repository(tmp_path)
    # When: contradictory NativeOptions or native() route/mode pairs are supplied.
    # Then: each fails closed with BuildError exit 2.
    with pytest.raises(BuildError, match="cannot both be set") as both_modes:
        execution.NativeOptions(no_gpu=True, gpu_only=True)
    assert both_modes.value.code == _USAGE
    with pytest.raises(BuildError, match="GPU authority") as no_gpu_authority:
        execution.NativeOptions(no_gpu=True, gpu=plan)
    assert no_gpu_authority.value.code == _USAGE
    with pytest.raises(BuildError, match="--route cpu") as cpu_conflict:
        execution.native(
            registry,
            registry.select(None, "python_jax"),
            "test",
            "cpu",
            execution.NativeOptions(gpu_only=True),
        )
    assert cpu_conflict.value.code == _USAGE
    with pytest.raises(BuildError, match="--route gpu") as gpu_conflict:
        execution.native(
            registry,
            registry.select(None, "python_jax"),
            "test",
            "gpu",
            execution.NativeOptions(no_gpu=True),
        )
    assert gpu_conflict.value.code == _USAGE


def test_should_name_the_gpu_only_skip_disposition_alike_when_both_packages_are_compared() -> None:
    # Given: the GPU-only skip constant in kamerton_build and in kamerton_quality.
    # When: both values are compared.
    # Then: they share the exact same string identifier.
    assert gpu_authority.SKIPPED_GPU_ONLY == gate_execution.SKIPPED_GPU_ONLY == "skipped_gpu_only"


@pytest.mark.parametrize(
    ("scope", "authority_on", "expected_hidden"),
    [
        pytest.param(FREE, False, True, id="free-without-authority"),
        pytest.param(FREE, True, True, id="free-with-authority"),
        pytest.param(DECLARED, False, False, id="declared-without-authority"),
        pytest.param(DECLARED, True, False, id="declared-with-authority"),
        pytest.param(WHOLE, False, False, id="whole-without-authority"),
        pytest.param(WHOLE, True, False, id="whole-with-authority"),
    ],
)
def test_should_hide_devices_only_for_free_commands_when_gpu_only_mode_runs(
    scope: str, authority_on: bool, expected_hidden: bool
) -> None:
    # Given: a command scope in --gpu-only mode with or without the GPU authority.
    # When: device hiding is queried.
    observed = gpu_authority.hides_devices(
        scope, no_gpu=False, authority_on=authority_on, gpu_only=True
    )
    # Then: DECLARED and WHOLE commands see devices; FREE prerequisites stay hidden.
    assert observed is expected_hidden


@pytest.mark.parametrize(
    "verb", [pytest.param("check", id="check"), pytest.param("test", id="test")]
)
def test_should_partition_every_registered_command_across_all_components_when_modes_combine(
    verb: str,
) -> None:
    # Given: every component in the real repository registry.
    registry = Registry.load(ROOT)
    rows = registry.components
    scopes = gpu_routing.plan_scopes(rows, verb, None)
    prerequisites = gpu_routing.shared_gpu_free_commands(rows, verb, None)
    no_gpu_filter = gpu_routing.GpuCommandFilter(no_gpu=True, scopes=scopes)
    gpu_only_filter = gpu_routing.GpuCommandFilter(
        gpu_only=True, scopes=scopes, prerequisites=prerequisites
    )
    # When: every registered command is evaluated under both --no-gpu and --gpu-only.
    for row in rows:
        component_id = row["component_id"]
        development = row.get("development")
        declared_routes = development.get("command_routes") if development else None
        for gate, commands in gpu_routing.registered_gates(row["gates"], verb).items():
            for index, command in enumerate(commands):
                argv = tuple(command)
                no_gpu_skip = no_gpu_filter.skip_disposition(component_id, gate, argv)
                gpu_only_skip = gpu_only_filter.skip_disposition(component_id, gate, argv)
                # Then: no command is dropped by both passes (zero gap).
                assert not (no_gpu_skip is not None and gpu_only_skip is not None), (
                    component_id,
                    gate,
                    index,
                )
                if component_id in _UNMARKED_COMPONENTS:
                    assert gpu_only_skip is None, (component_id, gate, index)
                if development is None and row.get("proven_gpu_free") is True:
                    assert no_gpu_skip is None and gpu_only_skip == SKIPPED_GPU_ONLY
                if declared_routes is not None:
                    mark = declared_routes[gate][index]
                    if mark == "cpu":
                        assert no_gpu_skip is None and gpu_only_skip == SKIPPED_GPU_ONLY
                    elif mark in {"gpu", "both"}:
                        assert no_gpu_skip == SKIPPED_NO_GPU and gpu_only_skip is None
                    elif mark == "both_gpu_free":
                        assert no_gpu_skip is None and gpu_only_skip is None


def test_should_skip_marked_shared_component_when_gpu_only_runs() -> None:
    # Given: a CPU-only shared row marked proven_gpu_free next to GPU-using hardware_limits_native.
    cpu_cmd = ("pytest", "tools/quality/tests")
    gpu_cmd = ("ctest", "--test-dir", "build/hardware-limits")
    rows = (
        {
            "component_id": "quality_tools",
            "gates": {"test": [list(cpu_cmd)]},
            "proven_gpu_free": True,
        },
        {
            "component_id": "hardware_limits_native",
            "gates": {"test": [list(gpu_cmd)]},
            "proven_gpu_free": True,
        },
    )
    scopes = gpu_routing.plan_scopes(rows, "check", None)
    no_gpu_filter = gpu_routing.GpuCommandFilter(no_gpu=True, scopes=scopes)
    gpu_only_filter = gpu_routing.GpuCommandFilter(gpu_only=True, scopes=scopes)
    # When: both shared components are evaluated under --no-gpu and --gpu-only.
    # Then: quality_tools runs hidden under --no-gpu and skips under --gpu-only, while
    # execution_resources keeps hardware_limits_native WHOLE so --gpu-only never skips it.
    assert gpu_only_filter.scope_of("quality_tools", "test", cpu_cmd) == FREE
    assert no_gpu_filter.skip_disposition("quality_tools", "test", cpu_cmd) is None
    assert gpu_only_filter.skip_disposition("quality_tools", "test", cpu_cmd) == SKIPPED_GPU_ONLY
    assert gpu_only_filter.scope_of("hardware_limits_native", "test", gpu_cmd) == WHOLE
    assert gpu_only_filter.skip_disposition("hardware_limits_native", "test", gpu_cmd) is None


def test_should_keep_scope_whole_when_proven_gpu_free_is_truthy_non_boolean() -> None:
    # Given: unvalidated shared and CPU-engine rows with a truthy non-boolean "false" string.
    command = ("pytest", "tools/quality/tests")
    rows = (
        {
            "component_id": "quality_tools",
            "gates": {"test": [list(command)]},
            "proven_gpu_free": "false",
        },
        {
            "component_id": "rust_educational",
            "gates": {"test": [list(command)]},
            "development": {"route": "cpu", "proven_gpu_free": "false"},
        },
    )
    # When: plan_scopes and routed_authority_scopes evaluate those non-boolean marks.
    scopes = gpu_routing.plan_scopes(rows, "check", None)
    direct = gpu_routing.routed_authority_scopes(
        "quality_tools", {"test": (command,)}, None, None, proven_gpu_free=cast(bool, "false")
    )
    # Then: truthy strings never fail open to FREE; every command stays WHOLE.
    assert scopes[("quality_tools", "test")][command] == WHOLE
    assert scopes[("rust_educational", "test")][command] == WHOLE
    assert direct["test"][command] == WHOLE


def test_should_retain_mismarked_gpu_user_in_gpu_only_when_executor_knows_device_use() -> None:
    # Given: a command marked cpu in command_routes that resource_classification classifies as GPU.
    command = ("pytest", "-m", "rocm", "src/python/triton/tests")
    gates = {"test": (command, ("other-gpu",))}
    development = {"route": "mixed", "command_routes": {"test": ["cpu", "gpu"]}}
    scopes = {
        ("python_triton", gate): gate_scopes
        for gate, gate_scopes in gpu_routing.routed_authority_scopes(
            "python_triton", gates, development, None
        ).items()
    }
    gpu_only_filter = gpu_routing.GpuCommandFilter(gpu_only=True, scopes=scopes)
    # When: --gpu-only decides whether to run the mismarked command.
    # Then: resource_classification forces scope WHOLE, so --gpu-only never skips it.
    assert gpu_only_filter.scope_of("python_triton", "test", command) == WHOLE
    assert gpu_only_filter.skip_disposition("python_triton", "test", command) is None


def test_should_split_mojo_cpu_and_gpu_test_routes_when_gpu_mode_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: mojo with split CPU and GPU test command_routes in spec/quality-gates.json.
    registry = repository(tmp_path)
    launched: list[list[str]] = []
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    bootstrap = importlib.import_module("kamerton_quality.bootstrap")
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: None)

    def _capture(
        _root: Path,
        command: list[str],
        _inputs: dict[str, str],
        _stem: Path,
        _lease: object = None,
    ) -> int:
        launched.append(list(command))
        return 0

    monkeypatch.setattr(native_rows, "run_logged", _capture)
    rows = registry.select("mojo", None)
    # When: test --no-gpu and test --gpu-only run on mojo.
    no_gpu = execution.native(registry, rows, "test", None, execution.NativeOptions(no_gpu=True))
    no_gpu_launched = list(launched)
    launched.clear()
    gpu_only = execution.native(
        registry, rows, "test", None, execution.NativeOptions(gpu_only=True)
    )
    gpu_only_launched = list(launched)
    # Then: --no-gpu runs only test-mojo-cpu-gates and --gpu-only runs only test-mojo-gpu-gates.
    assert [argv[-1] for argv in no_gpu_launched] == ["test-mojo-cpu-gates"]
    assert [row["argv"][-1] for row in no_gpu["skipped_commands"]] == ["test-mojo-gpu-gates"]
    assert [row["disposition"] for row in no_gpu["skipped_commands"]] == [SKIPPED_NO_GPU]
    assert [argv[-1] for argv in gpu_only_launched] == ["test-mojo-gpu-gates"]
    assert [row["argv"][-1] for row in gpu_only["skipped_commands"]] == ["test-mojo-cpu-gates"]
    assert [row["disposition"] for row in gpu_only["skipped_commands"]] == [SKIPPED_GPU_ONLY]

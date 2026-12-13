"""Actual invocation mechanics with synthetic native bytes and fake sensor files."""

import copy
import json
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.hardware_limits import acquisition, context
from kamerton_benchmark.hardware_limits.acquisition import Acquisition, acquire_native_probe
from kamerton_benchmark.hardware_limits.context import (
    context_binding,
    observe_power_policy,
    power_policy_sha256,
    stable_policy,
)
from kamerton_benchmark.hardware_limits.errors import (
    NATIVE_CAPABILITY_REFUSAL_EXIT_CODE,
    ConfigurationError,
    UnassessablePowerPolicyError,
)
from kamerton_benchmark.hardware_limits.receipts import load_acquired_rung
from kamerton_benchmark.hardware_limits.schemas import JsonObject, ValidatedJsonArtifact
from kamerton_benchmark.hardware_limits.work_model.probe_extent import native_probe_extent
from kamerton_benchmark.jsonio import JsonValue
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.power_policy import observe_session_power_policy

from hardware_limits.hardware_limits_cpu_support import create_cpu_roof_probe_fixture
from hardware_limits.hardware_limits_e2e_support import stage_fake_sys_and_proc
from hardware_limits.hardware_limits_fitness_support import create_power_observation


class TestWhenMeasuredContextsAreBound:
    def test_should_keep_the_context_key_when_only_diagnostic_temperature_changes(self) -> None:
        # Given: unchanged machine/provider/build/power identity, with a dynamic sensor change.
        before, after = create_power_observation(), create_power_observation()
        after["diagnostic_sensors_not_policy"] = [{"status": "observed", "value": 55_000}]
        artifact = ValidatedJsonArtifact({"execution_binding": {"sha256": "b" * 64}}, "c" * 64)
        # When: the same authenticated report is bound to both observations.
        first = context_binding(artifact, before, before, {})
        second = context_binding(artifact, before, after, {})
        # Then: raw sensor differences remain retained without splitting a fixed-policy context.
        assert first["machine_toolchain_power_sha256"] == second["machine_toolchain_power_sha256"]
        assert first["after"] != second["after"]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param(
                "power_profile", {"status": "unassessable", "value": None}, id="unknown-profile"
            ),
            pytest.param("mains", {"status": "offline"}, id="offline-power"),
            pytest.param("cpu_policies", [], id="missing-policy"),
            pytest.param(
                "cpu_policies",
                [{"status": "absent", "value": None, "source": "/sys/policy"}],
                id="absent-cpu-policy-refused",
            ),
            pytest.param(
                "cpu_policies",
                [{"status": "observed", "value": None, "source": "/sys/policy"}],
                id="observed-null-cpu-policy-refused",
            ),
            pytest.param(
                "cpu_policies",
                [{"status": "observed", "value": "   ", "source": "/sys/policy"}],
                id="observed-blank-cpu-policy-refused",
            ),
            pytest.param(
                "power_profile",
                {"status": "absent", "value": None, "source": "/sys/profile"},
                id="absent-power-profile-refused",
            ),
            pytest.param(
                "power_profile",
                {"status": "observed", "value": None, "source": "/sys/profile"},
                id="observed-null-power-profile-refused",
            ),
        ],
    )
    def test_should_refuse_unknown_power_when_a_context_cannot_be_measured(
        self, field: str, value: object
    ) -> None:
        # Given: a missing actual policy observation, not an assumed healthy default.
        observation = create_power_observation()
        observation[field] = cast(JsonValue, value)
        # When: the stable context is admitted.
        with pytest.raises(ConfigurationError) as failure:
            stable_policy(observation)
        # Then: missing measurements remain unassessable rather than reusable evidence.
        failure.match("unassessable")

    def test_should_refuse_midwindow_policy_changes_when_the_sampler_observes_a_drift(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual observer boundaries report a changed power profile at the next sample.
        observations = [create_power_observation(), create_power_observation()]
        cast(JsonObject, observations[1]["power_profile"])["value"] = "balanced"
        monkeypatch.setattr(
            context, "observe_power_policy", lambda *_args, **_kwargs: observations.pop(0)
        )
        ticks = iter((0, 1_000_000_000))
        monkeypatch.setattr(
            "kamerton_benchmark.hardware_limits.context.time.monotonic_ns", lambda: next(ticks)
        )
        watch = context.PowerPolicyWatch(None)
        # When: the bounded in-window sampling callback runs.
        with pytest.raises(ConfigurationError) as failure:
            watch.poll()
        # Then: even an eventual restored postflight value cannot hide the observed change.
        failure.match("inside")

    def test_should_change_context_when_a_loader_control_or_host_boot_changes(self) -> None:
        # Given: one report, but different actual launch controls and a different machine boot.
        artifact = ValidatedJsonArtifact({"execution_binding": {"sha256": "b" * 64}}, "c" * 64)
        original = create_power_observation()
        rebooted = copy.deepcopy(original)
        rebooted["host_boot_id_sha256"] = "d" * 64
        # When: independent contexts bind those explicit identities.
        first = context_binding(artifact, original, original, {})
        loader = context_binding(
            artifact, original, original, {"ROCBLAS_TENSILE_LIBPATH": "/other"}
        )
        reboot = context_binding(artifact, rebooted, rebooted, {})
        # Then: a result cannot be reused across the machine/toolchain setting changes.
        assert first["machine_toolchain_power_sha256"] != loader["machine_toolchain_power_sha256"]
        assert first["machine_toolchain_power_sha256"] != reboot["machine_toolchain_power_sha256"]


def _observe_gpu_probe_policy(
    tmp_path: Path, sys_root: Path, proc_root: Path, gpu_pci_bus_id: str = "0000:c3:00.0"
) -> JsonObject:
    gpu_lock = tmp_path / "gpu-policy.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("gpu-policy-test", lock_path=gpu_lock):
        return observe_power_policy(sys_root, gpu_pci_bus_id=gpu_pci_bus_id, proc_root=proc_root)


def _gpu_policy_by_name(observation: JsonObject) -> dict[str, JsonObject]:
    rows = cast(list[JsonObject], observation["gpu_policies"])
    return {Path(str(row["source"])).name: row for row in rows}


class TestWhenGpuPowerPoliciesAreObserved:
    def test_should_record_gpu_policy_files_as_absent_when_they_are_missing(
        self, tmp_path: Path
    ) -> None:
        # Given: a GPU sysfs tree with DPM level observed, but profile mode and power1_cap absent.
        sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
        (gpu_device / "pp_power_profile_mode").unlink()
        (gpu_device / "hwmon/hwmon0/power1_cap").unlink()
        # When: the GPU power policy is observed repeatedly, then profile mode appears.
        first = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        second = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        first_digest = power_policy_sha256(first)
        second_digest = power_policy_sha256(second)
        (gpu_device / "pp_power_profile_mode").write_text("0\n", encoding="ascii")
        with_profile = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        with_profile_digest = power_policy_sha256(with_profile)
        # Then: missing files are absent, digest is stable, and absence enters the digest.
        by_name = _gpu_policy_by_name(first)
        assert by_name["power_dpm_force_performance_level"]["status"] == "observed"
        assert by_name["pp_power_profile_mode"]["status"] == "absent"
        assert by_name["pp_power_profile_mode"]["value"] is None
        assert by_name["power1_cap"]["status"] == "absent"
        assert by_name["power1_cap"]["value"] is None
        assert first_digest == second_digest
        assert first_digest != with_profile_digest

    @pytest.mark.parametrize(
        "fault",
        [
            pytest.param("permission-error", id="existing-file-permission-denied"),
            pytest.param("directory", id="existing-directory-not-file"),
            pytest.param("broken-symlink", id="existing-broken-symlink"),
            pytest.param("empty", id="existing-empty-file"),
            pytest.param("unreadable-power-cap", id="existing-unreadable-power1-cap"),
            pytest.param("unreadable-hwmon", id="existing-unreadable-hwmon-dir"),
        ],
    )
    def test_should_refuse_unreadable_gpu_policy_file_when_an_existing_entry_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        # Given: a GPU sysfs tree where an existing policy file cannot be read cleanly.
        sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
        target = (
            gpu_device / "hwmon"
            if fault == "unreadable-hwmon"
            else gpu_device / "hwmon/hwmon0/power1_cap"
            if fault == "unreadable-power-cap"
            else gpu_device / "pp_power_profile_mode"
        )
        if fault in {"permission-error", "unreadable-power-cap"}:
            real_open = cast(Callable[..., object], Path.open)

            def guarded_open(self: Path, *args: object, **kwargs: object) -> object:
                if self == target:
                    raise PermissionError("synthetic unreadable GPU policy file")
                return real_open(self, *args, **kwargs)

            monkeypatch.setattr(Path, "open", guarded_open)
        elif fault == "unreadable-hwmon":
            for child in (target / "hwmon0").iterdir():
                child.unlink()
            (target / "hwmon0").rmdir()
            target.rmdir()
            target.write_text("not-a-dir\n", encoding="ascii")
        elif fault == "directory":
            target.unlink()
            target.mkdir()
        elif fault == "broken-symlink":
            target.unlink()
            target.symlink_to(tmp_path / "missing-target")
        else:
            target.write_text("", encoding="ascii")
        # When: the GPU power policy is observed and validated for a stable context.
        observation = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        # Then: the unreadable existing entry stays unassessable and is refused.
        assert _gpu_policy_by_name(observation)[target.name]["status"] == "unassessable"
        with pytest.raises(UnassessablePowerPolicyError) as failure:
            stable_policy(observation)
        failure.match("unassessable")

    def test_should_refuse_gpu_power_policy_when_all_gpu_policy_files_are_missing(
        self, tmp_path: Path
    ) -> None:
        # Given: a GPU sysfs tree where every GPU policy file is absent.
        sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
        (gpu_device / "power_dpm_force_performance_level").unlink()
        (gpu_device / "pp_power_profile_mode").unlink()
        (gpu_device / "hwmon/hwmon0/power1_cap").unlink()
        # When: the GPU power policy is observed and checked for stability.
        observation = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        # Then: all entries are absent, and policy admission refuses because none is observed.
        by_name = _gpu_policy_by_name(observation)
        assert set(by_name) == {
            "power_dpm_force_performance_level",
            "pp_power_profile_mode",
            "power1_cap",
        }
        assert all(row["status"] == "absent" and row["value"] is None for row in by_name.values())
        with pytest.raises(UnassessablePowerPolicyError) as failure:
            stable_policy(observation)
        failure.match("unassessable")

    def test_should_refuse_absent_gpu_policy_row_when_a_non_null_value_is_present(self) -> None:
        # Given: a tampered GPU power policy claiming absent status with a non-null value.
        observation = create_power_observation()
        observation["gpu_pci_bus_id"] = "0000:c3:00.0"
        observation["gpu_policies"] = [
            {"status": "observed", "value": "auto", "source": "/sys/gpu/level"},
            {"status": "absent", "value": "0", "source": "/sys/gpu/profile"},
        ]
        # When: the stable context validates the tampered policy observation.
        with pytest.raises(UnassessablePowerPolicyError) as failure:
            stable_policy(observation)
        # Then: malformed absent rows are rejected rather than hashed as valid absence.
        failure.match("unassessable")

    @pytest.mark.parametrize(
        "bad_value",
        [
            pytest.param(None, id="observed-null"),
            pytest.param("", id="observed-empty"),
            pytest.param("   ", id="observed-whitespace"),
            pytest.param(-1, id="observed-negative"),
            pytest.param(True, id="observed-bool"),
        ],
    )
    def test_should_refuse_observed_gpu_policy_row_when_value_is_missing_or_invalid(
        self, bad_value: object
    ) -> None:
        # Given: one GPU policy marked observed with no real value, and the remaining rows absent.
        observation = create_power_observation()
        observation["gpu_pci_bus_id"] = "0000:c3:00.0"
        observation["gpu_policies"] = [
            {"status": "observed", "value": cast(JsonValue, bad_value), "source": "/sys/gpu/level"},
            {"status": "absent", "value": None, "source": "/sys/gpu/profile"},
            {"status": "absent", "value": None, "source": "/sys/gpu/hwmon/hwmon0/power1_cap"},
        ]
        # When: stable_policy validates the stored GPU policy observation.
        with pytest.raises(UnassessablePowerPolicyError) as failure:
            stable_policy(observation)
        # Then: an observed row lacking a real value cannot satisfy the required observation.
        failure.match("unassessable")

    @pytest.mark.parametrize(
        ("gpu_value", "cpu_value"),
        [
            pytest.param("auto", "performance", id="text-values"),
            pytest.param(0, 0, id="zero-integer-values"),
        ],
    )
    def test_should_admit_observed_policy_rows_when_values_are_real_including_zero(
        self, gpu_value: JsonValue, cpu_value: JsonValue
    ) -> None:
        # Given: observed GPU and CPU policy values (including zero) alongside absent GPU rows.
        observation = create_power_observation()
        observation["cpu_policies"] = [
            {"status": "observed", "value": cpu_value, "source": "/sys/cpu/policy0"}
        ]
        observation["gpu_pci_bus_id"] = "0000:c3:00.0"
        observation["gpu_policies"] = [
            {"status": "observed", "value": gpu_value, "source": "/sys/gpu/level"},
            {"status": "absent", "value": None, "source": "/sys/gpu/profile"},
        ]
        # When: stable_policy and power_policy_sha256 validate and hash the observation.
        stable = stable_policy(observation)
        digest = power_policy_sha256(observation)
        # Then: both text values and numeric zero are admitted as real observed policy values.
        assert stable["gpu_policies"] == observation["gpu_policies"]
        assert digest == power_policy_sha256(stable)

    def test_should_produce_equal_policy_digests_when_probe_and_session_read_same_sysfs(
        self, tmp_path: Path
    ) -> None:
        # Given: one sysfs/procfs tree missing profile mode and power1_cap, with a DRM symlink.
        sys_root, proc_root, gpu_device = stage_fake_sys_and_proc(tmp_path)
        (gpu_device / "pp_power_profile_mode").unlink()
        (gpu_device / "hwmon/hwmon0/power1_cap").unlink()
        drm_device = sys_root / "class/drm/card1/device"
        drm_device.parent.mkdir(parents=True, exist_ok=True)
        drm_device.symlink_to(gpu_device)
        # When: both probe and session readers observe the same sysfs tree.
        probe_policy = _observe_gpu_probe_policy(tmp_path, sys_root, proc_root)
        session_policy = observe_session_power_policy(
            sys_root, gpu_device_path=str(drm_device), proc_root=proc_root
        )
        # Then: probe and session stable policies and digests are byte-identical.
        assert stable_policy(probe_policy) == stable_policy(session_policy)
        assert power_policy_sha256(probe_policy) == power_policy_sha256(session_policy)


class TestWhenNativeAllocationExtentsAreAdmitted:
    def test_should_preserve_actual_formats_when_host_and_device_extents_are_derived(self) -> None:
        # Given: a small BF16 GEMM that stores FP32 and a separate copy phase.
        options = (
            "--compute-rows",
            "3",
            "--compute-contraction",
            "5",
            "--compute-columns",
            "7",
            "--bandwidth-bytes",
            "16",
            "--operand-format",
            "bf16",
        )
        # When: allocation admission is derived without independent-VRAM assumptions.
        sizes = native_probe_extent("gpu", options)
        # Then: operands, FP32 output, full expected/poison/readback and copy buffers stay explicit.
        assert sizes.device_compute_bytes == 2 * (3 * 5 + 5 * 7) + 4 * 3 * 7
        assert sizes.host_compute_bytes == 2 * (3 * 5 + 5 * 7) + 3 * 4 * 3 * 7
        assert (
            sizes.unified_admission_bytes == sizes.host_compute_bytes + sizes.device_compute_bytes
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param(("--compute-rows", "0"), id="zero-extent"),
            pytest.param(("--compute-rows", "1", "--compute-rows", "2"), id="duplicate-option"),
            pytest.param(("--compute-rows", str(1 << 64)), id="uint64-overflow"),
            pytest.param(("--compute-rows",), id="missing-value"),
        ],
    )
    def test_should_refuse_invalid_options_when_native_allocation_sizes_are_planned(
        self, arguments: tuple[str, ...]
    ) -> None:
        # Given: native options outside the closed extent/argument domain.
        invalid = arguments
        # When: admission derives its configuration-dependent allocation bound.
        with pytest.raises(ConfigurationError) as failure:
            native_probe_extent("gpu", invalid)
        # Then: malformed or overflowing plans cannot reach native allocation.
        failure.match("invalid|repeated|uint64|pairs")


class TestWhenTheActualNativeControllerRunsOnHostFixtures:
    @pytest.mark.parametrize(
        "native_exit",
        [pytest.param(0, id="complete-native-fixture"), pytest.param(5, id="native-refusal")],
    )
    def test_should_join_the_actual_process_when_a_synthetic_native_producer_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_exit: int
    ) -> None:
        # Given: an actual executable fixture and synthetic sensor/source/resource seams.
        tail = (
            'print("capability_refused:bf16_cblas_entrypoint_unavailable:fixture",file=sys.stderr)\n'
            if native_exit == NATIVE_CAPABILITY_REFUSAL_EXIT_CODE
            else ""
        )
        plan = create_native_acquisition_plan(
            tmp_path, monkeypatch, tail + f"raise SystemExit({native_exit})\n"
        )
        # When: the same real launch/drain/cleanup mechanics run for either native exit.
        outcome = _run_fixture(plan)
        # Then: success retains verified output and refusal retains its actual exit and stream.
        assert outcome["exit"] == native_exit
        assert "synthetic-native-only" in str(outcome["stream"])

    @pytest.mark.parametrize(
        ("tail", "outcome", "timeout"),
        [
            pytest.param(
                "os.kill(os.getppid(),signal.SIGTERM)\ntime.sleep(60)\n",
                "cancelled",
                5,
                id="actual-termination-signal",
            ),
            pytest.param("time.sleep(60)\n", "timed_out", 1, id="actual-native-deadline"),
        ],
    )
    def test_should_join_owned_children_when_a_native_run_is_interrupted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        tail: str,
        outcome: str,
        timeout: int,
    ) -> None:
        # Given: an owned child records its own PID before signal/deadline interruption.
        previous_handler = signal.getsignal(signal.SIGTERM)
        plan = replace(
            create_native_acquisition_plan(tmp_path, monkeypatch, tail), timeout_seconds=timeout
        )
        # When: the bounded controller observes cancellation or its native deadline.
        with pytest.raises(ConfigurationError) as failure:
            acquire_native_probe(plan)
        # Then: that exact child is joined, and the parent's signal handler is restored.
        failure.match(outcome)
        owned_pid = int((plan.repository_root / "owned.pid").read_text(encoding="ascii"))
        assert f"pid={owned_pid}" in str(failure.value)
        with pytest.raises(ProcessLookupError):
            os.kill(owned_pid, 0)
        assert signal.getsignal(signal.SIGTERM) == previous_handler

    def test_should_refuse_before_launch_when_an_actual_timing_marker_is_present(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a fake native producer and an actual marker in its isolated test workspace.
        guard = acquisition.resource_guard
        plan = create_native_acquisition_plan(tmp_path, monkeypatch, "raise SystemExit(0)\n")
        monkeypatch.setattr(acquisition, "resource_guard", guard)
        plan.timing_marker.write_text("synthetic held window", encoding="ascii")
        # When: the actual resource guard runs inside the common-lock boundary.
        with pytest.raises(ConfigurationError) as failure:
            acquire_native_probe(plan)
        # Then: no native process/report is started during that window.
        failure.match("timing window")
        assert not plan.report.exists()
        assert not (plan.repository_root / "owned.pid").exists()


def create_native_acquisition_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail: str
) -> Acquisition:
    """One cohesive fixture-byte/source-identity setup, not a product hook."""
    script = (
        f"#!{sys.executable}\nimport sys,os,signal,time\nfrom pathlib import Path\n"
        "args=sys.argv[1:]\nreport=Path(args[args.index('--report')+1])\n"
        "root=Path(__file__).resolve().parents[3]\n"
        "report.parent.mkdir(parents=True,exist_ok=True)\n"
        "report.write_bytes((root/'seed.json').read_bytes())\n"
        "(root/'owned.pid').write_text(str(os.getpid()))\n"
        "print('synthetic-native-only',flush=True)\n" + tail
    ).encode()
    fixture = create_cpu_roof_probe_fixture(tmp_path, script)
    fixture.executable_path.chmod(0o755)
    (fixture.repository_root / "seed.json").write_text(
        json.dumps(fixture.document), encoding="utf-8"
    )
    monkeypatch.setattr(acquisition, "resource_guard", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        context, "observe_power_policy", lambda *_args, **_kwargs: create_power_observation()
    )
    return Acquisition(
        fixture.repository_root,
        fixture.executable_path,
        fixture.report_path,
        (
            "--cpus",
            "0,2",
            "--threads",
            "2",
            "--matrix-rows",
            "8",
            "--matrix-contraction",
            "8",
            "--matrix-columns",
            "8",
            "--buffer-bytes",
            "4096",
        ),
        "cpu",
        tmp_path / "fixture-machine.lock",
        tmp_path / "TIMING-ACTIVE",
        timeout_seconds=5,
    )


def _run_fixture(plan: Acquisition) -> dict[str, object]:
    receipt = acquire_native_probe(plan)
    if receipt["exit_code"] == 0:
        receipt_path = plan.repository_root / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        rung = load_acquired_rung("cpu", plan.report, receipt_path, plan.repository_root)
        assert rung.provider == "openblas"
    return {"exit": receipt["exit_code"], "stream": receipt["stdout"]}

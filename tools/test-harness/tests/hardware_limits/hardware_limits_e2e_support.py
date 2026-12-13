"""Shared production-producer staging helpers for hardware-limits end-to-end binding tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import cast

from benchmark_source_support import _git_executable
from kamerton_benchmark.hardware_limits.context import context_binding, observe_power_policy
from kamerton_benchmark.hardware_limits.probe_reports.cpu_roof_probe_report import (
    load_verified_cpu_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.probe_reports.roof_probe_report import (
    load_verified_roof_probe_report,
)
from kamerton_benchmark.hardware_limits.task_limits import SELECTION_SCHEMA
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.gpu_target import parse_pci_bus_id
from kamerton_benchmark.machine.machine_identity import (
    add_run_identity,
    observe_run_identity,
)
from kamerton_benchmark.machine.measurement_fitness import observe_fitness
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS

from hardware_limits.hardware_limits_cpu_support import (
    create_cpu_roof_probe_fixture,
    recompute_execution_binding_sha256,
)
from hardware_limits.hardware_limits_cpu_support import (
    recompute_measurement_binding_sha256 as recompute_cpu_measurement_binding,
)
from hardware_limits.hardware_limits_rocm_support import (
    create_roof_probe_fixture,
    recompute_binding_sha256,
)
from hardware_limits.hardware_limits_rocm_support import (
    recompute_measurement_binding_sha256 as recompute_rocm_measurement_binding,
)

ROOT = Path(__file__).resolve().parents[4]
STRIX_CPU = "AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S"
STRIX_REL = Path("benchmarks/hardware/devices/strix-halo.json")
NETWORK_1: JsonObject = {
    "input_width": 32,
    "model_width": 512,
    "intermediate_width": 1376,
    "block_count": 4,
    "output_width": 1,
    "output_bias": False,
}
NETWORK_2: JsonObject = {
    "input_width": 32,
    "model_width": 768,
    "intermediate_width": 2048,
    "block_count": 16,
    "output_width": 1,
    "output_bias": False,
}


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="ascii")


def copy_hardware_config(repo_root: Path) -> None:
    """Copy the registered Strix Halo device spec, catalog, and schema into a fixture root."""
    (repo_root / "benchmarks/hardware/devices").mkdir(parents=True, exist_ok=True)
    (repo_root / "benchmarks/schemas").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / STRIX_REL, repo_root / STRIX_REL)
    shutil.copy2(
        ROOT / "benchmarks/hardware/catalog.json", repo_root / "benchmarks/hardware/catalog.json"
    )
    shutil.copy2(
        ROOT / "benchmarks/schemas/hardware-device.schema.json",
        repo_root / "benchmarks/schemas/hardware-device.schema.json",
    )


def stage_exportable_repo(repo_root: Path) -> str:
    """Copy benchmark definitions and commit VERSION into a fixture Git root; return commit SHA."""
    shutil.copy2(ROOT / "VERSION", repo_root / "VERSION")
    shutil.copytree(ROOT / "benchmarks", repo_root / "benchmarks", dirs_exist_ok=True)
    decisions_dst = repo_root / "spec/decisions"
    decisions_dst.mkdir(parents=True, exist_ok=True)
    for name in ("MEAS-001.json", "SCEN-001.json"):
        shutil.copy2(ROOT / "spec/decisions" / name, decisions_dst / name)
    git = str(_git_executable())
    subprocess.run((git, "-C", str(repo_root), "add", "VERSION"), check=True, capture_output=True)
    subprocess.run(
        (
            git,
            "-C",
            str(repo_root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@invalid",
            "commit",
            "-qm",
            "stage VERSION for export fixture",
        ),
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        (git, "-C", str(repo_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def stage_fake_sys_and_proc(
    tmp_path: Path,
    *,
    cpu_model: str = STRIX_CPU,
    gpu_pci_bus_id: str = "0000:c3:00.0",
    boot_uuid: str = "11111111-2222-3333-4444-555555555555",
    power_profile: str = "performance",
) -> tuple[Path, Path, Path]:
    """Create a realistic fake sysfs/procfs host tree for real fitness and power-policy readers."""
    host = tmp_path / "fake-host"
    sys_root, proc_root = host / "sys", host / "proc"
    _write_text(proc_root / "sys/kernel/random/boot_id", boot_uuid + "\n")
    _write_text(proc_root / "cpuinfo", f"processor\t: 0\nmodel name\t: {cpu_model}\n")
    _write_text(proc_root / "loadavg", "0.10 0.10 0.10 1/100 123\n")
    _write_text(proc_root / "meminfo", "MemTotal: 131072000 kB\nMemAvailable: 120000000 kB\n")
    _write_text(
        sys_root / "class/platform-profile/platform-profile-0/profile", power_profile + "\n"
    )
    _write_text(sys_root / "class/power_supply/AC0/type", "Mains\n")
    _write_text(sys_root / "class/power_supply/AC0/online", "1\n")
    _write_text(sys_root / "devices/system/cpu/cpu0/topology/thread_siblings_list", "0-1\n")
    for name, value in (
        ("scaling_governor", "performance"),
        ("energy_performance_preference", "performance"),
        ("scaling_min_freq", "400000"),
        ("scaling_max_freq", "5100000"),
        ("scaling_cur_freq", "3200000"),
    ):
        _write_text(sys_root / "devices/system/cpu/cpufreq/policy0" / name, value + "\n")
    gpu_device = sys_root / "devices/pci0000:00" / gpu_pci_bus_id
    for name, value in (
        ("vendor", "0x1002"),
        ("device", "0x1586"),
        ("power_dpm_force_performance_level", "auto"),
        ("pp_power_profile_mode", "0"),
        ("gpu_busy_percent", "0"),
        ("pp_dpm_sclk", "0: 800Mhz *"),
    ):
        _write_text(gpu_device / name, value + "\n")
    _write_text(gpu_device / "hwmon/hwmon0/power1_cap", "120000000\n")
    _write_text(gpu_device / "hwmon/hwmon0/temp1_input", "45000\n")
    pci_link = sys_root / "bus/pci/devices" / gpu_pci_bus_id
    pci_link.parent.mkdir(parents=True, exist_ok=True)
    if not pci_link.exists():
        pci_link.symlink_to(gpu_device)
    (sys_root / "class/kfd/kfd/proc").mkdir(parents=True, exist_ok=True)
    parsed_pci = parse_pci_bus_id(gpu_pci_bus_id)
    assert parsed_pci is not None
    _bus_id, pci_domain, pci_location_id = parsed_pci
    _write_text(
        sys_root / "class/kfd/kfd/topology/nodes/0/properties",
        "cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n"
        "vendor_id 0\ndevice_id 0\nlocation_id 0\ndomain 0\n",
    )
    _write_text(
        sys_root / "class/kfd/kfd/topology/nodes/1/properties",
        f"cpu_cores_count 0\nsimd_count 80\ngfx_target_version 110501\n"
        f"vendor_id 4098\ndevice_id 5510\nlocation_id {pci_location_id}\ndomain {pci_domain}\n",
    )
    return sys_root, proc_root, gpu_device


def observe_real_session_start(
    tmp_path: Path,
    sys_root: Path,
    proc_root: Path,
    *,
    execution: JsonObject,
    gpu_device: Path | None,
) -> tuple[JsonObject, JsonObject]:
    """Produce session_start and machine records through the real fitness/run-identity chain."""
    gpu_lock = tmp_path / "private-gpu.lock"
    gpu_lock.touch()
    binding: JsonObject = {} if gpu_device is None else {"gpu_device_path": str(gpu_device)}
    with (
        exclusive_gpu_lease("e2e-session-start", lock_path=gpu_lock),
        machine_lock(tmp_path / "private-machine.lock") as lock,
    ):
        session_start = observe_fitness(
            execution, binding, lock, sys_root=sys_root, proc_root=proc_root
        )
    engine_id = str(execution["engine_id"])
    add_run_identity(
        session_start,
        tmp_path,
        engine_id,
        lambda root, engine, gpu_path: observe_run_identity(
            root, engine, gpu_path, sys_root=sys_root, proc_root=proc_root
        ),
    )
    machine = require_object(session_start["machine"], "machine")
    return session_start, machine


def stage_gpu_bundle(
    tmp_path: Path, sys_root: Path, proc_root: Path, gpu_device: Path
) -> tuple[Path, JsonObject, JsonObject]:
    """Create a GPU forward bundle with real observed session_start and machine identity."""
    bundle = tmp_path / "gpu-bundle"
    bundle.mkdir(exist_ok=True)
    profile_doc = {"model_configuration": NETWORK_2, "workload_configuration": {"batch_size": 1}}
    (bundle / "profile.json").write_text(json.dumps(profile_doc), encoding="utf-8")
    session_start, machine = observe_real_session_start(
        tmp_path,
        sys_root,
        proc_root,
        execution={"target_id": "gpu", "engine_id": "cpp_hip"},
        gpu_device=gpu_device,
    )
    raw: JsonObject = {"binding": {}, "session_start": session_start}
    report: JsonObject = {
        "report_kind": "benchmark",
        "requested_execution": {"device_id": "gfx1151"},
        "machine": machine,
    }
    return bundle, raw, report


def _write_selection_artifacts(
    repo_root: Path,
    device_key: str,
    report_path: Path,
    executable_path: Path,
    context_inputs: tuple[JsonObject, JsonObject],
) -> Path:
    binding_source, ctx = context_inputs
    receipt_doc: JsonObject = {
        "exit_code": 0,
        "status": "success",
        "cleanup": CLEAN_DESCENDANTS_STATUS,
        "publication_eligible": False,
        **binding_source,
        "context": ctx,
        "argv": [
            str(executable_path),
            "--repository-root",
            str(repo_root),
            "--report",
            str(report_path),
        ],
    }
    prefix = device_key.lower()
    receipt_path = repo_root / f"artifacts/{prefix}-receipt.json"
    receipt_path.write_bytes(canonical_json_bytes(receipt_doc))
    selection_path = repo_root / f"artifacts/{prefix}-selection.json"
    selection_path.write_bytes(
        canonical_json_bytes(
            {
                "schema": SELECTION_SCHEMA,
                "devices": {
                    device_key: [
                        {"report_path": str(report_path), "receipt_path": str(receipt_path)}
                    ]
                },
            }
        )
    )
    return selection_path


def stage_verified_gpu_selection(
    tmp_path: Path,
    sys_root: Path,
    proc_root: Path,
    *,
    gpu_architecture: str = "gfx1151",
    datatype: str = "fp32",
) -> tuple[Path, Path]:
    """Stage a real verified ROCm probe report, receipt, and selection using real power reader."""
    gpu_pci_bus_id = "0000:c3:00.0"
    fixture = create_roof_probe_fixture(tmp_path / "gpu-probe")
    repo_root = fixture.repository_root
    copy_hardware_config(repo_root)
    binding = require_object(fixture.document["execution_binding"], "binding")
    device = require_object(binding["device"], "device")
    device["name"] = "AMD Radeon Graphics"
    device["architecture"] = gpu_architecture
    device["pci_bus_id"] = gpu_pci_bus_id
    require_object(fixture.document["compute"], "compute")["datatype"] = datatype
    new_bind_sha = recompute_binding_sha256(binding)
    binding["sha256"] = new_bind_sha
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["execution_binding_sha256"] = new_bind_sha
    new_meas_sha = recompute_rocm_measurement_binding(fixture.document)
    require_object(fixture.document["measurement_binding"], "meas")["sha256"] = new_meas_sha
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["measurement_binding_sha256"] = new_meas_sha
    report_path = fixture.write()
    verified = load_verified_roof_probe_report(report_path, repository_root=repo_root)
    gpu_lock = tmp_path / "probe-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("e2e-gpu-probe", lock_path=gpu_lock):
        power = observe_power_policy(sys_root, gpu_pci_bus_id=gpu_pci_bus_id, proc_root=proc_root)
    ctx = context_binding(verified.artifact, power, power, {})
    selection_path = _write_selection_artifacts(
        repo_root,
        "GPU",
        report_path,
        fixture.executable_path,
        (cast(JsonObject, binding["source"]), ctx),
    )
    return repo_root, selection_path


def stage_verified_cpu_selection(
    tmp_path: Path,
    sys_root: Path,
    proc_root: Path,
    *,
    cpu_model: str = STRIX_CPU,
) -> tuple[Path, Path]:
    """Stage a real verified CPU probe report, receipt, and selection using real power reader."""
    fixture = create_cpu_roof_probe_fixture(tmp_path / "cpu-probe")
    repo_root = fixture.repository_root
    copy_hardware_config(repo_root)
    binding = require_object(fixture.document["execution_binding"], "binding")
    require_object(binding["cpu"], "cpu")["model_name"] = cpu_model
    new_bind_sha = recompute_execution_binding_sha256(binding)
    binding["sha256"] = new_bind_sha
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["execution_binding_sha256"] = new_bind_sha
    new_meas_sha = recompute_cpu_measurement_binding(fixture.document)
    require_object(fixture.document["measurement_binding"], "meas")["sha256"] = new_meas_sha
    for role in ("compute", "memory_bandwidth"):
        require_object(fixture.document[role], role)["measurement_binding_sha256"] = new_meas_sha
    report_path = fixture.write()
    verified = load_verified_cpu_roof_probe_report(report_path, repository_root=repo_root)
    power = observe_power_policy(sys_root, gpu_pci_bus_id=None, proc_root=proc_root)
    ctx = context_binding(verified.artifact, power, power, {})
    selection_path = _write_selection_artifacts(
        repo_root,
        "CPU",
        report_path,
        fixture.executable_path,
        (cast(JsonObject, binding["source"]), ctx),
    )
    return repo_root, selection_path

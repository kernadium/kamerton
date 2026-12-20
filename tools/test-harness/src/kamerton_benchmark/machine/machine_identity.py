"""The machine and source checkout a timed run used, observed once at session start.

Session start already observes the machine for fitness; these records ride on that boundary, so
a report can name the CPU, its cores, the graphics device and the checkout commit without anyone
re-reading /proc or /sys later. Older raw records lack them, and their reports stay unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

from ..forward_session.thread_use import cpu_list_text
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..runtime.benchmark_source_tree import BenchmarkSourceError, verified_input_tree
from ..runtime.source_binding import declared_source_inputs
from .gpu_target import observe_gpu_architecture_target
from .os_libraries import observe_os_libraries
from .power_policy import observe_sensor, observe_session_power_policy

MACHINE_SCHEMA = "kamerton.machine-identity/v1"
CHECKOUT_SCHEMA = "kamerton.source-checkout/v1"
CPU_SET_BASIS = "bound_execution_settings_child_affinity"
# Files a PCI graphics device exposes about itself in sysfs; product_name only on some devices.
GPU_IDENTITY_FILES = (
    "product_name",
    "vendor",
    "device",
    "subsystem_vendor",
    "subsystem_device",
    "revision",
)
# derived: /proc/cpuinfo is about 1.5 KiB per logical CPU; 4 MiB covers over 2000 CPUs.
_CPUINFO_BYTES = 4 * 1024 * 1024
# derived: one bounded line of the reason a checkout could not be observed.
_REASON_CHARACTERS = 200
type RunIdentityObserver = Callable[[Path, str, str | None], JsonObject]
_CPU_DIRECTORY = re.compile(r"cpu\d+\Z")
_MODEL_NAME = re.compile(r"model name\s*:\s*(.+)")


def observe_machine_identity(
    gpu_device_path: str | None,
    *,
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    library_dirs: Sequence[Path] | None = None,
) -> JsonObject:
    """CPU model, logical CPUs, physical cores, thread siblings, GPU, and OS math/runtime libs."""
    cpus, siblings = _thread_siblings(sys_root)
    return {
        "schema": MACHINE_SCHEMA,
        "cpu_model_names": list(_cpu_model_names(proc_root)),
        "logical_cpu_count": len(cpus) or None,
        "physical_core_count": len(siblings) or None,
        "thread_siblings": [cpu_list_text(list(group)) for group in siblings],
        "gpu": (
            None
            if gpu_device_path is None
            else _gpu_identity(Path(gpu_device_path), sys_root=sys_root)
        ),
        "os_libraries": observe_os_libraries(library_dirs=library_dirs),
    }


def observe_source_checkout(
    root: Path, engine_id: str, *, standalone_cpu: bool = False
) -> JsonObject:
    """The commit whose files the engine's consumed inputs match, when the checkout has one."""
    try:
        paths, _versions = declared_source_inputs(root, engine_id, standalone_cpu=standalone_cpu)
        tree = verified_input_tree(root, paths)
    except (BenchmarkSourceError, BenchmarkError, OSError, ValueError) as error:
        return {
            "schema": CHECKOUT_SCHEMA,
            "status": "unavailable",
            "commit": None,
            "consumed_tree": None,
            "reason": f"{type(error).__name__}: {error}"[:_REASON_CHARACTERS],
        }
    return {
        "schema": CHECKOUT_SCHEMA,
        "status": "observed",
        "commit": tree.commit,
        "consumed_tree": tree.tree,
        "reason": None,
    }


def verified_checkout_source_commit(root: Path, engine_id: str, identity: JsonObject) -> str:
    """Return bound source_commit, or the checkout commit whose tree matches bound source_tree."""
    raw_commit = identity.get("source_commit")
    if raw_commit is not None:
        return require_string(raw_commit, "source commit")
    tree = require_string(identity.get("source_tree"), "source tree")
    checkout = observe_source_checkout(root, engine_id)
    if checkout.get("status") != "observed" or checkout.get("consumed_tree") != tree:
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "source commit does not match bound source")
    return require_string(checkout.get("commit"), "source commit")


def observe_run_identity(
    root: Path,
    engine_id: str,
    gpu_device_path: str | None,
    *,
    host_roots: tuple[Path, Path] = (Path("/sys"), Path("/proc")),
    standalone_cpu: bool = False,
) -> JsonObject:
    """The session-start additions: machine, source checkout, and stable power policy."""
    sys_root, proc_root = host_roots
    return {
        "machine": observe_machine_identity(
            gpu_device_path, sys_root=sys_root, proc_root=proc_root
        ),
        "source_checkout": observe_source_checkout(root, engine_id, standalone_cpu=standalone_cpu),
        "power_policy": observe_session_power_policy(
            sys_root, gpu_device_path=gpu_device_path, proc_root=proc_root
        ),
    }


def add_run_identity(
    boundary: JsonObject, root: Path, engine_id: str, observe: RunIdentityObserver
) -> None:
    """Add the run identity to a session-start boundary, naming the GPU only on GPU routes."""
    gpu = require_object(boundary["gpu"], "session-start GPU")
    device = str(gpu["resolved_device_identity"]) if gpu["applicable"] else None
    boundary.update(observe(root, engine_id, device))


def _project_run_identity(raw: JsonObject, start: JsonObject) -> JsonObject:
    machine = require_object(start["machine"], "machine identity")
    checkout = require_object(start["source_checkout"], "source checkout")
    binding = require_object(raw["binding"], "binding")
    tree = checkout["consumed_tree"]
    return {
        "machine": machine,
        "engine_cpu_set": _engine_cpu_set(binding, machine),
        "source_checkout": {
            "commit": checkout["commit"],
            "commit_matches_bound_source": None if tree is None else tree == binding["source_tree"],
        },
    }


def require_report_run_identity(raw: JsonObject) -> JsonObject:
    """Project required machine, CPU set, and source checkout fields; fail closed if absent."""
    start = raw.get("session_start")
    if not isinstance(start, dict) or "machine" not in start:
        raise BenchmarkError(
            "BENCH_RUN_IDENTITY",
            "benchmark session_start must record machine and source_checkout",
        )
    if "source_checkout" not in start:
        raise BenchmarkError(
            "BENCH_RUN_IDENTITY",
            "benchmark session_start must record source_checkout alongside machine",
        )
    return _project_run_identity(raw, start)


def _engine_cpu_set(binding: JsonObject, machine: JsonObject) -> JsonObject | None:
    same = binding.get("same_computation")
    if not isinstance(same, dict):
        return None
    settings = require_object(same["execution_settings"], "execution settings")
    cpus = [
        require_integer(cpu, 0, (1 << 20) - 1, "engine CPU")
        for cpu in require_array(settings["child_affinity"], "engine CPU set")
    ]
    if not cpus:
        return None
    selected = set(cpus)
    groups = [_cpus(str(text)) for text in require_array(machine["thread_siblings"], "siblings")]
    return {
        "cpus": cpu_list_text(sorted(selected)),
        "cpu_count": len(selected),
        "physical_core_count": sum(1 for group in groups if selected & set(group)) or None,
        "basis": CPU_SET_BASIS,
    }


def _cpu_model_names(proc_root: Path) -> tuple[str, ...]:
    try:
        with (proc_root / "cpuinfo").open(encoding="utf-8", errors="replace") as stream:
            text = stream.read(_CPUINFO_BYTES)
    except OSError:
        return ()
    names = (match.group(1).strip() for match in map(_MODEL_NAME.match, text.splitlines()) if match)
    return tuple(dict.fromkeys(names))


def _thread_siblings(sys_root: Path) -> tuple[list[int], list[tuple[int, ...]]]:
    """Every CPU whose topology is readable, and each physical core's sibling CPUs."""
    cpus: list[int] = []
    groups: set[tuple[int, ...]] = set()
    for directory in (sys_root / "devices/system/cpu").glob("cpu*"):
        if _CPU_DIRECTORY.match(directory.name) is None:
            continue
        sensor = observe_sensor(directory / "topology/thread_siblings_list", numeric=False)
        if sensor["status"] != "observed":
            continue
        try:
            groups.add(_cpus(str(sensor["value"])))
        except ValueError:
            continue
        cpus.append(int(directory.name.removeprefix("cpu")))
    return sorted(cpus), sorted(groups)


def _cpus(text: str) -> tuple[int, ...]:
    """Linux cpulist text such as '16-17' or '0,16' as its CPU numbers."""
    cpus: list[int] = []
    for part in text.split(","):
        first, _separator, last = part.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return tuple(sorted(set(cpus)))


def _gpu_identity(path: Path, *, sys_root: Path) -> JsonObject:
    resolved = path.resolve()
    files: dict[str, JsonValue] = {
        name: observe_sensor(resolved / name, numeric=False) for name in GPU_IDENTITY_FILES
    }
    return {
        "device_path": str(resolved),
        "identity_files": files,
        "architecture_target": observe_gpu_architecture_target(
            resolved, sys_root=sys_root, identity_files=files
        ),
    }

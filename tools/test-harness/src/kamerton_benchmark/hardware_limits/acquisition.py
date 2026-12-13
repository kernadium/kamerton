"""One bounded native invocation using existing lock, guards and joined cleanup.

No engine launcher or public evidence protocol is changed. The native producer
does the actual samples and every complete-output verification.
"""

import os
import re
import shutil
import signal
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Literal, cast

from ..jsonio import BenchmarkError, JsonObject
from ..machine.exclusive_gpu import (
    exclusive_gpu_child_environment,
    exclusive_gpu_lease,
    held_exclusive_gpu_descriptors,
    require_exclusive_gpu_access,
    scoped_gpu_lease_stop,
)
from ..machine.measurement_fitness import observe_kfd_clients
from ..storage.queue_authority import inherited_authority_descriptors, machine_lock
from ..supervision.process_supervision import (
    CLEAN_DESCENDANTS_STATUS,
    drain_bounded,
    enable_subreaper,
    terminate_descendants,
)
from .context import PowerPolicyWatch, context_binding, relevant_environment
from .errors import NATIVE_CAPABILITY_REFUSAL_EXIT_CODE, AcquisitionError, ConfigurationError
from .probe_reports.cpu_roof_probe_binding import canonical_cpu_list
from .probe_reports.cpu_roof_probe_fitness import format_postflight_failure_message
from .probe_reports.cpu_roof_probe_report import load_verified_cpu_roof_probe_report
from .probe_reports.cpu_roof_probe_types import VerifiedCpuRoofProbeReport
from .probe_reports.roof_probe_report import load_verified_roof_probe_report
from .work_model.probe_extent import native_probe_extent

# contract: acquisition guards; changing these changes when acquisition may run.
# These are not native build admission thresholds.
_LAUNCH_DISK_BYTES = 82 * (1 << 30)
_LIVE_DISK_BYTES = 20 * (1 << 30)
_LIVE_RAM_BYTES = 8 * (1 << 30)
# contract: one granted bounded acquisition; changing this changes its maximum supervision window.
MAXIMUM_TIMEOUT_SECONDS = 1200


@dataclass(frozen=True, slots=True)
class Acquisition:
    repository_root: Path
    executable: Path
    report: Path
    native_arguments: tuple[str, ...]
    target: Literal["cpu", "gpu"]
    common_lock: Path
    timing_marker: Path
    gpu_pci_bus_id: str | None = None
    timeout_seconds: int = MAXIMUM_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if (
            type(self.timeout_seconds) is not int
            or not 1 <= self.timeout_seconds <= MAXIMUM_TIMEOUT_SECONDS
        ):
            raise ConfigurationError(
                f"probe timeout must be an exact integer in 1..{MAXIMUM_TIMEOUT_SECONDS} seconds"
            )
        if self.target not in {"cpu", "gpu"}:
            raise ConfigurationError("probe acquisition target must be CPU or GPU")
        root = self.repository_root.resolve(strict=True)
        if root != self.repository_root:
            raise ConfigurationError("native acquisition root must be canonical and absolute")
        if (
            self.executable.resolve(strict=True) != self.executable
            or not self.executable.is_relative_to(root)
            or not os.access(self.executable, os.X_OK)
        ):
            raise ConfigurationError(
                "native producer must be an actual repository-owned executable"
            )
        if (self.target == "gpu") != (self.gpu_pci_bus_id is not None):
            raise ConfigurationError("GPU acquisition requires the actual physical PCI identity")
        if (
            not self.report.is_absolute()
            or not self.report.is_relative_to(root)
            or self.report.parent.resolve() != self.report.parent
            or self.report.exists()
        ):
            raise ConfigurationError(
                "native report must be a new repository-confined, symlink-free path"
            )
        if any(
            value in self.native_arguments
            for value in ("--repository-root", "--report", "--executable")
        ):
            raise ConfigurationError("native arguments cannot replace the controlled report/root")
        native_probe_extent(self.target, self.native_arguments)


def resource_guard(plan: Acquisition, *, launching: bool) -> None:
    if plan.target == "gpu":
        require_exclusive_gpu_access("hardware-limits native GPU probe acquisition")
    if plan.timing_marker.exists():
        raise ConfigurationError("another timing window is active")
    minimum = _LAUNCH_DISK_BYTES if launching else _LIVE_DISK_BYTES
    if shutil.disk_usage(plan.repository_root).free < minimum:
        raise ConfigurationError("native probe disk guard refused")
    rows = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
    available_rows = [row.split() for row in rows if row.startswith("MemAvailable:")]
    match available_rows:
        case [[_label, kibibytes, "kB"]]:
            available = int(kibibytes) * 1024
        case _:
            raise ConfigurationError("native probe MemAvailable observation is unavailable")
    if available < _LIVE_RAM_BYTES:
        raise ConfigurationError("native probe live RAM guard refused")
    if launching and available < total_admission(plan) + _LIVE_RAM_BYTES:
        raise ConfigurationError("native probe configuration would consume the reserved live RAM")
    if launching and plan.target == "gpu":
        clients = observe_kfd_clients(Path("/sys"))
        if clients["status"] != "observed" or clients["value"] != 0:
            raise ConfigurationError(
                "native probe launch requires an observed empty KFD client set"
            )


def total_admission(plan: Acquisition) -> int:
    return native_probe_extent(plan.target, plan.native_arguments).unified_admission_bytes


@contextmanager
def _native_stop_flag() -> Iterator[Callable[[], bool]]:
    """Keep cancellation inside the same existing joined-supervision lifetime."""
    requested = False

    def request_stop(_number: int, _frame: FrameType | None) -> None:
        nonlocal requested
        requested = True

    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        for number in previous:
            signal.signal(number, request_stop)
        yield lambda: requested
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _invocation_receipt(
    process: subprocess.Popen[bytes],
    completion: tuple[str, str],
    streams: tuple[bytes, bytes],
    guard_failure: str | None,
    timeout_seconds: int,
) -> JsonObject:
    """Retain actual joined outcomes; only a framed exit5 is an honest refusal."""
    outcome, cleanup = completion
    stdout, stderr = streams
    receipt: JsonObject = {
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
        "exit_code": process.returncode,
        "process_id": process.pid,
        "timeout_seconds": timeout_seconds,
        "cleanup": cleanup,
        "outcome": outcome,
        "guard_failure": guard_failure,
        "status": "success" if process.returncode == 0 else "failed",
    }
    # contract: diagnostic exit5 needs its native reason record, not an arbitrary crash.
    refusal_lines = [
        line
        for line in stderr.decode("utf-8", errors="replace").splitlines()
        if line.startswith("capability_refused:")
    ]
    fields = refusal_lines[0].split(":", 2) if len(refusal_lines) == 1 else []
    match fields:
        case ["capability_refused", reason, message] if (
            process.returncode == NATIVE_CAPABILITY_REFUSAL_EXIT_CODE
            and re.fullmatch(r"[a-z][a-z0-9_]*", reason)
            and message.strip()
        ):
            receipt.update(status="honestly_refused", reason_code=reason)
    return receipt


def _invoke(
    plan: Acquisition,
    command: tuple[str, ...],
    environment: dict[str, str],
    policies: PowerPolicyWatch,
    stopped: Callable[[], bool],
) -> JsonObject:
    enable_subreaper()
    resource_guard(plan, launching=True)
    if stopped():
        raise ConfigurationError("native probe was cancelled before launch")
    process = subprocess.Popen(
        command,
        cwd=plan.repository_root,
        env={**environment, **exclusive_gpu_child_environment()},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        pass_fds=tuple(
            dict.fromkeys((*inherited_authority_descriptors(), *held_exclusive_gpu_descriptors()))
        ),
    )
    tracked: set[int] = set()
    guard_failure: str | None = None

    def observe() -> None:
        nonlocal guard_failure
        try:
            resource_guard(plan, launching=False)
            policies.poll()
        except (ConfigurationError, OSError, ValueError) as error:
            guard_failure = str(error)

    try:
        stdout, stderr, outcome, tracked = drain_bounded(
            process,
            plan.timeout_seconds,
            cancelled=lambda: stopped() or guard_failure is not None,
            observe=observe,
        )
    finally:
        cleanup = terminate_descendants(process, tracked, terminate=process.poll() is None)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
    receipt = _invocation_receipt(
        process, (outcome, cleanup), (stdout, stderr), guard_failure, plan.timeout_seconds
    )
    if outcome != "completed" or cleanup != CLEAN_DESCENDANTS_STATUS:
        receipt["status"] = "failed"
        raise AcquisitionError(
            f"native probe failed: {outcome}, exit={process.returncode}, pid={process.pid}; "
            f"guard={guard_failure}; stdout={stdout!r}; stderr={stderr!r}; cleanup={cleanup}",
            receipt,
        )
    return receipt


def native_execution_environment(plan: Acquisition) -> dict[str, str]:
    """Set OpenMP controls before the executable and its runtime libraries load."""
    environment = {
        **os.environ,
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if plan.target == "cpu":
        options = dict(zip(plan.native_arguments[::2], plan.native_arguments[1::2], strict=True))
        cpus = canonical_cpu_list(options.get("--cpus", ""))
        threads = options.get("--threads", "")
        if not threads.isascii() or not threads.isdecimal() or int(threads) != len(cpus):
            raise ConfigurationError("CPU launch thread count must equal its selected CPU set")
        environment.update(
            OMP_NUM_THREADS=str(len(cpus)),
            OPENBLAS_NUM_THREADS=str(len(cpus)),
            OMP_DYNAMIC="false",
            OMP_PROC_BIND="true",
            OMP_PLACES=",".join("{" + str(cpu) + "}" for cpu in cpus),
        )
    return environment


def _admit_completed_probe(
    plan: Acquisition,
    policies: PowerPolicyWatch,
    environment: dict[str, str],
    stopped: Callable[[], bool],
) -> tuple[JsonObject, JsonObject]:
    """Authenticate postflight report/context only after the joined invocation has been retained."""
    after, samples = policies.finish()
    verify = (
        load_verified_cpu_roof_probe_report
        if plan.target == "cpu"
        else load_verified_roof_probe_report
    )
    verified = verify(plan.report, repository_root=plan.repository_root)
    if (
        type(verified) is VerifiedCpuRoofProbeReport
        and not verified.fitness.postflight_limits_passed
    ):
        raise ConfigurationError(
            format_postflight_failure_message(
                verified.fitness, detail="acquisition is not successful"
            )
        )
    binding = cast(JsonObject, verified.artifact.document["execution_binding"])
    executable = cast(JsonObject, binding["executable"])
    if (
        executable["executed_repository_relative_path"]
        != plan.executable.relative_to(plan.repository_root).as_posix()
    ):
        raise ConfigurationError(
            "native report names a producer other than the launched executable"
        )
    if plan.target == "gpu":
        device = cast(JsonObject, binding["device"])
        if device["pci_bus_id"] != plan.gpu_pci_bus_id:
            raise ConfigurationError("measured GPU differs from its observed power-policy device")
    if stopped():
        raise ConfigurationError("native acquisition cancelled before evidence admission")
    return cast(JsonObject, binding["source"]), {
        **context_binding(
            verified.artifact, policies.before, after, relevant_environment(environment)
        ),
        **samples,
    }


def _check_not_stopped_before_launch(stopped: Callable[[], bool]) -> None:
    if stopped():
        raise ConfigurationError("native probe was cancelled before launch")


def _execute_locked_acquisition(plan: Acquisition, stopped: Callable[[], bool]) -> JsonObject:
    _check_not_stopped_before_launch(stopped)
    resource_guard(plan, launching=True)
    _check_not_stopped_before_launch(stopped)
    policies = PowerPolicyWatch(plan.gpu_pci_bus_id)
    command = (
        str(plan.executable),
        "--repository-root",
        str(plan.repository_root),
        "--report",
        str(plan.report),
        *(("--executable", str(plan.executable)) if plan.target == "cpu" else ()),
        *plan.native_arguments,
    )
    environment = native_execution_environment(plan)
    unfinished: JsonObject = {
        "argv": list(command),
        "publication_eligible": False,
        "repository_root": str(plan.repository_root),
        "report_path": str(plan.report),
        "context": {
            "before": policies.before,
            "execution_environment": relevant_environment(environment),
        },
    }
    _check_not_stopped_before_launch(stopped)
    try:
        invocation = _invoke(plan, command, environment, policies, stopped)
    except AcquisitionError as error:
        error.receipt.update(unfinished)
        raise
    if invocation["exit_code"] != 0:
        return {**unfinished, **invocation}
    try:
        source, admitted_context = _admit_completed_probe(plan, policies, environment, stopped)
    except Exception as error:
        # Preserve actual execution even if postflight validation or a programming fault fails.
        receipt = {
            **unfinished,
            **invocation,
            "status": "failed",
            "admission_failure": str(error),
        }
        raise AcquisitionError("native postflight evidence admission failed", receipt) from error
    return {
        **unfinished,
        **invocation,
        **source,
        "context": admitted_context,
    }


def acquire_native_probe(
    plan: Acquisition,
    *,
    gpu_lock: Path | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> JsonObject:
    """Run one native probe under the machine lock and (for GPU) an exclusive GPU lease."""
    with _native_stop_flag() as local_stop:

        def stopped() -> bool:
            return local_stop() or (stop_requested is not None and stop_requested())

        _check_not_stopped_before_launch(stopped)
        gpu_lease = (
            exclusive_gpu_lease("hardware-limits native GPU probe acquisition", lock_path=gpu_lock)
            if plan.target == "gpu"
            else nullcontext()
        )
        try:
            with scoped_gpu_lease_stop(stopped), gpu_lease, machine_lock(plan.common_lock):
                return _execute_locked_acquisition(plan, stopped)
        except BenchmarkError as error:
            if error.code == "BENCH_CANCELLED":
                raise ConfigurationError("native probe was cancelled before launch") from error
            raise

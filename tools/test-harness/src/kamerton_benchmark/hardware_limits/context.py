"""Actual power-policy observations and one producer/machine/toolchain context.

Dynamic temperature/current-frequency samples are retained, not included in the
stable policy key. Unknown policy is not promoted to an unchanged healthy state.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import cast

from ..jsonio import JsonObject, JsonValue
from ..machine.measurement_fitness import diagnostic_environment
from ..machine.power_policy import observe_stable_power_policy
from .errors import ConfigurationError, UnassessablePowerPolicyError
from .schemas import ValidatedJsonArtifact
from .semantic_types import require_digest


def observe_power_policy(
    sys_root: Path, *, gpu_pci_bus_id: str | None = None, proc_root: Path = Path("/proc")
) -> JsonObject:
    """Use existing harness sensor semantics; select GPU by its physical PCI ID."""
    environment = diagnostic_environment(sys_root, include_gpu=gpu_pci_bus_id is not None)
    try:
        policy = observe_stable_power_policy(
            sys_root,
            environment,
            gpu_pci_bus_id=gpu_pci_bus_id,
            proc_root=proc_root,
            strict=True,
        )
    except ValueError as error:
        raise ConfigurationError(str(error)) from error
    return {
        **policy,
        "diagnostic_sensors_not_policy": environment["sensors"],
    }


def _policy_lists_valid(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(row, dict) for row in value)


def _require_policy_shape(
    observation: JsonObject,
) -> tuple[JsonObject, JsonObject, list[JsonObject], list[JsonObject], str | None]:
    profile = observation["power_profile"]
    mains = observation["mains"]
    policies = observation["cpu_policies"]
    gpu = observation["gpu_policies"]
    gpu_pci = observation["gpu_pci_bus_id"]
    if (
        not isinstance(profile, dict)
        or not isinstance(mains, dict)
        or not _policy_lists_valid(policies)
        or not _policy_lists_valid(gpu)
        or (gpu_pci is not None and not isinstance(gpu_pci, str))
    ):
        raise TypeError("power policy observation structure is malformed")
    return (
        profile,
        mains,
        cast(list[JsonObject], policies),
        cast(list[JsonObject], gpu),
        gpu_pci,
    )


def _observed_row_has_value(row: JsonObject) -> bool:
    if row.get("status") != "observed":
        return False
    value = row.get("value")
    if type(value) is int:
        return value >= 0
    return isinstance(value, str) and bool(value.strip())


def _gpu_row_assessable(row: JsonObject) -> bool:
    if _observed_row_has_value(row):
        return True
    return row.get("status") == "absent" and row.get("value") is None


def _gpu_policies_assessable(gpu: list[JsonObject], gpu_pci: str | None) -> bool:
    if any(not _gpu_row_assessable(row) for row in gpu):
        return False
    return gpu_pci is None or any(_observed_row_has_value(row) for row in gpu)


def stable_policy(observation: JsonObject) -> JsonObject:
    """Only complete observed settings (and absent GPU policy files) authenticate a context."""
    profile, mains, policies, gpu, gpu_pci = _require_policy_shape(observation)
    boot = observation.get("host_boot_id_sha256")
    if boot is not None and not isinstance(boot, str):
        raise TypeError("power policy host_boot_id_sha256 is malformed")
    if (
        not _observed_row_has_value(profile)
        or mains.get("status") != "online"
        or not policies
        or any(not _observed_row_has_value(row) for row in policies)
        or not _gpu_policies_assessable(gpu, gpu_pci)
        or boot is None
    ):
        raise UnassessablePowerPolicyError(
            "machine/toolchain/power context is not measured: policy unassessable"
        )
    require_digest(boot, "machine boot identity")
    return {
        name: observation[name]
        for name in (
            "power_profile",
            "mains",
            "cpu_policies",
            "gpu_policies",
            "gpu_pci_bus_id",
            "host_boot_id_sha256",
        )
    }


def power_policy_sha256(observation: JsonObject) -> str:
    """Hash a complete observed power policy and host boot identity deterministically."""
    policy = stable_policy(observation)
    serialized = json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("ascii")).hexdigest()


def context_binding(
    artifact: ValidatedJsonArtifact,
    before: JsonObject,
    after: JsonObject,
    execution_environment: JsonObject,
) -> JsonObject:
    """Bind a fully verified native report to unchanged measured power settings."""
    policy = stable_policy(before)
    if policy != stable_policy(after):
        raise ConfigurationError("power policy changed during the native probe")
    identity: JsonObject = {
        "execution_binding": artifact.document["execution_binding"],
        "power_policy": policy,
        "execution_environment": execution_environment,
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "machine_toolchain_power_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "identity": identity,
        "report_sha256": artifact.sha256,
        "before": before,
        "after": after,
        "execution_environment": execution_environment,
        "scope": "standalone_diagnostic_context_not_engine_qualification",
    }


def relevant_environment(environment: dict[str, str]) -> JsonObject:
    """Retain actual provider/affinity/loader controls, never unrelated credentials."""
    prefixes = (
        "OMP_",
        "KMP_",
        "OPENBLAS_",
        "GOTO_",
        "GOMP_",
        "ROCBLAS_",
        "HIPBLASLT_",
        "HSA_",
        "ROCR_",
        "HIP_",
        "CUDA_",
    )
    return {
        name: value
        for name, value in sorted(environment.items())
        if name.startswith(prefixes) or name in {"LD_LIBRARY_PATH", "LD_PRELOAD"}
    }


class PowerPolicyWatch:
    """Bounded one-second policy checks, not a thermal or utilization fitness gate."""

    def __init__(self, pci_bus_id: str | None) -> None:
        self.pci_bus_id = pci_bus_id
        self.before = observe_power_policy(Path("/sys"), gpu_pci_bus_id=pci_bus_id)
        self.policy = stable_policy(self.before)
        self.started_ns = time.monotonic_ns()
        self.sample_elapsed_ns = [0]
        # contract: diagnostic boundary/one-second policy polling, not continuous fitness proof.
        self.next_ns = self.started_ns + 1_000_000_000

    def poll(self) -> None:
        now = time.monotonic_ns()
        if now >= self.next_ns:
            self._sample(now)

    def _sample(self, now: int) -> JsonObject:
        current = observe_power_policy(Path("/sys"), gpu_pci_bus_id=self.pci_bus_id)
        if stable_policy(current) != self.policy:
            raise ConfigurationError("power policy changed inside the native probe window")
        self.sample_elapsed_ns.append(now - self.started_ns)
        self.next_ns = now + 1_000_000_000
        return current

    def finish(self) -> tuple[JsonObject, JsonObject]:
        after = self._sample(time.monotonic_ns())
        return after, {
            "policy_sample_elapsed_nanoseconds": cast(list[JsonValue], self.sample_elapsed_ns),
            "scope": "observed_one_second_and_boundary_policy_samples_not_continuous_power_proof",
        }
